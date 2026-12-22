// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Opt-in per-stage GPU timing for the power measurements (docs/power.md): confirms that GPU time falls when power does. Off unless the page has
// localStorage['uhdr-timing'] set; the device then asks for `timestamp-query` (when the adapter has it) and every 60 measured frames the mean time of
// each stage (AI prepass and network, resample, final pass) is logged. Chrome rounds timestamps to 100 us
// unless it runs with --enable-webgpu-developer-features, so use that flag for sub-millisecond stages.

import { localFlag } from './flags';

const STAGES = ['ai', 'resample', 'final'] as const;
export type Stage = (typeof STAGES)[number];
const SLOTS = STAGES.length * 2; // begin / end per stage
const REPORT_EVERY = 60;

export function timingRequested(): boolean {
  return localFlag('uhdr-timing');
}

/**
 * Times the three upscale-to-screen stages. The reported `total` is their sum, `ai + resample + final`: it does not include the
 * 10 Hz thumbnail (fs_thumb) and scene-stats (cs_hist, cs_stats) passes, nor the tone-LUT rebuild.
 */
export class GpuTimer {
  private readonly set: GPUQuerySet;
  private readonly resolveBuf: GPUBuffer;
  private readonly readBuf: GPUBuffer;
  private busy = false;
  /** Bit per stage whose end was encoded in the frame being recorded, and in the one being read back. */
  private encoded = 0;
  private measured = 0;
  /** Per stage, then the frame total, in ms. */
  private samples: number[][] = [[], [], [], []];
  private frames = 0;

  constructor(private readonly device: GPUDevice) {
    this.set = device.createQuerySet({ type: 'timestamp', count: SLOTS });
    this.resolveBuf = device.createBuffer({
      size: SLOTS * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.readBuf = device.createBuffer({ size: SLOTS * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  /** Whether this frame is measured (a read-back of the previous one may still be in flight). */
  get free(): boolean {
    return !this.busy;
  }

  /** Timestamp writes for the pass that begins and/or ends `stage` (a stage of several passes: 'begin' on the first, 'end' on the last). */
  writes(stage: Stage, part?: 'begin' | 'end'): GPURenderPassTimestampWrites {
    const i = STAGES.indexOf(stage);
    if (part !== 'begin') this.encoded |= 1 << i;
    return {
      querySet: this.set,
      ...(part !== 'end' ? { beginningOfPassWriteIndex: 2 * i } : {}),
      ...(part !== 'begin' ? { endOfPassWriteIndex: 2 * i + 1 } : {}),
    };
  }

  /** Records the resolve and copy after the last pass; call `read` after the submit. */
  resolve(encoder: GPUCommandEncoder): void {
    encoder.resolveQuerySet(this.set, 0, SLOTS, this.resolveBuf, 0);
    encoder.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, SLOTS * 8);
    this.measured = this.encoded;
    this.encoded = 0;
    this.busy = true;
  }

  read(): void {
    this.readBuf.mapAsync(GPUMapMode.READ).then(
      () => {
        const t = new BigUint64Array(this.readBuf.getMappedRange().slice(0));
        this.readBuf.unmap();
        let total = 0;
        STAGES.forEach((_, i) => {
          // a stage that did not run this frame left its slots unwritten
          if (!(this.measured & (1 << i))) return;
          const ms = Number((t[2 * i + 1] ?? 0n) - (t[2 * i] ?? 0n)) / 1e6;
          if (ms < 0) return;
          this.samples[i]!.push(ms);
          total += ms;
        });
        this.samples[STAGES.length]!.push(total);
        this.busy = false;
        if (++this.frames % REPORT_EVERY === 0) this.report();
      },
      () => {
        this.busy = false;
      },
    );
  }

  private report(): void {
    const mean = (a: number[]) => (a.length ? (a.reduce((x, y) => x + y, 0) / a.length).toFixed(3) : '-');
    const [ai, resample, final, total] = this.samples.map(mean);
    console.info(
      `[Universal HDR] GPU ms per frame over ${REPORT_EVERY}: ai ${ai} resample ${resample} final ${final} total ${total}`,
    );
    this.samples = [[], [], [], []];
  }
}
