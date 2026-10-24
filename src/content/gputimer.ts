// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Opt-in per-stage GPU timing for the power measurements (docs/power.md): confirms that GPU time falls when power does. Off unless the page has
// localStorage['uhdr-timing'] set; the device then asks for `timestamp-query` (when the adapter has it) and every 120 frames a summary of the
// clean-up pass, the span between it and the final pass (upscale + analysis) and the final pass is logged. Chrome rounds timestamps to 100 us
// unless it runs with --enable-webgpu-developer-features, so use that flag for sub-millisecond stages.

const SLOTS = 4; // clean begin / end, final begin / end
const REPORT_EVERY = 120;

export function timingRequested(): boolean {
  try {
    return localStorage.getItem('uhdr-timing') !== null;
  } catch (_) {
    return false;
  }
}

export class GpuTimer {
  private readonly set: GPUQuerySet;
  private readonly resolveBuf: GPUBuffer;
  private readonly readBuf: GPUBuffer;
  private busy = false;
  private clean: number[] = [];
  private mid: number[] = [];
  private fin: number[] = [];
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

  /** Timestamp writes for the clean-up pass (slots 0, 1) or the final pass (slots 2, 3). */
  writes(stage: 'clean' | 'final'): GPURenderPassTimestampWrites {
    const i = stage === 'clean' ? 0 : 2;
    return { querySet: this.set, beginningOfPassWriteIndex: i, endOfPassWriteIndex: i + 1 };
  }

  /** Records the resolve and copy after the last pass; call `read` after the submit. */
  resolve(encoder: GPUCommandEncoder): void {
    encoder.resolveQuerySet(this.set, 0, SLOTS, this.resolveBuf, 0);
    encoder.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, SLOTS * 8);
    this.busy = true;
  }

  read(cleanRan: boolean): void {
    this.readBuf.mapAsync(GPUMapMode.READ).then(
      () => {
        const t = new BigUint64Array(this.readBuf.getMappedRange().slice(0));
        this.readBuf.unmap();
        const ms = (a = 0n, b = 0n) => Number(b - a) / 1e6;
        if (cleanRan) {
          this.clean.push(ms(t[0], t[1]));
          this.mid.push(ms(t[1], t[2]));
        } else {
          this.mid.push(NaN); // no reference point before the upscaler without the clean-up pass
        }
        this.fin.push(ms(t[2], t[3]));
        this.busy = false;
        if (++this.frames % REPORT_EVERY === 0) this.report();
      },
      () => {
        this.busy = false;
      },
    );
  }

  private report(): void {
    const mean = (a: number[]) => {
      const v = a.filter(Number.isFinite);
      return v.length ? (v.reduce((x, y) => x + y, 0) / v.length).toFixed(3) : '-';
    };
    console.info(
      `[Universal HDR] GPU ms per frame over ${this.fin.length}: clean ${mean(this.clean)}, upscale+analysis ${mean(this.mid)}, final ${mean(this.fin)}`,
    );
    this.clean = [];
    this.mid = [];
    this.fin = [];
  }
}
