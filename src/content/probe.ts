// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Opt-in read-back of a few output pixels, so a test (e2e/render.spec.ts) or a bug report can see what the overlay drew without a
// screenshot (a headless browser on software WebGPU does not composite the canvas). Off unless the page has localStorage['uhdr-probe']
// set; the canvas is then configured with COPY_SRC and the popup status of each overlay carries `probe`.
import type { Layout } from './uniforms';

/** Where the probe reads, as fractions of the destination rectangle: left and right of center, below the middle. */
export const PROBE_POINTS: readonly (readonly [number, number])[] = [
  [0.25, 0.6],
  [0.75, 0.6],
];
/** Each point's copy lands at its own 256-byte offset (the copy alignment WebGPU requires). */
const STRIDE = 256;

export function probeRequested(): boolean {
  try {
    return localStorage.getItem('uhdr-probe') !== null;
  } catch {
    return false;
  }
}

/** IEEE half float to number. */
export function halfToFloat(h: number): number {
  const s = h >> 15 ? -1 : 1;
  const e = (h >> 10) & 31;
  const m = h & 1023;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/** One texel of `format` as RGBA numbers (0..1 for the 8-bit formats; the float format can go above 1 in HDR). */
export function decodeTexel(
  bytes: DataView,
  offset: number,
  format: GPUTextureFormat,
): [number, number, number, number] {
  if (format === 'rgba16float') {
    const c = (i: number) => halfToFloat(bytes.getUint16(offset + i * 2, true));
    return [c(0), c(1), c(2), c(3)];
  }
  const c = (i: number) => bytes.getUint8(offset + i) / 255;
  return format === 'bgra8unorm' ? [c(2), c(1), c(0), c(3)] : [c(0), c(1), c(2), c(3)];
}

export class PixelProbe {
  private readonly buffer: GPUBuffer;
  private busy = false;
  /** The last read pixels, one RGBA per PROBE_POINTS entry (null until the first read-back). */
  values: [number, number, number, number][] | null = null;

  constructor(
    device: GPUDevice,
    private readonly format: GPUTextureFormat,
  ) {
    this.buffer = device.createBuffer({
      label: 'uhdr-probe',
      size: STRIDE * PROBE_POINTS.length,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  /** Records the copies of the probe points out of the drawn canvas texture (skipped while the last read-back is in flight). */
  copy(encoder: GPUCommandEncoder, texture: GPUTexture, L: Layout): boolean {
    if (this.busy || L.w <= 0 || L.h <= 0) return false;
    PROBE_POINTS.forEach(([fx, fy], i) => {
      const x = Math.min(texture.width - 1, Math.floor(L.x + fx * L.w));
      const y = Math.min(texture.height - 1, Math.floor(L.y + fy * L.h));
      encoder.copyTextureToBuffer({ texture, origin: [x, y] }, { buffer: this.buffer, offset: i * STRIDE }, [1, 1]);
    });
    this.busy = true;
    return true;
  }

  /** Call after the submit that carried `copy`. */
  read(): void {
    this.buffer.mapAsync(GPUMapMode.READ).then(
      () => {
        const view = new DataView(this.buffer.getMappedRange().slice(0));
        this.buffer.unmap();
        this.values = PROBE_POINTS.map((_, i) => decodeTexel(view, i * STRIDE, this.format));
        this.busy = false;
      },
      () => {
        this.busy = false; // destroyed or device lost
      },
    );
  }

  destroy(): void {
    this.buffer.destroy();
  }
}
