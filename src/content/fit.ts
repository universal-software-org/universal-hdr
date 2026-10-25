// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Where the video's picture lands on the canvas: CSS object-fit and object-position, in canvas pixels.
import { parseObjectPosition, positionOffset } from './position';
import type { Layout } from './uniforms';

export interface FitInput {
  /** Canvas drawing buffer size. */
  bw: number;
  bh: number;
  /** The video's intrinsic size. */
  vw: number;
  vh: number;
  /** The video's content box in CSS pixels. */
  cssW: number;
  cssH: number;
  /** Computed object-fit and object-position. */
  fit: string;
  position: string;
}

/** Nothing to draw: an empty destination and the full source. */
export function emptyLayout(out: Layout): Layout {
  out.x = 0;
  out.y = 0;
  out.w = 0;
  out.h = 0;
  out.u0 = 0;
  out.v0 = 0;
  out.u1 = 1;
  out.v1 = 1;
  return out;
}

/**
 * The destination rectangle (whole canvas pixels, clipped to the canvas) and the part of the source it shows (0..1). Writes into `out`
 * so the overlay keeps one object; an unknown object-fit is treated as 'fill', like the browser does.
 */
export function fitLayout(i: FitInput, out: Layout): Layout {
  const { bw, bh, vw, vh } = i;
  if (!vw || !vh || !bw || !bh) return emptyLayout(out);
  const [px, py] = parseObjectPosition(i.position);
  const kx = bw / Math.max(1, i.cssW); // canvas px per CSS px
  const ky = bh / Math.max(1, i.cssH);

  const sContain = Math.min(bw / vw, bh / vh);
  const sCover = Math.max(bw / vw, bh / vh);
  let dw: number;
  let dh: number;
  switch (i.fit) {
    case 'contain':
      dw = vw * sContain;
      dh = vh * sContain;
      break;
    case 'cover':
      dw = vw * sCover;
      dh = vh * sCover;
      break;
    case 'none':
      dw = vw * kx;
      dh = vh * ky;
      break;
    case 'scale-down': {
      const s = Math.min(sContain, kx);
      dw = vw * s;
      dh = vh * s;
      break;
    }
    default: // fill
      dw = bw;
      dh = bh;
  }

  const ox = positionOffset(px, bw - dw, kx);
  const oy = positionOffset(py, bh - dh, ky);
  const x0 = Math.round(Math.max(ox, 0));
  const y0 = Math.round(Math.max(oy, 0));
  const x1 = Math.round(Math.min(ox + dw, bw));
  const y1 = Math.round(Math.min(oy + dh, bh));
  if (x1 <= x0 || y1 <= y0) return emptyLayout(out);
  const unit = (v: number): number => Math.min(1, Math.max(0, v));
  out.x = x0;
  out.y = y0;
  out.w = x1 - x0;
  out.h = y1 - y0;
  out.u0 = unit((x0 - ox) / dw);
  out.v0 = unit((y0 - oy) / dh);
  out.u1 = unit((x1 - ox) / dw);
  out.v1 = unit((y1 - oy) / dh);
  return out;
}
