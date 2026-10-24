// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { ResolvedDisplay } from '../shared/types';

export interface Bounds {
  left: number;
  top: number;
  width: number;
  height: number;
}
export interface WindowLike {
  state?: string;
  left?: number;
  top?: number;
  width?: number;
  height?: number;
}
export interface DisplayLike {
  id: string;
  name?: string;
  isPrimary?: boolean;
  bounds: Bounds;
}

/** The subset of the chrome namespace used for display resolution (injectable for tests). */
export interface ChromeLike {
  windows: { get(windowId: number): Promise<WindowLike | undefined> };
  system?: { display?: { getInfo(): Promise<DisplayLike[]> } };
}

/** Squared distance from a point to a rectangle (0 when inside). */
export function distToRect(x: number, y: number, b: Bounds): number {
  const dx = Math.max(b.left - x, 0, x - (b.left + b.width));
  const dy = Math.max(b.top - y, 0, y - (b.top + b.height));
  return dx * dx + dy * dy;
}

export async function resolveDisplay(windowId: number, chromeLike: ChromeLike): Promise<ResolvedDisplay | null> {
  const win = await chromeLike.windows.get(windowId);
  // Minimized windows report off-screen/stale bounds on some platforms; don't guess.
  if (!win || win.state === 'minimized') return null;
  const displays = await chromeLike.system?.display?.getInfo();
  if (!displays || !displays.length) return null;

  const cx = (win.left || 0) + (win.width || 0) / 2;
  const cy = (win.top || 0) + (win.height || 0) / 2;

  let best: DisplayLike | null = null;
  let bestDist = Infinity;
  for (const d of displays) {
    const dist = distToRect(cx, cy, d.bounds);
    if (dist < bestDist) {
      bestDist = dist;
      best = d;
      if (dist === 0) break;
    }
  }
  if (!best) return null;
  return { id: best.id, name: best.name || '', isPrimary: !!best.isPrimary, bounds: best.bounds };
}

export async function safeResolve(
  windowId: number | null | undefined,
  chromeLike: ChromeLike,
): Promise<ResolvedDisplay | null> {
  try {
    if (!chromeLike.system || !chromeLike.system.display) return null;
    if (windowId === undefined || windowId === null || windowId < 0) return null;
    return await resolveDisplay(windowId, chromeLike);
  } catch (_) {
    return null;
  }
}
