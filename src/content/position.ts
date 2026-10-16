// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
export type PositionSpec = { pct: number } | { px: number };

const CENTER = (): PositionSpec => ({ pct: 0.5 });

/** One token of a computed object-position: keyword, percentage or px length. Anything else is centered. */
export function parsePositionToken(tok: unknown): PositionSpec {
  if (typeof tok === 'string') {
    if (tok.endsWith('%')) {
      const v = parseFloat(tok);
      if (Number.isFinite(v)) return { pct: v / 100 };
    } else if (tok.endsWith('px')) {
      const v = parseFloat(tok);
      if (Number.isFinite(v)) return { px: v };
    } else if (tok === 'left' || tok === 'top') {
      return { pct: 0 };
    } else if (tok === 'right' || tok === 'bottom') {
      return { pct: 1 };
    }
  }
  return CENTER();
}

export function parseObjectPosition(str: string | null | undefined): [PositionSpec, PositionSpec] {
  if (!str || str.includes('calc')) return [CENTER(), CENTER()];
  const parts = str.trim().split(/\s+/);
  return [parsePositionToken(parts[0]), parsePositionToken(parts[1] !== undefined ? parts[1] : parts[0])];
}

/** Offset in canvas pixels: px lengths are scaled by k (canvas px per CSS px), percentages apply to the free space. */
export function positionOffset(spec: PositionSpec, free: number, k: number): number {
  return 'px' in spec ? spec.px * k : free * spec.pct;
}
