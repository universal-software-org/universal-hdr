// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { StatusFrame } from '../shared/types';

export const SLIDERS = {
  paperWhite: (v: number | string) => `${Math.round(Number(v))} nits`,
  peakNits: (v: number | string) => `${Math.round(Number(v))} nits`,
  hdrStrength: (v: number | string) => Number(v).toFixed(2),
  saturation: (v: number | string) => Number(v).toFixed(2),
  blackFloor: (v: number | string) => Number(v).toFixed(3),
  shadowGamma: (v: number | string) => Number(v).toFixed(2),
  sharpness: (v: number | string) => Number(v).toFixed(2),
  adaptive: (v: number | string) => Number(v).toFixed(2),
  cleanup: (v: number | string) => Number(v).toFixed(2),
} as const;

export type SliderKey = keyof typeof SLIDERS;

export function line(_parent: Element, _key: string, _value: string, _cls?: string): HTMLElement { throw new Error('not implemented'); }
export function renderStatus(_frames: StatusFrame[], _root: HTMLElement): void { throw new Error('not implemented'); }
