// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { ResolvedDisplay } from '../shared/types';

export interface Bounds { left: number; top: number; width: number; height: number }
export interface WindowLike { state?: string; left?: number; top?: number; width?: number; height?: number }
export interface DisplayLike { id: string; name?: string; isPrimary?: boolean; bounds: Bounds }

/** The subset of the chrome namespace used for display resolution (injectable for tests). */
export interface ChromeLike {
  windows: { get(windowId: number): Promise<WindowLike | undefined> };
  system?: { display?: { getInfo(): Promise<DisplayLike[]> } };
}

export function distToRect(_x: number, _y: number, _b: Bounds): number { throw new Error('not implemented'); }
export async function resolveDisplay(_windowId: number, _chromeLike: ChromeLike): Promise<ResolvedDisplay | null> { throw new Error('not implemented'); }
export async function safeResolve(_windowId: number | null | undefined, _chromeLike: ChromeLike): Promise<ResolvedDisplay | null> { throw new Error('not implemented'); }
