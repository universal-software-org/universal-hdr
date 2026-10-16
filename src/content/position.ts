// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
export type PositionSpec = { pct: number } | { px: number };

export function parsePositionToken(_tok: unknown): PositionSpec { throw new Error('not implemented'); }
export function parseObjectPosition(_str: string | null | undefined): [PositionSpec, PositionSpec] { throw new Error('not implemented'); }
export function positionOffset(_spec: PositionSpec, _free: number, _k: number): number { throw new Error('not implemented'); }
