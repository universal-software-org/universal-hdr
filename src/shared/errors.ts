// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
/** String(err.message || err), as used throughout the old code for logging and failure reasons. */
export function errMessage(err: unknown): string {
  return String((err && (err as { message?: unknown }).message) || err);
}
