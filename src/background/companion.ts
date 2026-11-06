// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Keeps the native-messaging connection to the optional companion app and reports what it says (see src/shared/companion.ts).
import { COMPANION_HOST, parseCompanion } from '../shared/companion';
import type { CompanionState, CompanionStatus } from '../shared/companion';

export interface PortLike {
  onMessage: { addListener(cb: (msg: unknown) => void): void };
  onDisconnect: { addListener(cb: () => void): void };
  disconnect(): void;
}

type Timer = ReturnType<typeof setTimeout>;

/** What the link needs from its environment; the timers and the clock are injectable for tests. */
export interface CompanionIo {
  /** Opens the native port (it may throw). */
  connect(host: string): PortLike;
  /** Called after every change of status or state. */
  onChange(): void;
  /** The browser's reason for the last disconnect, when it gave one. */
  lastError?(): string | undefined;
  schedule?(fn: () => void, ms: number): Timer;
  cancel?(t: Timer): void;
  now?(): number;
}

export const RETRY_MIN_MS = 1000;
/**
 * The longest retry delay. In practice an MV3 worker without an open port is stopped after about 30 seconds idle, and its timers with it,
 * so the long delays are rarely reached: the next start of the worker (a page asking for the display, the popup) tries again from RETRY_MIN_MS.
 */
export const RETRY_MAX_MS = 5 * 60 * 1000;
/** The retry delay starts over only after the link stayed up this long, so a host that crashes right after its first message is not restarted every second. */
export const STABLE_MS = 30 * 1000;

export class Companion {
  status: CompanionStatus = 'off';
  state: CompanionState | null = null;
  /** Why the last connection ended, as the browser reports it (for example "Specified native messaging host not found."). */
  error = '';
  /** The error as last announced through onChange. */
  private shownError = '';
  private port: PortLike | null = null;
  private timer: Timer | undefined;
  private delay = RETRY_MIN_MS;
  /** When the first message of the current connection arrived. */
  private upSince: number | null = null;

  private readonly schedule: (fn: () => void, ms: number) => Timer;
  private readonly cancel: (t: Timer) => void;
  private readonly clock: () => number;

  constructor(private io: CompanionIo) {
    this.schedule = io.schedule?.bind(io) ?? ((fn, ms) => setTimeout(fn, ms));
    this.cancel = io.cancel?.bind(io) ?? ((t) => clearTimeout(t));
    this.clock = io.now?.bind(io) ?? (() => Date.now());
  }

  start(): void {
    if (this.port || this.timer !== undefined) return;
    this.open();
  }

  stop(): void {
    if (this.timer !== undefined) this.cancel(this.timer);
    this.timer = undefined;
    const port = this.port;
    this.port = null;
    try {
      port?.disconnect();
    } catch {
      /* already gone */
    }
    this.delay = RETRY_MIN_MS;
    this.upSince = null;
    this.error = '';
    this.set('off', null);
  }

  private open(): void {
    this.timer = undefined;
    this.upSince = null;
    let port: PortLike;
    try {
      port = this.io.connect(COMPANION_HOST);
    } catch (e) {
      this.error = e instanceof Error ? e.message : String(e);
      this.retry('missing');
      return;
    }
    this.port = port;
    this.set('connecting', this.state);
    port.onMessage.addListener((raw) => {
      if (this.port !== port) return;
      const parsed = parseCompanion(raw);
      if (!parsed) return; // another protocol version or garbage: keep the last good state
      this.upSince ??= this.clock();
      this.error = '';
      this.set('connected', parsed);
    });
    port.onDisconnect.addListener(() => {
      if (this.port !== port) return;
      this.port = null;
      this.error = this.io.lastError?.() ?? '';
      const spoke = this.upSince !== null;
      if (this.upSince !== null && this.clock() - this.upSince >= STABLE_MS) this.delay = RETRY_MIN_MS;
      this.upSince = null;
      // Disconnected before it ever spoke: Chrome does that when the host is not registered or cannot start.
      this.retry(spoke ? 'connecting' : 'missing');
    });
  }

  private retry(status: CompanionStatus): void {
    this.set(status, null); // a dead host's last answer is stale
    this.timer = this.schedule(() => this.open(), this.delay);
    this.delay = Math.min(this.delay * 2, RETRY_MAX_MS);
  }

  private set(status: CompanionStatus, state: CompanionState | null): void {
    const same =
      status === this.status && this.error === this.shownError && JSON.stringify(state) === JSON.stringify(this.state);
    this.status = status;
    this.state = state;
    this.shownError = this.error;
    if (!same) this.io.onChange();
  }
}
