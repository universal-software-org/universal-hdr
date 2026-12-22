import { describe, expect, it, vi } from 'vitest';
import { Companion, RETRY_MAX_MS, RETRY_MIN_MS, STABLE_MS } from '../src/background/companion';
import type { PortLike } from '../src/background/companion';
import {
  COMPANION_HOST,
  matchCompanionDisplay,
  parseCompanion,
  parseRememberedDisplays,
  type CompanionDisplay,
} from '../src/shared/companion';

const display = (over: Partial<CompanionDisplay> = {}): CompanionDisplay => ({
  id: '1',
  name: 'A',
  primary: false,
  hdr: true,
  peakNits: 1000,
  sdrWhiteNits: 203,
  ...over,
});
const DISPLAY = display({ name: 'LG', primary: true });

function harness(opts: { now?: () => number; lastError?: () => string | undefined } = {}) {
  const ports: { port: PortLike; say: (m: unknown) => void; drop: () => void }[] = [];
  const timers: { fn: () => void; ms: number }[] = [];
  const onChange = vi.fn();
  const connect = vi.fn((_host: string) => {
    let msg: (m: unknown) => void = () => {};
    let disc: () => void = () => {};
    const port: PortLike = {
      onMessage: { addListener: (cb) => (msg = cb) },
      onDisconnect: { addListener: (cb) => (disc = cb) },
      disconnect: vi.fn(),
    };
    ports.push({ port, say: (m) => msg(m), drop: () => disc() });
    return port;
  });
  const c = new Companion({
    connect,
    onChange,
    schedule: (fn, ms) => {
      timers.push({ fn, ms });
      return timers.length as never;
    },
    cancel: () => {},
    ...opts,
  });
  return { c, ports, timers, onChange, connect };
}

describe('parseCompanion, parseRememberedDisplays & matchCompanionDisplay', () => {
  it('validates v1 messages, filters bad displays, and normalizes ids', () => {
    expect(parseCompanion({ v: 1, ac: false, displays: [DISPLAY, { id: 'x' }, { ...DISPLAY, peakNits: 0 }] })).toEqual({
      ac: false,
      displays: [DISPLAY],
    });
    for (const bad of [{ v: 2, ac: true }, { v: 1 }, null, 'x']) expect(parseCompanion(bad)).toBeNull();
    expect(parseCompanion({ v: 1, ac: true, displays: [{ ...DISPLAY, id: 7 }] })?.displays[0]?.id).toBe('7');
    expect(parseRememberedDisplays([DISPLAY, null])).toEqual([DISPLAY]);
    expect(parseRememberedDisplays('nope')).toEqual([]);
  });

  it('matches by case-insensitive name, primary disambiguation, single fallback, and null on ambiguity', () => {
    const a = display({ id: 'a', name: 'LG OLED', primary: true });
    const b = display({ id: 'b', name: 'Dell' });
    const c = display({ id: 'c', name: 'LG OLED' });
    expect(matchCompanionDisplay([a, b], { name: 'dell', isPrimary: false })).toBe(b);
    expect(matchCompanionDisplay([c, a], { name: 'LG OLED', isPrimary: true })).toBe(a);
    expect(matchCompanionDisplay([c, a], { name: 'LG OLED', isPrimary: false })).toBe(c);
    expect(matchCompanionDisplay([b], { name: 'x', isPrimary: false })).toBe(b);
    expect(matchCompanionDisplay([a, b], { name: 'unknown', isPrimary: false })).toBeNull();
    expect(matchCompanionDisplay([b, a], null)).toBe(a);
  });
});

describe('Companion backoff & lifecycle', () => {
  it('connects, ignores garbage/duplicate states, handles throwing connect & lastError, and stops cleanly', () => {
    let reason: string | undefined = 'host not found';
    const h = harness({ lastError: () => reason });
    h.c.start();
    expect(h.connect).toHaveBeenCalledWith(COMPANION_HOST);
    h.ports[0]!.drop();
    expect(h.c.status).toBe('missing');
    expect(h.c.error).toBe('host not found');

    reason = undefined;
    h.timers[0]!.fn();
    h.ports[1]!.say({ v: 1, ac: true, displays: [] });
    expect(h.c.status).toBe('connected');
    expect(h.c.error).toBe('');
    h.onChange.mockClear();
    h.ports[1]!.say({ v: 1, ac: true, displays: [] }); // duplicate
    h.ports[1]!.say({ v: 9 }); // garbage
    expect(h.onChange).not.toHaveBeenCalled();

    h.c.stop();
    expect(h.ports[1]!.port.disconnect).toHaveBeenCalled();
    expect(h.c.status).toBe('off');
    expect(h.c.state).toBeNull();

    h.connect.mockImplementationOnce(() => {
      throw new Error('Access forbidden');
    });
    h.c.start();
    expect(h.c.status).toBe('missing');
    expect(h.c.error).toBe('Access forbidden');
  });

  it('grows backoff up to RETRY_MAX_MS on rapid crashes and resets after STABLE_MS', () => {
    let t = 0;
    const { c, ports, timers } = harness({ now: () => t });
    c.start();
    for (let i = 0; i < 4; i++) {
      ports.at(-1)!.say({ v: 1, ac: true, displays: [] });
      t += 2000;
      ports.at(-1)!.drop();
      timers.at(-1)!.fn();
    }
    expect(timers.map((x) => x.ms)).toEqual([RETRY_MIN_MS, RETRY_MIN_MS * 2, RETRY_MIN_MS * 4, RETRY_MIN_MS * 8]);

    ports.at(-1)!.say({ v: 1, ac: true, displays: [] });
    t += STABLE_MS;
    ports.at(-1)!.drop();
    expect(timers.at(-1)!.ms).toBe(RETRY_MIN_MS);

    for (let i = 0; i < 15; i++) {
      timers.at(-1)!.fn();
      ports.at(-1)!.drop();
    }
    expect(timers.at(-1)!.ms).toBe(RETRY_MAX_MS);
  });
});
