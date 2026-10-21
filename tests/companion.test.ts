import { describe, expect, it, vi } from 'vitest';
import { Companion, RETRY_MAX_MS, RETRY_MIN_MS, STABLE_MS } from '../src/background/companion';
import type { PortLike } from '../src/background/companion';
import { COMPANION_HOST, parseCompanion } from '../src/shared/companion';

const DISPLAY = { id: '1', name: 'LG', primary: true, hdr: true, peakNits: 1000, sdrWhiteNits: 203 };

describe('parseCompanion', () => {
  it('reads a version-1 message', () => {
    expect(parseCompanion({ v: 1, ac: false, displays: [DISPLAY] })).toEqual({ ac: false, displays: [DISPLAY] });
  });
  it('rejects other versions, missing ac and non-objects', () => {
    expect(parseCompanion({ v: 2, ac: true })).toBeNull();
    expect(parseCompanion({ v: 1 })).toBeNull();
    expect(parseCompanion(null)).toBeNull();
    expect(parseCompanion('x')).toBeNull();
  });
  it('drops bad displays and keeps the good ones', () => {
    const s = parseCompanion({ v: 1, ac: true, displays: [DISPLAY, { id: 'x' }, { ...DISPLAY, peakNits: 0 }, null] });
    expect(s?.displays).toEqual([DISPLAY]);
  });
  it('treats a missing display list as none', () => {
    expect(parseCompanion({ v: 1, ac: true })).toEqual({ ac: true, displays: [] });
  });
});

function fakePort() {
  let msg: (m: unknown) => void = () => {};
  let disc: () => void = () => {};
  const port: PortLike = {
    onMessage: { addListener: (cb) => { msg = cb; } },
    onDisconnect: { addListener: (cb) => { disc = cb; } },
    disconnect: vi.fn(),
  };
  return { port, say: (m: unknown) => msg(m), drop: () => disc() };
}

function harness() {
  const ports: ReturnType<typeof fakePort>[] = [];
  const timers: { fn: () => void; ms: number }[] = [];
  const onChange = vi.fn();
  const connect = vi.fn((_host: string) => {
    const p = fakePort();
    ports.push(p);
    return p.port;
  });
  const c = new Companion(connect, onChange, ((fn: () => void, ms: number) => { timers.push({ fn, ms }); return timers.length as never; }), () => {});
  return { c, ports, timers, onChange, connect };
}

describe('Companion', () => {
  it('connects to the host and reports the first message', () => {
    const h = harness();
    h.c.start();
    expect(h.connect).toHaveBeenCalledWith(COMPANION_HOST);
    expect(h.c.status).toBe('connecting');
    h.ports[0]!.say({ v: 1, ac: true, displays: [] });
    expect(h.c.status).toBe('connected');
    expect(h.c.state).toEqual({ ac: true, displays: [] });
  });
  it('ignores garbage and keeps the last good state', () => {
    const h = harness();
    h.c.start();
    h.ports[0]!.say({ v: 1, ac: false, displays: [] });
    h.ports[0]!.say({ v: 9 });
    expect(h.c.state?.ac).toBe(false);
  });
  it('a disconnect before any message means the host is missing, and retries with a growing delay', () => {
    const h = harness();
    h.c.start();
    h.ports[0]!.drop();
    expect(h.c.status).toBe('missing');
    expect(h.timers[0]!.ms).toBe(RETRY_MIN_MS);
    h.timers[0]!.fn();
    h.ports[1]!.drop();
    expect(h.timers[1]!.ms).toBe(RETRY_MIN_MS * 2);
    for (let i = 0; i < 20; i++) { h.timers.at(-1)!.fn(); h.ports.at(-1)!.drop(); }
    expect(h.timers.at(-1)!.ms).toBe(RETRY_MAX_MS);
  });
  it('a disconnect after it spoke clears the stale state and reconnects', () => {
    const h = harness();
    h.c.start();
    h.ports[0]!.say({ v: 1, ac: true, displays: [] });
    h.ports[0]!.drop();
    expect(h.c.status).toBe('connecting');
    expect(h.c.state).toBeNull();
    h.timers[0]!.fn();
    expect(h.connect).toHaveBeenCalledTimes(2);
  });
  it('a host that keeps crashing after its first message is retried with a growing delay, not every second', () => {
    let t = 0;
    const timers: { fn: () => void; ms: number }[] = [];
    const ports: ReturnType<typeof fakePort>[] = [];
    const c = new Companion((_h) => { const p = fakePort(); ports.push(p); return p.port; }, () => {}, ((fn: () => void, ms: number) => { timers.push({ fn, ms }); return 1 as never; }), () => {}, () => undefined, () => t);
    c.start();
    for (let i = 0; i < 4; i++) {
      ports.at(-1)!.say({ v: 1, ac: true, displays: [] });
      t += 2000; // up for 2 s only
      ports.at(-1)!.drop();
      timers.at(-1)!.fn();
    }
    expect(timers.map((x) => x.ms)).toEqual([1000, 2000, 4000, 8000]);
  });
  it('the delay starts over once the link stayed up long enough', () => {
    let t = 0;
    const timers: { fn: () => void; ms: number }[] = [];
    const ports: ReturnType<typeof fakePort>[] = [];
    const c = new Companion((_h) => { const p = fakePort(); ports.push(p); return p.port; }, () => {}, ((fn: () => void, ms: number) => { timers.push({ fn, ms }); return 1 as never; }), () => {}, () => undefined, () => t);
    c.start();
    ports[0]!.drop(); // never spoke: 1 s, then the delay doubles
    timers[0]!.fn();
    ports[1]!.say({ v: 1, ac: true, displays: [] });
    t += STABLE_MS;
    ports[1]!.drop();
    expect(timers.at(-1)!.ms).toBe(RETRY_MIN_MS); // a stable link ends: the retry starts from the shortest delay again
    timers.at(-1)!.fn();
    ports[2]!.drop();
    expect(timers.at(-1)!.ms).toBe(RETRY_MIN_MS * 2); // and it grows again from there
  });
  it('a throwing connect counts as missing', () => {
    const h = harness();
    h.connect.mockImplementationOnce(() => { throw new Error('no'); });
    h.c.start();
    expect(h.c.status).toBe('missing');
  });
  it('stop disconnects, clears state and tells listeners', () => {
    const h = harness();
    h.c.start();
    h.ports[0]!.say({ v: 1, ac: true, displays: [] });
    h.onChange.mockClear();
    h.c.stop();
    expect(h.ports[0]!.port.disconnect).toHaveBeenCalled();
    expect(h.c.status).toBe('off');
    expect(h.c.state).toBeNull();
    expect(h.onChange).toHaveBeenCalledTimes(1);
  });
  it('keeps the browser\'s reason when the host cannot be started, and forgets it once the host speaks', () => {
    const ports: ReturnType<typeof fakePort>[] = [];
    let reason: string | undefined = 'Specified native messaging host not found.';
    const c = new Companion((_h) => { const p = fakePort(); ports.push(p); return p.port; }, () => {}, ((_fn: () => void, _ms: number) => 1 as never), () => {}, () => reason);
    c.start();
    ports[0]!.drop();
    expect(c.status).toBe('missing');
    expect(c.error).toBe('Specified native messaging host not found.');
    reason = undefined;
    c.stop();
    expect(c.error).toBe('');
    c.start();
    ports[1]!.say({ v: 1, ac: true, displays: [] });
    expect(c.error).toBe('');
  });
  it('keeps the message of a connect that throws', () => {
    const h = harness();
    h.connect.mockImplementationOnce(() => { throw new Error('Access forbidden'); });
    h.c.start();
    expect(h.c.error).toBe('Access forbidden');
  });
  it('does not notify when nothing changed', () => {
    const h = harness();
    h.c.start();
    h.ports[0]!.say({ v: 1, ac: true, displays: [] });
    h.onChange.mockClear();
    h.ports[0]!.say({ v: 1, ac: true, displays: [] });
    expect(h.onChange).not.toHaveBeenCalled();
  });
});

import { autoPeak, matchCompanionDisplay } from '../src/shared/companion';
import type { CompanionDisplay } from '../src/shared/companion';

const D = (over: Partial<CompanionDisplay>): CompanionDisplay => ({ id: '1', name: 'A', primary: false, hdr: true, peakNits: 1000, sdrWhiteNits: 203, ...over });

describe('matchCompanionDisplay', () => {
  const a = D({ id: 'a', name: 'LG OLED', primary: true });
  const b = D({ id: 'b', name: 'Dell' });
  it('matches by name, ignoring case', () => {
    expect(matchCompanionDisplay([a, b], { name: 'dell', isPrimary: false })).toBe(b);
  });
  it('tells same-named monitors apart by the primary flag', () => {
    const c = D({ id: 'c', name: 'LG OLED' });
    expect(matchCompanionDisplay([c, a], { name: 'LG OLED', isPrimary: true })).toBe(a);
    expect(matchCompanionDisplay([c, a], { name: 'LG OLED', isPrimary: false })).toBe(c);
  });
  it('falls back to the primary monitor, then to the only monitor', () => {
    expect(matchCompanionDisplay([a, b], { name: '', isPrimary: true })).toBe(a);
    expect(matchCompanionDisplay([b], { name: 'x', isPrimary: false })).toBe(b);
  });
  it('gives up when it cannot tell two monitors apart', () => {
    expect(matchCompanionDisplay([a, b], { name: 'unknown', isPrimary: false })).toBeNull();
  });
  it('without any hint uses the primary monitor', () => {
    expect(matchCompanionDisplay([b, a], null)).toBe(a);
    expect(matchCompanionDisplay([], null)).toBeNull();
  });
});

describe('autoPeak', () => {
  it('uses the monitor numbers, clamped to the slider ranges', () => {
    expect(autoPeak(D({ peakNits: 1234.4, sdrWhiteNits: 240.6 }))).toEqual({ peakNits: 1234, paperWhite: 241 });
    expect(autoPeak(D({ peakNits: 9000, sdrWhiteNits: 900 }))).toEqual({ peakNits: 4000, paperWhite: 400 });
  });
  it('does not trust a white level at the Windows minimum and uses the reference white for the peak', () => {
    expect(autoPeak(D({ peakNits: 702, sdrWhiteNits: 80 }))).toEqual({ peakNits: 702, paperWhite: 155 });
    expect(autoPeak(D({ peakNits: 1000, sdrWhiteNits: 80 }))).toEqual({ peakNits: 1000, paperWhite: 203 });
    expect(autoPeak(D({ peakNits: 100, sdrWhiteNits: 20 }))).toEqual({ peakNits: 400, paperWhite: 101 });
    expect(autoPeak(D({ peakNits: 1000, sdrWhiteNits: 81 }))).toEqual({ peakNits: 1000, paperWhite: 81 });
  });
  it('is null when the monitor is not in HDR mode or unknown', () => {
    expect(autoPeak(D({ hdr: false }))).toBeNull();
    expect(autoPeak(null)).toBeNull();
  });
});

import { parseRememberedDisplays } from '../src/shared/companion';

describe('parseRememberedDisplays', () => {
  it('reads back what was stored and drops anything else', () => {
    expect(parseRememberedDisplays([DISPLAY])).toEqual([DISPLAY]);
    expect(parseRememberedDisplays([DISPLAY, { id: 'x' }, null])).toEqual([DISPLAY]);
    expect(parseRememberedDisplays(undefined)).toEqual([]);
    expect(parseRememberedDisplays({ not: 'a list' })).toEqual([]);
  });
});
