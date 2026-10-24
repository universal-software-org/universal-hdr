// @vitest-environment happy-dom
// Video detection against a fake Overlay: which <video> elements get one, when an ineligible one is looked at again, and when overlays go.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const made: FakeOverlay[] = [];
class FakeOverlay {
  start = vi.fn(async () => {});
  destroy = vi.fn();
  ensurePlaced = vi.fn();
  watchdog = vi.fn();
  applySettings = vi.fn();
  constructor(readonly video: HTMLVideoElement) {
    made.push(this);
  }
}
vi.mock('../src/content/overlay', () => ({ Overlay: FakeOverlay }));

const { consider, scan, destroyAll, onMutations, applyAllSettings } = await import('../src/content/scanner');
const { overlays, setStoredSettings } = await import('../src/content/state');

/** A <video> with metadata and a layout size (happy-dom does no layout). */
function videoEl(w = 640, h = 360, readyState = 1): HTMLVideoElement {
  const v = document.createElement('video');
  Object.defineProperty(v, 'clientWidth', { configurable: true, get: () => w });
  Object.defineProperty(v, 'clientHeight', { configurable: true, get: () => h });
  Object.defineProperty(v, 'readyState', { configurable: true, get: () => readyState });
  return v;
}

beforeEach(() => {
  setStoredSettings({ enabled: true });
  made.length = 0;
});
afterEach(() => {
  overlays.clear();
  document.body.innerHTML = '';
});

describe('consider', () => {
  it('starts one overlay for an eligible video, once', () => {
    const v = videoEl();
    document.body.append(v);
    consider(v);
    consider(v);
    expect(made).toHaveLength(1);
    expect(made[0]!.start).toHaveBeenCalledOnce();
    expect(overlays.size).toBe(1);
  });

  it('ignores other elements, detached and too-small videos', () => {
    consider(document.createElement('div'));
    consider(videoEl()); // not in the document
    const small = videoEl(200, 100);
    document.body.append(small);
    consider(small);
    expect(made).toHaveLength(0);
  });

  it('looks at a video again once it reports metadata', () => {
    let ready = 0;
    const v = videoEl();
    Object.defineProperty(v, 'readyState', { get: () => ready });
    document.body.append(v);
    consider(v);
    expect(made).toHaveLength(0);
    ready = 1;
    v.dispatchEvent(new Event('loadedmetadata'));
    expect(made).toHaveLength(1);
  });

  it('does nothing while the extension is off', () => {
    setStoredSettings({ enabled: false });
    const v = videoEl();
    document.body.append(v);
    consider(v);
    expect(made).toHaveLength(0);
  });
});

describe('scan', () => {
  it('finds videos in the document and in shadow roots', () => {
    const host = document.createElement('div');
    host.attachShadow({ mode: 'open' }).append(videoEl());
    document.body.append(videoEl(), host);
    scan();
    expect(made).toHaveLength(2);
  });

  it('keeps connected overlays placed and drops the ones whose video left', () => {
    const a = videoEl();
    const b = videoEl();
    document.body.append(a, b);
    scan();
    b.remove();
    scan();
    const [oa, ob] = made;
    expect(oa!.ensurePlaced).toHaveBeenCalled();
    expect(oa!.watchdog).toHaveBeenCalled();
    expect(ob!.destroy).toHaveBeenCalledWith('video removed', false);
  });
});

describe('onMutations', () => {
  it('considers added videos, also nested ones, and drops removed ones', () => {
    const wrap = document.createElement('div');
    const nested = videoEl();
    wrap.append(nested);
    const direct = videoEl();
    document.body.append(wrap, direct);
    onMutations([
      { addedNodes: [wrap, direct, document.createTextNode('x')], removedNodes: [] } as unknown as MutationRecord,
    ]);
    expect(made.map((o) => o.video)).toEqual([nested, direct]);
    direct.remove();
    onMutations([{ addedNodes: [], removedNodes: [direct] } as unknown as MutationRecord]);
    expect(made[1]!.destroy).toHaveBeenCalledWith('video removed', false);
    expect(made[0]!.destroy).not.toHaveBeenCalled();
  });
});

describe('applyAllSettings and destroyAll', () => {
  it('re-applies the settings to every overlay while on', () => {
    document.body.append(videoEl());
    scan();
    applyAllSettings();
    expect(made[0]!.applySettings).toHaveBeenCalledOnce();
  });

  it('removes every overlay when turned off', () => {
    document.body.append(videoEl());
    scan();
    setStoredSettings({ enabled: false });
    applyAllSettings();
    expect(made[0]!.destroy).toHaveBeenCalledWith('disabled', false);
    destroyAll('x');
    expect(made[0]!.destroy).toHaveBeenCalledWith('x', false);
  });
});
