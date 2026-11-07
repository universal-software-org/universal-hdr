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

const { consider, scan, destroyAll, onMutations, onScroll, resetScanner, startScanner, stopScanner, watchShadowRoots } =
  await import('../src/content/scanner');
const { applyAllSettings } = await import('../src/content/applysettings');
const { overlayByVideo, overlays, setStoredSettings } = await import('../src/content/state');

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
  startScanner();
  made.length = 0;
});
afterEach(() => {
  overlays.clear();
  document.body.innerHTML = '';
  resetScanner();
});

/** A host element with an open shadow root holding `children`. */
function shadowHost(...children: Node[]): HTMLElement {
  const host = document.createElement('div');
  host.attachShadow({ mode: 'open' }).append(...children);
  return host;
}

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
  it('finds videos in the document and in shadow roots, nested ones too', () => {
    document.body.append(videoEl(), shadowHost(videoEl(), shadowHost(videoEl())));
    scan();
    expect(made).toHaveLength(3);
  });

  it('looks for new shadow roots only every fifth scan, but searches and watches the known ones every time', () => {
    const observed: ShadowRoot[] = [];
    watchShadowRoots((root) => observed.push(root));
    const known = shadowHost();
    document.body.append(known);
    scan(); // walk
    expect(observed).toEqual([known.shadowRoot]);
    known.shadowRoot!.append(videoEl());
    const later = shadowHost(videoEl());
    document.body.append(later);
    scan(); // no walk: the video in the known root is found, the new root is not
    expect(made).toHaveLength(1);
    for (let i = 0; i < 3; i++) scan();
    expect(made).toHaveLength(1);
    scan(); // the fifth after the first: walk again
    expect(made).toHaveLength(2);
    expect(observed).toEqual([known.shadowRoot, later.shadowRoot]);
  });

  it('on a page without video the walk slows down after 15 scans, and speeds up again once a video shows', () => {
    const walkSpy = vi.spyOn(document, 'querySelectorAll');
    const walks = () => walkSpy.mock.calls.filter(([sel]) => sel === '*').length;
    for (let i = 0; i < 15; i++) scan(); // idle from now on
    expect(walks()).toBe(3); // scans 0, 5, 10
    for (let i = 15; i < 60; i++) scan();
    expect(walks()).toBe(4); // and scan 30 only
    document.body.append(videoEl());
    scan(); // the video in the document is found without a walk
    expect(made).toHaveLength(1);
    const before = walks();
    for (let i = 0; i < 10; i++) scan();
    expect(walks() - before).toBe(2); // every fifth again
  });

  it('forgets the shadow roots of removed hosts, and hands the known ones to a late watcher', () => {
    const host = shadowHost();
    document.body.append(host);
    scan();
    const observed: ShadowRoot[] = [];
    watchShadowRoots((root) => observed.push(root));
    expect(observed).toEqual([host.shadowRoot]);
    host.remove();
    host.shadowRoot!.append(videoEl());
    scan();
    expect(made).toHaveLength(0);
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

describe('onScroll', () => {
  it('a scrolling pane has the overlays of its videos placed again on the next frame, also through shadow roots; the document does not', async () => {
    const pane = document.createElement('div');
    const inPane = videoEl();
    const inShadow = videoEl();
    const outside = videoEl();
    pane.append(inPane, shadowHost(inShadow));
    document.body.append(pane, outside);
    consider(inPane);
    consider(inShadow);
    consider(outside);
    const [a, b, c] = made;
    onScroll({ target: pane } as unknown as Event);
    onScroll({ target: pane } as unknown as Event); // one placement per frame
    onScroll({ target: document } as unknown as Event);
    expect(a!.ensurePlaced).not.toHaveBeenCalled();
    await new Promise((r) => requestAnimationFrame(r));
    expect(a!.ensurePlaced).toHaveBeenCalledOnce();
    expect(b!.ensurePlaced).toHaveBeenCalledOnce();
    expect(c!.ensurePlaced).not.toHaveBeenCalled();
  });

  it('a scroll of the document re-places only sticky videos', async () => {
    const sticky = videoEl();
    sticky.style.position = 'sticky';
    const plain = videoEl();
    document.body.append(sticky, plain);
    consider(sticky);
    consider(plain);
    const [a, b] = made;
    onScroll({ target: document } as unknown as Event);
    await new Promise((r) => requestAnimationFrame(r));
    expect(a!.ensurePlaced).toHaveBeenCalledOnce();
    expect(b!.ensurePlaced).not.toHaveBeenCalled();
  });
});

describe('startScanner and stopScanner', () => {
  it('an idle scanner (no WebGPU) starts no overlay, also when the settings are applied', () => {
    resetScanner();
    const v = videoEl();
    document.body.append(v);
    applyAllSettings();
    scan();
    consider(v);
    expect(made).toHaveLength(0);
    startScanner();
    scan();
    expect(made.map((o) => o.video)).toEqual([v]);
  });

  it('a waiting video that a scan finds eligible is not waited for any more', () => {
    let ready = 0;
    const v = videoEl();
    Object.defineProperty(v, 'readyState', { get: () => ready });
    document.body.append(v);
    consider(v); // waits
    ready = 1;
    scan(); // eligible now, found by the scan without one of its events
    expect(made).toHaveLength(1);
    overlayByVideo.delete(v); // as if its overlay went away
    v.dispatchEvent(new Event('playing'));
    expect(made).toHaveLength(1); // its old listener is gone
  });

  it('lets go of a waiting video that left the page, and looks at it afresh when it comes back', () => {
    const v = videoEl(640, 360, 0);
    document.body.append(v);
    consider(v);
    v.remove();
    scan();
    const add = vi.spyOn(v, 'addEventListener');
    document.body.append(v);
    consider(v);
    expect(add).toHaveBeenCalledTimes(3); // watched again: it was forgotten, not still marked as watched
  });

  it('a stopped copy starts no overlay: not by a scan, a mutation, or a video that becomes ready later', () => {
    let ready = 0;
    const waiting = videoEl();
    Object.defineProperty(waiting, 'readyState', { get: () => ready });
    document.body.append(waiting);
    consider(waiting);
    stopScanner();
    ready = 1;
    waiting.dispatchEvent(new Event('playing'));
    const fresh = videoEl();
    document.body.append(fresh);
    scan();
    onMutations([{ addedNodes: [fresh], removedNodes: [] } as unknown as MutationRecord]);
    consider(fresh);
    expect(made).toHaveLength(0);
  });
});

describe('applyAllSettings and destroyAll', () => {
  it('re-applies the settings to every overlay while on, and looks for videos only when turned on', () => {
    document.body.append(videoEl());
    scan();
    applyAllSettings(); // the first call counts as turning on
    const later = videoEl();
    document.body.append(later);
    applyAllSettings();
    expect(made[0]!.applySettings).toHaveBeenCalledTimes(2);
    expect(made).toHaveLength(1); // a settings change does not look for new videos
    setStoredSettings({ enabled: false });
    applyAllSettings();
    setStoredSettings({ enabled: true });
    applyAllSettings();
    expect(made.map((o) => o.video)).toContain(later); // turned back on: scanned again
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
