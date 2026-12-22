// @vitest-environment happy-dom
// Video scanner contracts: eligibility, metadata-wait cleanup, shadow roots, scroll rAF batching, and stop/toggle lifecycle.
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

const { consider, scan, onMutations, onScroll, resetScanner, startScanner, stopScanner, watchShadowRoots } =
  await import('../src/content/scanner');
const { applyAllSettings } = await import('../src/content/applysettings');
const { overlayByVideo, overlays, setStoredSettings } = await import('../src/content/state');

function videoEl(w = 640, h = 360, readyState = 1): HTMLVideoElement {
  const v = document.createElement('video');
  Object.defineProperty(v, 'clientWidth', { configurable: true, get: () => w });
  Object.defineProperty(v, 'clientHeight', { configurable: true, get: () => h });
  Object.defineProperty(v, 'readyState', { configurable: true, get: () => readyState });
  return v;
}
function shadowHost(...children: Node[]): HTMLElement {
  const host = document.createElement('div');
  host.attachShadow({ mode: 'open' }).append(...children);
  return host;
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

describe('scanner contracts', () => {
  it('enforces eligibility, waits for metadata cleanly, and drops removed videos', () => {
    consider(document.createElement('div'));
    consider(videoEl()); // detached
    const small = videoEl(200, 100);
    document.body.append(small);
    consider(small);
    expect(made).toHaveLength(0);

    let ready = 0;
    const v = videoEl();
    Object.defineProperty(v, 'readyState', { get: () => ready });
    document.body.append(v);
    consider(v);
    expect(made).toHaveLength(0);
    ready = 1;
    scan(); // found by scan -> old metadata listener must be removed
    expect(made).toHaveLength(1);
    overlayByVideo.delete(v);
    v.dispatchEvent(new Event('playing'));
    expect(made).toHaveLength(1);

    v.remove();
    onMutations([{ addedNodes: [], removedNodes: [v] } as unknown as MutationRecord]);
    expect(made[0]!.destroy).toHaveBeenCalledWith('video removed', false);
  });

  it('discovers nested shadow roots and prunes removed hosts', () => {
    const observed: ShadowRoot[] = [];
    const host = shadowHost(videoEl(), shadowHost(videoEl()));
    document.body.append(videoEl(), host);
    scan();
    expect(made).toHaveLength(3);
    watchShadowRoots((r) => observed.push(r));
    expect(observed).toContain(host.shadowRoot);
    host.remove();
    host.shadowRoot!.append(videoEl());
    scan();
    expect(made).toHaveLength(3);
  });

  it('batches pane scroll placement per rAF and only re-places sticky videos on document scroll', async () => {
    const pane = document.createElement('div');
    const inPane = videoEl();
    const inShadow = videoEl();
    const sticky = videoEl();
    sticky.style.position = 'sticky';
    const plain = videoEl();
    pane.append(inPane, shadowHost(inShadow));
    document.body.append(pane, sticky, plain);
    for (const v of [inPane, inShadow, sticky, plain]) consider(v);
    const [a, b, c, d] = made;
    onScroll({ target: pane } as unknown as Event);
    onScroll({ target: pane } as unknown as Event);
    onScroll({ target: document } as unknown as Event);
    expect(a!.ensurePlaced).not.toHaveBeenCalled();
    await new Promise((r) => requestAnimationFrame(r));
    expect(a!.ensurePlaced).toHaveBeenCalledOnce();
    expect(b!.ensurePlaced).toHaveBeenCalledOnce();
    expect(c!.ensurePlaced).toHaveBeenCalledOnce();
    expect(d!.ensurePlaced).not.toHaveBeenCalled();
  });

  it('stopScanner blocks all future overlays and applyAllSettings rescans only on enabled false -> true', () => {
    const v1 = videoEl();
    document.body.append(v1);
    scan();
    applyAllSettings();
    const v2 = videoEl();
    document.body.append(v2);
    applyAllSettings();
    expect(made).toHaveLength(1);
    setStoredSettings({ enabled: false });
    applyAllSettings();
    expect(made[0]!.destroy).toHaveBeenCalledWith('disabled', false);
    setStoredSettings({ enabled: true });
    applyAllSettings();
    expect(made.map((o) => o.video)).toContain(v2);

    stopScanner();
    const v3 = videoEl();
    document.body.append(v3);
    scan();
    consider(v3);
    expect(made.map((o) => o.video)).not.toContain(v3);
  });
});
