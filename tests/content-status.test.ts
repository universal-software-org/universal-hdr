// @vitest-environment happy-dom
// The status object the popup reads from each frame.
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Overlay } from '../src/content/overlay';
import type { OverlayStatus } from '../src/shared/types';

vi.mock('../src/content/gpu', () => ({ gpuStatus: { adapterInfo: null, error: 'no adapter' } }));
const { buildStatus } = await import('../src/content/status');
const { failureLog, logFailure, overlays, setDisplay, setStoredSettings } = await import('../src/content/state');

const overlay = (o: Partial<Overlay>, status: Partial<OverlayStatus>) =>
  ({ destroyed: false, starting: false, status: () => status, ...o }) as unknown as Overlay;

beforeEach(() => {
  overlays.clear();
  failureLog.length = 0;
  setStoredSettings({ enabled: true });
  setDisplay(null);
});

describe('buildStatus', () => {
  it('reports the frame, settings, display and GPU state', () => {
    setDisplay({ id: 7, name: 'Side', isPrimary: false });
    const s = buildStatus();
    expect(s).toMatchObject({
      frame: location.href,
      enabled: true,
      display: { id: '7', name: 'Side' },
      siteDisabled: false,
      gpu: null,
      gpuError: 'no adapter',
      overlays: [],
      failures: [],
    });
  });

  it('lists running overlays only and takes HDR from them', () => {
    overlays.add(overlay({}, { hdrAvailable: true }));
    overlays.add(overlay({ starting: true }, { hdrAvailable: false }));
    overlays.add(overlay({ destroyed: true }, { hdrAvailable: false }));
    const s = buildStatus();
    expect(s.overlays).toHaveLength(1);
    expect(s.hdrAvailable).toBe(true);
  });

  it('passes on the failure log without its keys, once per source and reason', () => {
    const v = document.createElement('video');
    v.src = 'https://example.com/a.mp4';
    logFailure(v, 'too big');
    logFailure(v, 'too big');
    logFailure(null, 'no gpu');
    expect(buildStatus().failures).toEqual([
      { src: 'https://example.com/a.mp4', reason: 'too big' },
      { src: '(no src)', reason: 'no gpu' },
    ]);
  });
});
