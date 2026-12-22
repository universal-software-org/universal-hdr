// @vitest-environment happy-dom
import fc from 'fast-check';
import { h, render } from 'preact';
import { describe, expect, it } from 'vitest';
import { SLIDERS, describePagePower, powerLines, statusBlocks } from '../src/popup/status';
import type { StatusBlock, StatusLine } from '../src/popup/status';
import { Line, StatusLines } from '../src/popup/view';
import { DEFAULTS } from '../src/shared/settings';
import type { OverlayStatus, StatusFrame } from '../src/shared/types';

const overlay = (over: Partial<OverlayStatus> = {}): OverlayStatus => ({
  w: 1920,
  h: 1080,
  srcW: 1280,
  srcH: 720,
  fps: 30,
  state: 'running',
  hdrAvailable: true,
  toneMapping: true,
  sourceHdr: false,
  sourceTransfer: null,
  colorSpace: 'srgb-linear',
  encoding: 'linear',
  upscaler: 'EASU',
  tier: 'low',
  hdrOn: true,
  vsrOn: true,
  upscalerNote: null,
  adaptive: 0.6,
  ...over,
});

const frame = (over: Partial<StatusFrame> = {}): StatusFrame => ({
  frame: 'https://example.com/',
  supported: true,
  secureContext: true,
  platform: 'Windows',
  enabled: true,
  display: null,
  profileActive: false,
  siteDisabled: false,
  gpu: { vendor: 'nvidia', architecture: 'ada', device: '', description: 'RTX' },
  gpuError: null,
  hdrAvailable: true,
  displayHdr: true,
  power: { state: 'plugged', source: 'battery-api' },
  overlays: [overlay()],
  failures: [],
  ...over,
});

const flat = (blocks: StatusBlock[]): StatusLine[] => blocks.flatMap((b) => (Array.isArray(b) ? b : [b]));
const find = (blocks: StatusBlock[], key: string) => flat(blocks).find((l) => l.key === key);
const items = (blocks: StatusBlock[]) => blocks.filter((b): b is StatusLine[] => Array.isArray(b));

describe('SLIDERS & Line XSS safety', () => {
  it('formats nits, percentages, blackFloor (/255), and shadowGamma (2.20x)', () => {
    expect(SLIDERS.paperWhite(203.5)).toBe('204 nits');
    expect(SLIDERS.sharpness('0.6')).toBe('60%');
    expect(SLIDERS.blackFloor(0.006)).toBe('2/255');
    expect(SLIDERS.shadowGamma(1.08)).toBe('gamma 2.38');
  });

  it('renders StatusLines as text, never raw HTML', () => {
    fc.assert(
      fc.property(fc.string(), fc.string(), (key, value) => {
        const root = document.createElement('div');
        render(h(Line, { line: { key, value: `<img src=x>${value}` } }), root);
        expect(root.querySelector('img')).toBeNull();
      }),
      { numRuns: 50 },
    );
    const root = document.createElement('div');
    render(h(StatusLines, { blocks: [{ key: 'GPU', value: 'x' }, [{ key: 'Video 1', value: 'y' }]] }), root);
    expect(Array.from(root.children).map((c) => c.className)).toEqual(['status-line', 'overlay-item']);
  });
});

describe('statusBlocks aggregation', () => {
  it('handles empty frames and unsupported WebGPU precedence', () => {
    expect(find(statusBlocks([]), 'Page')?.cls).toBe('warn');
    expect(find(statusBlocks([frame({ supported: false, gpuError: 'HTTPS only' })]), 'WebGPU')).toMatchObject({
      value: 'HTTPS only',
      cls: 'bad',
    });
    expect(find(statusBlocks([frame({ supported: false }), frame()]), 'WebGPU')).toBeUndefined();
  });

  it('enforces multi-frame state, HDR output (same-frame requirement), and failure dedupe', () => {
    // HDR output requires hdrAvailable AND overlays on the SAME frame
    const split = statusBlocks([frame({ hdrAvailable: true, overlays: [] }), frame({ hdrAvailable: false })]);
    expect(find(split, 'HDR output')?.value).toBe('inactive (SDR clamp)');
    expect(find(statusBlocks([frame({ overlays: [overlay({ hdrOn: false })] }), frame()]), 'HDR output')?.value).toBe(
      'active',
    );
    expect(find(statusBlocks([frame({ overlays: [overlay({ hdrOn: false })] })]), 'HDR output')?.value).toBe(
      'off (HDR switched off)',
    );
    // disabled wins over siteDisabled
    expect(find(statusBlocks([frame(), frame({ enabled: false, siteDisabled: true })]), 'State')?.value).toBe(
      'disabled',
    );
    expect(find(statusBlocks([frame(), frame({ siteDisabled: true })]), 'State')?.value).toBe('disabled on this site');
    // native HDR source transfer + failure dedupe across frames
    const b = statusBlocks([
      frame({
        overlays: [overlay({ sourceHdr: true, sourceTransfer: 'pq' })],
        failures: [
          { src: 'a', reason: 'r' },
          { src: 'a', reason: 'r' },
        ],
      }),
      frame({
        overlays: [],
        failures: [
          { src: 'a', reason: 'r' },
          { src: 'b', reason: 'r' },
        ],
      }),
    ]);
    expect(find(b, 'Source')?.value).toContain('native HDR (PQ)');
    expect(items(b)).toHaveLength(3); // 1 video + 2 unique failures
  });

  it('formats powerLines for plugged, unknown, and battery combinations', () => {
    expect(describePagePower({ state: 'unknown', source: 'none' }).used).toContain('treated as on battery');
    expect(powerLines({ state: 'plugged', source: 'app' }, DEFAULTS)).toHaveLength(1);
    expect(
      powerLines({ state: 'battery', source: 'setting' }, { ...DEFAULTS, batteryHdr: false, batteryVsr: false }).at(-1),
    ).toMatchObject({
      value: 'extension off',
      cls: 'warn',
    });
  });
});
