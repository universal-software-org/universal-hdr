// @vitest-environment happy-dom
import { h, render } from 'preact';
import { describe, expect, it } from 'vitest';
import { DEFAULTS } from '../src/shared/settings';
import { SLIDERS, describePagePower, powerLines, statusBlocks } from '../src/popup/status';
import type { StatusBlock, StatusLine } from '../src/popup/status';
import { Line, StatusLines } from '../src/popup/view';
import type { OverlayStatus, StatusFrame } from '../src/shared/types';

function overlay(over: Partial<OverlayStatus> = {}): OverlayStatus {
  return {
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
  };
}

function frame(over: Partial<StatusFrame> = {}): StatusFrame {
  return {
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
  };
}

interface Row {
  key: string;
  value: string;
  cls: string;
}
let blocks: StatusBlock[] = [];
const show = (frames: StatusFrame[]): void => {
  blocks = statusBlocks(frames);
};

const row = (l: StatusLine): Row => ({ key: l.key, value: l.value, cls: l.cls ?? '' });
/** Every line, or the lines of one item. */
function rows(scope?: StatusLine[]): Row[] {
  return (scope ?? blocks.flatMap((b) => (Array.isArray(b) ? b : [b]))).map(row);
}
const find = (key: string, scope?: StatusLine[]): Row | undefined => rows(scope).find((r) => r.key === key);
/** The per-video and fallback groups. */
const items = (): StatusLine[][] => blocks.filter((b): b is StatusLine[] => Array.isArray(b));
/** Lines of their own (not inside an item). */
const topRows = (): Row[] => blocks.filter((b): b is StatusLine => !Array.isArray(b)).map(row);

describe('SLIDERS formatters', () => {
  it('has exactly the nine slider keys', () => {
    expect(Object.keys(SLIDERS)).toEqual([
      'paperWhite',
      'peakNits',
      'hdrStrength',
      'saturation',
      'blackFloor',
      'shadowGamma',
      'sharpness',
      'adaptive',
    ]);
  });
  it('nits sliders round to integers', () => {
    expect(SLIDERS.paperWhite(203.4)).toBe('203 nits');
    expect(SLIDERS.paperWhite(203.5)).toBe('204 nits');
    expect(SLIDERS.peakNits('1000')).toBe('1000 nits');
  });
  it('fraction sliders show as percentages', () => {
    expect(SLIDERS.hdrStrength(0.75)).toBe('75%');
    expect(SLIDERS.saturation(1)).toBe('100%');
    expect(SLIDERS.sharpness('0.6')).toBe('60%');
    expect(SLIDERS.adaptive(0.6)).toBe('60%');
  });
  it('blackFloor shows the removed 8-bit code', () => {
    expect(SLIDERS.blackFloor(0.006)).toBe('2/255');
    expect(SLIDERS.blackFloor(0)).toBe('0/255');
    expect(SLIDERS.blackFloor('0.02')).toBe('5/255');
  });
  it('shadowGamma shows the display gamma at mid-gray', () => {
    expect(SLIDERS.shadowGamma(1)).toBe('gamma 2.20');
    expect(SLIDERS.shadowGamma(1.08)).toBe('gamma 2.38');
  });
});

describe('Line', () => {
  const draw = (l: StatusLine): HTMLElement => {
    const root = document.createElement('div');
    render(h(Line, { line: l }), root);
    return root.firstElementChild as HTMLElement;
  };
  it('draws .status-line > span.k + span with the optional class', () => {
    const el = draw({ key: 'Key', value: 'Val', cls: 'ok' });
    expect(el.className).toBe('status-line');
    expect(el.children[0]?.className).toBe('k');
    expect(el.children[0]?.textContent).toBe('Key: ');
    expect(el.children[1]?.className).toBe('ok');
    expect(el.children[1]?.textContent).toBe('Val');
  });
  it('omits the class when none is given', () => {
    expect(draw({ key: 'a', value: 'b' }).children[1]?.hasAttribute('class')).toBe(false);
  });
  it('draws text, never HTML', () => {
    expect(draw({ key: 'x', value: '<img src=x onerror=1>' }).querySelector('img')).toBeNull();
  });
  it('groups draw as .overlay-item after the lines before them', () => {
    const root = document.createElement('div');
    render(h(StatusLines, { blocks: [{ key: 'GPU', value: 'x' }, [{ key: 'Video 1', value: 'y' }]] }), root);
    expect(Array.from(root.children).map((c) => c.className)).toEqual(['status-line', 'overlay-item']);
    expect(root.querySelector('.overlay-item .status-line .k')?.textContent).toBe('Video 1: ');
  });
});

describe('statusBlocks', () => {
  it('no frames', () => {
    show([]);
    expect(rows()).toEqual([{ key: 'Page', value: 'extension not active on this page', cls: 'warn' }]);
  });

  describe('unsupported WebGPU', () => {
    it('shows the first frame gpuError and stops', () => {
      show([
        frame({ supported: false, gpuError: 'WebGPU requires a secure context (HTTPS)' }),
        frame({ supported: false, gpuError: 'other' }),
      ]);
      expect(rows()).toEqual([{ key: 'WebGPU', value: 'WebGPU requires a secure context (HTTPS)', cls: 'bad' }]);
    });
    it("falls back to 'not available'", () => {
      show([frame({ supported: false, gpuError: null })]);
      expect(rows()).toEqual([{ key: 'WebGPU', value: 'not available', cls: 'bad' }]);
    });
    it('is not triggered when any frame is supported', () => {
      show([frame({ supported: false }), frame()]);
      expect(find('WebGPU')).toBeUndefined();
      expect(find('GPU')).toBeDefined();
    });
  });

  describe('GPU line', () => {
    it('joins vendor / architecture / description', () => {
      show([frame()]);
      expect(find('GPU')).toEqual({ key: 'GPU', value: 'nvidia / ada / RTX', cls: '' });
    });
    it('uses device when architecture is empty', () => {
      show([frame({ gpu: { vendor: 'amd', architecture: '', device: 'navi', description: '' } })]);
      expect(find('GPU')?.value).toBe('amd / navi');
    });
    it('hidden-adapter message when all fields are empty', () => {
      show([frame({ gpu: { vendor: '', architecture: '', device: '', description: '' } })]);
      expect(find('GPU')?.value).toBe('WebGPU active (adapter details hidden by the browser)');
    });
    it('not initialised when no frame has a gpu', () => {
      show([frame({ gpu: null, overlays: [] })]);
      expect(find('GPU')).toEqual({ key: 'GPU', value: 'not initialised yet (no video eligible)', cls: 'warn' });
    });
    it('prefers the first frame that has a gpu', () => {
      show([
        frame({ gpu: null, overlays: [] }),
        frame({ gpu: { vendor: 'intel', architecture: '', device: '', description: '' } }),
      ]);
      expect(find('GPU')?.value).toBe('intel');
    });
  });

  describe('display HDR / tone mapping / output', () => {
    it('display HDR on', () => {
      show([frame()]);
      expect(find('Display HDR')).toEqual({ key: 'Display HDR', value: 'on', cls: 'ok' });
    });
    it('display HDR off', () => {
      show([frame({ displayHdr: false })]);
      expect(find('Display HDR')).toEqual({
        key: 'Display HDR',
        value: 'off - HDR is disabled for this display in the OS, SDR output only',
        cls: 'warn',
      });
    });
    it('display HDR is on if any frame reports it', () => {
      show([frame({ displayHdr: false }), frame({ displayHdr: true })]);
      expect(find('Display HDR')?.value).toBe('on');
    });
    it('tone mapping + HDR output lines when overlays exist', () => {
      show([frame()]);
      expect(find('Extended tone mapping')).toEqual({ key: 'Extended tone mapping', value: 'available', cls: 'ok' });
      expect(find('HDR output')).toEqual({ key: 'HDR output', value: 'active', cls: 'ok' });
    });
    it('tone mapping unavailable / HDR output inactive', () => {
      show([frame({ hdrAvailable: false, overlays: [overlay({ toneMapping: false })] })]);
      expect(find('Extended tone mapping')).toEqual({
        key: 'Extended tone mapping',
        value: 'unavailable',
        cls: 'warn',
      });
      expect(find('HDR output')).toEqual({ key: 'HDR output', value: 'inactive (SDR clamp)', cls: 'warn' });
    });
    it('no tone/HDR-output lines without overlays', () => {
      show([frame({ overlays: [] })]);
      expect(find('Extended tone mapping')).toBeUndefined();
      expect(find('HDR output')).toBeUndefined();
    });
    it('HDR output needs hdrAvailable AND overlays on the same frame', () => {
      show([frame({ hdrAvailable: true, overlays: [] }), frame({ hdrAvailable: false })]);
      expect(find('HDR output')?.value).toBe('inactive (SDR clamp)');
    });
    it('HDR output is off while the effective HDR switch is off (its own switch, or its battery switch on battery)', () => {
      show([frame({ overlays: [overlay({ hdrOn: false })] })]);
      expect(find('HDR output')).toEqual({ key: 'HDR output', value: 'off (HDR switched off)', cls: 'warn' });
    });
    it('HDR output stays active while one overlay of the tab runs it', () => {
      show([frame({ overlays: [overlay({ hdrOn: false })] }), frame()]);
      expect(find('HDR output')?.value).toBe('active');
    });
  });

  describe('State line', () => {
    it('absent when enabled and site allowed', () => {
      show([frame()]);
      expect(topRows().find((r) => r.key === 'State')).toBeUndefined();
    });
    it('disabled', () => {
      show([frame({ enabled: false, overlays: [] })]);
      expect(topRows().find((r) => r.key === 'State')).toEqual({ key: 'State', value: 'disabled', cls: 'warn' });
    });
    it('disabled on this site', () => {
      show([frame({ siteDisabled: true, overlays: [] })]);
      expect(topRows().find((r) => r.key === 'State')).toEqual({
        key: 'State',
        value: 'disabled on this site',
        cls: 'warn',
      });
    });
    it('"disabled" wins over site-disabled; any non-enabled frame counts', () => {
      show([frame(), frame({ enabled: false, siteDisabled: true })]);
      expect(topRows().find((r) => r.key === 'State')?.value).toBe('disabled');
    });
    it('site-disabled if any frame is', () => {
      show([frame(), frame({ siteDisabled: true })]);
      expect(topRows().find((r) => r.key === 'State')?.value).toBe('disabled on this site');
    });
  });

  describe('per-video items', () => {
    it('Video / FPS / State / Upscaler / Canvas lines', () => {
      show([frame()]);
      const [it0] = items();
      expect(it0).toBeDefined();
      expect(rows(it0)).toEqual([
        { key: 'Video 1', value: '1280x720 → 1920x1080', cls: '' },
        { key: 'FPS', value: '30', cls: '' },
        { key: 'State', value: 'running', cls: '' },
        { key: 'Upscaler', value: 'EASU', cls: '' },
        { key: 'Canvas', value: 'srgb-linear, linear output', cls: '' },
      ]);
    });
    it('Upscaler line shows Lanczos3', () => {
      show([frame({ overlays: [overlay({ upscaler: 'Lanczos3' })] })]);
      expect(find('Upscaler')?.value).toBe('Lanczos3');
    });
    it('Upscaler note shows why AI is not running', () => {
      show([
        frame({
          overlays: [overlay({ upscalerNote: { text: 'AI unavailable, using EASU: boom', severity: 'error' } })],
        }),
      ]);
      expect(find('Upscaler note')).toMatchObject({ value: 'AI unavailable, using EASU: boom', cls: 'bad' });
      show([
        frame({ overlays: [overlay({ upscalerNote: { text: 'AI only runs when upscaled', severity: 'warn' } })] }),
      ]);
      expect(find('Upscaler note')?.cls).toBe('warn');
    });
    it('Upscaler line omitted when empty', () => {
      show([frame({ overlays: [overlay({ upscaler: '' })] })]);
      expect(find('Upscaler')).toBeUndefined();
    });
    it('Canvas line omitted when colorSpace empty', () => {
      show([frame({ overlays: [overlay({ colorSpace: '' })] })]);
      expect(find('Canvas')).toBeUndefined();
    });
    it('native HDR source line (class ok), transfer uppercased', () => {
      show([frame({ overlays: [overlay({ sourceHdr: true, sourceTransfer: 'pq' })] })]);
      expect(find('Source')).toEqual({
        key: 'Source',
        value: 'native HDR (PQ) - overlay bypassed, played natively',
        cls: 'ok',
      });
    });
    it('native HDR with HLG and with missing transfer', () => {
      show([frame({ overlays: [overlay({ sourceHdr: true, sourceTransfer: 'hlg' })] })]);
      expect(find('Source')?.value).toBe('native HDR (HLG) - overlay bypassed, played natively');
      show([frame({ overlays: [overlay({ sourceHdr: true, sourceTransfer: null })] })]);
      expect(find('Source')?.value).toBe('native HDR (HDR) - overlay bypassed, played natively');
    });
    it('no Source line for SDR sources', () => {
      show([frame()]);
      expect(find('Source')).toBeUndefined();
    });
    it('numbers videos across frames', () => {
      show([
        frame({ overlays: [overlay(), overlay()] }),
        frame({ overlays: [overlay({ srcW: 640, srcH: 360, w: 800, h: 450 })] }),
      ]);
      expect(items()).toHaveLength(3);
      expect(rows(items()[2])[0]).toEqual({ key: 'Video 3', value: '640x360 → 800x450', cls: '' });
    });
    it('paused fps 0 renders as "0"', () => {
      show([frame({ overlays: [overlay({ fps: 0, state: 'paused' })] })]);
      expect(find('FPS')?.value).toBe('0');
      expect(find('State', items()[0])?.value).toBe('paused');
    });
    it('Videos: none processed when enabled, allowed and zero overlays', () => {
      show([frame({ overlays: [] })]);
      expect(topRows().find((r) => r.key === 'Videos')).toEqual({
        key: 'Videos',
        value: 'none processed',
        cls: 'warn',
      });
    });
    it('no "none processed" when disabled or site-disabled', () => {
      show([frame({ overlays: [], enabled: false })]);
      expect(find('Videos')).toBeUndefined();
      show([frame({ overlays: [], siteDisabled: true })]);
      expect(find('Videos')).toBeUndefined();
    });
  });

  describe('fallback failures', () => {
    it('renders Fallback (bad) and Source per failure', () => {
      show([frame({ overlays: [], failures: [{ src: 'https://v/1.mp4', reason: 'DRM-protected (EME)' }] })]);
      const fb = items().find((i) => find('Fallback', i));
      expect(fb).toBeDefined();
      expect(rows(fb)).toEqual([
        { key: 'Fallback', value: 'DRM-protected (EME)', cls: 'bad' },
        { key: 'Source', value: 'https://v/1.mp4', cls: '' },
      ]);
    });
    it('dedupes identical src|reason across frames', () => {
      const f = { src: 'a', reason: 'r' };
      show([frame({ overlays: [], failures: [f, f] }), frame({ overlays: [], failures: [{ ...f }] })]);
      expect(items()).toHaveLength(1);
    });
    it('keeps failures that differ in src or reason', () => {
      show([
        frame({
          overlays: [],
          failures: [
            { src: 'a', reason: 'r' },
            { src: 'a', reason: 's' },
            { src: 'b', reason: 'r' },
          ],
        }),
      ]);
      expect(items()).toHaveLength(3);
    });
    it('failures render after videos', () => {
      show([frame({ failures: [{ src: 'a', reason: 'r' }] })]);
      const kids = items();
      expect(find('Video 1', kids[0])).toBeDefined();
      expect(find('Fallback', kids[1])).toBeDefined();
    });
  });
});

describe('describePagePower', () => {
  it('names the state and which detector decided it', () => {
    expect(describePagePower({ state: 'plugged', source: 'app' })).toEqual({
      text: 'plugged in (companion app)',
      used: null,
    });
    expect(describePagePower({ state: 'battery', source: 'battery-api' })).toEqual({
      text: 'on battery (browser)',
      used: null,
    });
    expect(describePagePower({ state: 'battery', source: 'setting' })).toEqual({
      text: 'on battery (your setting)',
      used: null,
    });
  });
  it('says what happens when nothing detected the power state', () => {
    expect(describePagePower({ state: 'unknown', source: 'none' })).toEqual({
      text: 'not detected',
      used: 'treated as on battery (nothing detected)',
    });
  });
  it('powerLines adds the warning line only when nothing detected the state', () => {
    expect(powerLines({ state: 'plugged', source: 'app' }, DEFAULTS)).toEqual([
      { key: 'Power', value: 'plugged in (companion app)' },
    ]);
    expect(powerLines({ state: 'unknown', source: 'none' }, DEFAULTS)).toEqual([
      { key: 'Power', value: 'not detected' },
      { key: 'Power used', value: 'treated as on battery (nothing detected)', cls: 'warn' },
      { key: 'On battery', value: 'upscaling off' },
    ]);
  });
  it('powerLines says what the battery settings change while on battery', () => {
    const on = (over: Partial<typeof DEFAULTS>) =>
      powerLines({ state: 'battery', source: 'setting' }, { ...DEFAULTS, ...over });
    expect(on({}).at(-1)).toEqual({ key: 'On battery', value: 'upscaling off' });
    expect(on({ batteryVsr: true, batteryHdr: false }).at(-1)).toEqual({
      key: 'On battery',
      value: 'upscaler Low (EASU), HDR off',
    });
    expect(on({ batteryHdr: false, batteryVsr: false }).at(-1)).toEqual({
      key: 'On battery',
      value: 'extension off',
      cls: 'warn',
    });
  });
});
