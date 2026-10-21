// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from 'vitest';
import { SLIDERS, describeDetectedPower, describePagePower, describeUsedPower, line, renderStatus } from '../src/popup/status';
import type { OverlayStatus, StatusFrame } from '../src/shared/types';

function overlay(over: Partial<OverlayStatus> = {}): OverlayStatus {
  return {
    w: 1920, h: 1080, srcW: 1280, srcH: 720, fps: 30, state: 'running',
    hdrAvailable: true, toneMapping: true, sourceHdr: false, sourceTransfer: null,
    colorSpace: 'srgb-linear', encoding: 'linear', upscaler: 'EASU', tier: 'low', hdrOn: true, vsrOn: true, upscalerNote: null, adaptive: 0.6, cleanup: 0.4,
    ...over,
  };
}

function frame(over: Partial<StatusFrame> = {}): StatusFrame {
  return {
    frame: 'https://example.com/', supported: true, secureContext: true, platform: 'Windows', enabled: true,
    display: null, profileActive: false, siteDisabled: false,
    gpu: { vendor: 'nvidia', architecture: 'ada', device: '', description: 'RTX' },
    gpuError: null, hdrAvailable: true, displayHdr: true, power: { state: 'plugged', source: 'browser' },
    overlays: [overlay()], failures: [],
    ...over,
  };
}

interface Row { key: string; value: string; cls: string }
let root: HTMLElement;

beforeEach(() => {
  document.body.innerHTML = '<div id="status"><div class="status-line">stale</div></div>';
  root = document.getElementById('status') as HTMLElement;
});

function rows(scope: ParentNode = root): Row[] {
  return Array.from(scope.querySelectorAll('.status-line')).map((d) => {
    const [k, v] = Array.from(d.children) as HTMLElement[];
    return { key: (k?.textContent ?? '').replace(/: $/, ''), value: v?.textContent ?? '', cls: v?.className ?? '' };
  });
}
const find = (key: string, scope: ParentNode = root): Row | undefined => rows(scope).find((r) => r.key === key);
const items = (): HTMLElement[] => Array.from(root.querySelectorAll<HTMLElement>('.overlay-item'));
/** Rows that are direct children of root (not inside an overlay-item). */
const topRows = (): Row[] => Array.from(root.children).filter((c) => c.classList.contains('status-line')).map((c) => {
  const [k, v] = Array.from(c.children) as HTMLElement[];
  return { key: (k?.textContent ?? '').replace(/: $/, ''), value: v?.textContent ?? '', cls: v?.className ?? '' };
});

describe('SLIDERS formatters', () => {
  it('has exactly the nine slider keys', () => {
    expect(Object.keys(SLIDERS)).toEqual([
      'paperWhite', 'peakNits', 'hdrStrength', 'saturation', 'blackFloor',
      'shadowGamma', 'sharpness', 'adaptive', 'cleanup',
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
    expect(SLIDERS.cleanup(0)).toBe('0%');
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

describe('line()', () => {
  it('builds .status-line > span.k + span with optional class and appends to parent', () => {
    const el = line(root, 'Key', 'Val', 'ok');
    expect(el.className).toBe('status-line');
    expect(el.parentElement).toBe(root);
    expect(el.children[0]?.className).toBe('k');
    expect(el.children[0]?.textContent).toBe('Key: ');
    expect(el.children[1]?.className).toBe('ok');
    expect(el.children[1]?.textContent).toBe('Val');
  });
  it('omits the class when none is given', () => {
    expect(line(root, 'a', 'b').children[1]?.hasAttribute('class')).toBe(false);
  });
  it('uses textContent (no HTML injection)', () => {
    line(root, 'x', '<img src=x onerror=1>');
    expect(root.querySelector('img')).toBeNull();
  });
});

describe('renderStatus', () => {
  it('replaces previous content', () => {
    renderStatus([frame()], root);
    expect(root.textContent).not.toContain('stale');
  });

  it('no frames', () => {
    renderStatus([], root);
    expect(rows()).toEqual([{ key: 'Page', value: 'extension not active on this page', cls: 'warn' }]);
  });

  describe('unsupported WebGPU', () => {
    it('shows the first frame gpuError and stops', () => {
      renderStatus([frame({ supported: false, gpuError: 'WebGPU requires a secure context (HTTPS)' }), frame({ supported: false, gpuError: 'other' })], root);
      expect(rows()).toEqual([{ key: 'WebGPU', value: 'WebGPU requires a secure context (HTTPS)', cls: 'bad' }]);
    });
    it("falls back to 'not available'", () => {
      renderStatus([frame({ supported: false, gpuError: null })], root);
      expect(rows()).toEqual([{ key: 'WebGPU', value: 'not available', cls: 'bad' }]);
    });
    it('is not triggered when any frame is supported', () => {
      renderStatus([frame({ supported: false }), frame()], root);
      expect(find('WebGPU')).toBeUndefined();
      expect(find('GPU')).toBeDefined();
    });
  });

  describe('GPU line', () => {
    it('joins vendor / architecture / description', () => {
      renderStatus([frame()], root);
      expect(find('GPU')).toEqual({ key: 'GPU', value: 'nvidia / ada / RTX', cls: '' });
    });
    it('uses device when architecture is empty', () => {
      renderStatus([frame({ gpu: { vendor: 'amd', architecture: '', device: 'navi', description: '' } })], root);
      expect(find('GPU')?.value).toBe('amd / navi');
    });
    it("hidden-adapter message when all fields are empty", () => {
      renderStatus([frame({ gpu: { vendor: '', architecture: '', device: '', description: '' } })], root);
      expect(find('GPU')?.value).toBe('WebGPU active (adapter details hidden by the browser)');
    });
    it('not initialised when no frame has a gpu', () => {
      renderStatus([frame({ gpu: null, overlays: [] })], root);
      expect(find('GPU')).toEqual({ key: 'GPU', value: 'not initialised yet (no video eligible)', cls: 'warn' });
    });
    it('prefers the first frame that has a gpu', () => {
      renderStatus([frame({ gpu: null, overlays: [] }), frame({ gpu: { vendor: 'intel', architecture: '', device: '', description: '' } })], root);
      expect(find('GPU')?.value).toBe('intel');
    });
  });

  describe('display HDR / tone mapping / output', () => {
    it('display HDR on', () => {
      renderStatus([frame()], root);
      expect(find('Display HDR')).toEqual({ key: 'Display HDR', value: 'on', cls: 'ok' });
    });
    it('display HDR off', () => {
      renderStatus([frame({ displayHdr: false })], root);
      expect(find('Display HDR')).toEqual({ key: 'Display HDR', value: 'off - HDR is disabled for this display in the OS, SDR output only', cls: 'warn' });
    });
    it('display HDR is on if any frame reports it', () => {
      renderStatus([frame({ displayHdr: false }), frame({ displayHdr: true })], root);
      expect(find('Display HDR')?.value).toBe('on');
    });
    it('tone mapping + HDR output lines when overlays exist', () => {
      renderStatus([frame()], root);
      expect(find('Extended tone mapping')).toEqual({ key: 'Extended tone mapping', value: 'available', cls: 'ok' });
      expect(find('HDR output')).toEqual({ key: 'HDR output', value: 'active', cls: 'ok' });
    });
    it('tone mapping unavailable / HDR output inactive', () => {
      renderStatus([frame({ hdrAvailable: false, overlays: [overlay({ toneMapping: false })] })], root);
      expect(find('Extended tone mapping')).toEqual({ key: 'Extended tone mapping', value: 'unavailable', cls: 'warn' });
      expect(find('HDR output')).toEqual({ key: 'HDR output', value: 'inactive (SDR clamp)', cls: 'warn' });
    });
    it('no tone/HDR-output lines without overlays', () => {
      renderStatus([frame({ overlays: [] })], root);
      expect(find('Extended tone mapping')).toBeUndefined();
      expect(find('HDR output')).toBeUndefined();
    });
    it('HDR output needs hdrAvailable AND overlays on the same frame', () => {
      renderStatus([frame({ hdrAvailable: true, overlays: [] }), frame({ hdrAvailable: false })], root);
      expect(find('HDR output')?.value).toBe('inactive (SDR clamp)');
    });
  });

  describe('State line', () => {
    it('absent when enabled and site allowed', () => {
      renderStatus([frame()], root);
      expect(topRows().find((r) => r.key === 'State')).toBeUndefined();
    });
    it('disabled', () => {
      renderStatus([frame({ enabled: false, overlays: [] })], root);
      expect(topRows().find((r) => r.key === 'State')).toEqual({ key: 'State', value: 'disabled', cls: 'warn' });
    });
    it('disabled on this site', () => {
      renderStatus([frame({ siteDisabled: true, overlays: [] })], root);
      expect(topRows().find((r) => r.key === 'State')).toEqual({ key: 'State', value: 'disabled on this site', cls: 'warn' });
    });
    it('"disabled" wins over site-disabled; any non-enabled frame counts', () => {
      renderStatus([frame(), frame({ enabled: false, siteDisabled: true })], root);
      expect(topRows().find((r) => r.key === 'State')?.value).toBe('disabled');
    });
    it('site-disabled if any frame is', () => {
      renderStatus([frame(), frame({ siteDisabled: true })], root);
      expect(topRows().find((r) => r.key === 'State')?.value).toBe('disabled on this site');
    });
  });

  describe('per-video items', () => {
    it('Video / FPS / State / Upscaler / Canvas lines', () => {
      renderStatus([frame()], root);
      const [it0] = items();
      expect(it0).toBeDefined();
      expect(rows(it0 as HTMLElement)).toEqual([
        { key: 'Video 1', value: '1280x720 → 1920x1080', cls: '' },
        { key: 'FPS', value: '30', cls: '' },
        { key: 'State', value: 'running', cls: '' },
        { key: 'Upscaler', value: 'EASU', cls: '' },
        { key: 'Canvas', value: 'srgb-linear, linear output', cls: '' },
      ]);
    });
    it('Upscaler line shows Lanczos3', () => {
      renderStatus([frame({ overlays: [overlay({ upscaler: 'Lanczos3' })] })], root);
      expect(find('Upscaler')?.value).toBe('Lanczos3');
    });
    it('Upscaler note shows why AI is not running', () => {
      renderStatus([frame({ overlays: [overlay({ upscalerNote: 'AI unavailable, using EASU: boom' })] })], root);
      expect(find('Upscaler note')).toMatchObject({ value: 'AI unavailable, using EASU: boom', cls: 'bad' });
      renderStatus([frame({ overlays: [overlay({ upscalerNote: 'AI only runs when upscaled' })] })], root);
      expect(find('Upscaler note')?.cls).toBe('warn');
    });
    it('Upscaler line omitted when empty', () => {
      renderStatus([frame({ overlays: [overlay({ upscaler: '' })] })], root);
      expect(find('Upscaler')).toBeUndefined();
    });
    it('Canvas line omitted when colorSpace empty', () => {
      renderStatus([frame({ overlays: [overlay({ colorSpace: '' })] })], root);
      expect(find('Canvas')).toBeUndefined();
    });
    it('native HDR source line (class ok), transfer uppercased', () => {
      renderStatus([frame({ overlays: [overlay({ sourceHdr: true, sourceTransfer: 'pq' })] })], root);
      expect(find('Source')).toEqual({ key: 'Source', value: 'native HDR (PQ) - overlay bypassed, played natively', cls: 'ok' });
    });
    it('native HDR with HLG and with missing transfer', () => {
      renderStatus([frame({ overlays: [overlay({ sourceHdr: true, sourceTransfer: 'hlg' })] })], root);
      expect(find('Source')?.value).toBe('native HDR (HLG) - overlay bypassed, played natively');
      renderStatus([frame({ overlays: [overlay({ sourceHdr: true, sourceTransfer: null })] })], root);
      expect(find('Source')?.value).toBe('native HDR (HDR) - overlay bypassed, played natively');
    });
    it('no Source line for SDR sources', () => {
      renderStatus([frame()], root);
      expect(find('Source')).toBeUndefined();
    });
    it('numbers videos across frames', () => {
      renderStatus([frame({ overlays: [overlay(), overlay()] }), frame({ overlays: [overlay({ srcW: 640, srcH: 360, w: 800, h: 450 })] })], root);
      expect(items()).toHaveLength(3);
      expect(rows(items()[2] as HTMLElement)[0]).toEqual({ key: 'Video 3', value: '640x360 → 800x450', cls: '' });
    });
    it('paused fps 0 renders as "0"', () => {
      renderStatus([frame({ overlays: [overlay({ fps: 0, state: 'paused' })] })], root);
      expect(find('FPS')?.value).toBe('0');
      expect(find('State', items()[0] as HTMLElement)?.value).toBe('paused');
    });
    it('Videos: none processed when enabled, allowed and zero overlays', () => {
      renderStatus([frame({ overlays: [] })], root);
      expect(topRows().find((r) => r.key === 'Videos')).toEqual({ key: 'Videos', value: 'none processed', cls: 'warn' });
    });
    it('no "none processed" when disabled or site-disabled', () => {
      renderStatus([frame({ overlays: [], enabled: false })], root);
      expect(find('Videos')).toBeUndefined();
      renderStatus([frame({ overlays: [], siteDisabled: true })], root);
      expect(find('Videos')).toBeUndefined();
    });
  });

  describe('fallback failures', () => {
    it('renders Fallback (bad) and Source per failure', () => {
      renderStatus([frame({ overlays: [], failures: [{ src: 'https://v/1.mp4', reason: 'DRM-protected (EME)' }] })], root);
      const fb = items().find((i) => find('Fallback', i));
      expect(fb).toBeDefined();
      expect(rows(fb as HTMLElement)).toEqual([
        { key: 'Fallback', value: 'DRM-protected (EME)', cls: 'bad' },
        { key: 'Source', value: 'https://v/1.mp4', cls: '' },
      ]);
    });
    it('dedupes identical src|reason across frames', () => {
      const f = { src: 'a', reason: 'r' };
      renderStatus([frame({ overlays: [], failures: [f, f] }), frame({ overlays: [], failures: [{ ...f }] })], root);
      expect(root.querySelectorAll('.overlay-item')).toHaveLength(1);
    });
    it('keeps failures that differ in src or reason', () => {
      renderStatus([frame({ overlays: [], failures: [{ src: 'a', reason: 'r' }, { src: 'a', reason: 's' }, { src: 'b', reason: 'r' }] })], root);
      expect(root.querySelectorAll('.overlay-item')).toHaveLength(3);
    });
    it('failures render after videos', () => {
      renderStatus([frame({ failures: [{ src: 'a', reason: 'r' }] })], root);
      const kids = Array.from(root.querySelectorAll('.overlay-item'));
      expect(find('Video 1', kids[0] as HTMLElement)).toBeDefined();
      expect(find('Fallback', kids[1] as HTMLElement)).toBeDefined();
    });
  });
});

describe('describeDetectedPower', () => {
  it('names the source, preferring the companion app', () => {
    expect(describeDetectedPower(true, false)).toBe('plugged in (companion app)');
    expect(describeDetectedPower(false, true)).toBe('on battery (companion app)');
    expect(describeDetectedPower(null, true)).toBe('plugged in (browser)');
    expect(describeDetectedPower(null, false)).toBe('on battery (browser)');
  });
  it('says so when nothing answers', () => {
    expect(describeDetectedPower(null, null)).toBe('not detected');
  });
});

describe('describeUsedPower', () => {
  it('says nothing when your choice or Auto agrees with what was detected', () => {
    expect(describeUsedPower('auto', true, null)).toBeNull();
    expect(describeUsedPower('plugged', true, null)).toBeNull();
    expect(describeUsedPower('battery', null, false)).toBeNull();
  });
  it('says what is used when it differs from the detection', () => {
    expect(describeUsedPower('battery', true, null)).toBe('on battery (your setting)');
    expect(describeUsedPower('plugged', null, null)).toBe('plugged in (your setting)');
  });
  it('treats nothing detected as battery under Auto', () => {
    expect(describeUsedPower('auto', null, null)).toBe('treated as on battery (nothing detected)');
  });
});

describe('describePagePower', () => {
  it('names the state and where the page got it', () => {
    expect(describePagePower({ state: 'plugged', source: 'companion app' })).toEqual({ text: 'plugged in (companion app)', used: null });
    expect(describePagePower({ state: 'battery', source: 'your setting' })).toEqual({ text: 'on battery (your setting)', used: null });
  });
  it('says what happens when the page has nothing', () => {
    expect(describePagePower({ state: 'unknown', source: 'none' })).toEqual({ text: 'not detected', used: 'treated as on battery (nothing detected)' });
  });
});
