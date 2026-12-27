// @vitest-environment happy-dom
// Popup container + markup invariants against a fake `chrome` with fake timers.
import { h, render } from 'preact';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App, unlessSame } from '../src/popup/app';
import { PAPER_WHITE_RANGE, PEAK_RANGE } from '../src/shared/presets';
import { SETTINGS_KEY } from '../src/shared/settings';

/** What the GPU probe answers (happy-dom has no WebGPU); null: the real probe. */
const probe = vi.hoisted(() => ({ answer: null as { hdr: string | null; vsr: string | null } | null }));
vi.mock('../src/popup/support', async (original) => {
  const real = await original<typeof import('../src/popup/support')>();
  return { ...real, probeSupport: () => (probe.answer ? Promise.resolve(probe.answer) : real.probeSupport()) };
});

let stored: Record<string, unknown>;
let saved: Record<string, unknown>[];
let executeScript: ReturnType<typeof vi.fn>;
let permissions: Set<string>;
let listeners: ((msg: unknown) => void)[];
let displayRes: { id: number; name: string; isPrimary?: boolean } | null;
let companionRes: Record<string, unknown>;
let saveError: string | undefined;
let grantRequests: boolean;
let sideload: boolean;
type StorageListener = (changes: Record<string, { newValue?: unknown }>, area: string) => void;
let storageListeners: StorageListener[];
const storageChange = (key: string, newValue: unknown): void =>
  storageListeners.forEach((l) => l({ [key]: { newValue } }, 'local'));

const flush = async (ms = 20) => {
  await vi.advanceTimersByTimeAsync(ms);
  await Promise.resolve();
};

beforeEach(() => {
  vi.useFakeTimers();
  probe.answer = null;
  stored = { [SETTINGS_KEY]: { hdr: false } };
  saved = [];
  displayRes = null;
  companionRes = { type: 'uhdr-companion', status: 'missing', state: null, detail: 'host not found' };
  saveError = undefined;
  grantRequests = false;
  sideload = true;
  permissions = new Set(['nativeMessaging']);
  executeScript = vi.fn(async () => [{ result: null }]);
  listeners = [];
  storageListeners = [];
  const runtime = {
    onMessage: {
      addListener: (cb: (msg: unknown) => void) => listeners.push(cb),
      removeListener: (cb: (msg: unknown) => void) => listeners.splice(listeners.indexOf(cb), 1),
    },
    id: 'abcdefghijklmnopabcdefghijklmnop',
    lastError: undefined,
    getManifest: () => ({
      version: '1.2.3',
      optional_permissions: ['system.display', ...(sideload ? ['nativeMessaging'] : [])],
    }),
    sendMessage: vi.fn((msg: { type: string }, cb?: (res: unknown) => void) => {
      const res =
        msg.type === 'uhdr-get-companion'
          ? companionRes
          : { display: permissions.has('system.display') ? displayRes : null };
      if (cb) cb(res);
      return Promise.resolve(res);
    }),
  };
  vi.stubGlobal('chrome', {
    runtime,
    storage: {
      local: {
        get: vi.fn(async () => stored),
        set: vi.fn((v: Record<string, unknown>, cb?: () => void) => {
          if (saveError) runtime.lastError = { message: saveError } as never;
          else saved.push(structuredClone(v));
          cb?.();
          runtime.lastError = undefined;
          if (!saveError) for (const [key, value] of Object.entries(v)) storageChange(key, structuredClone(value));
        }),
      },
      onChanged: {
        addListener: (l: StorageListener) => storageListeners.push(l),
        removeListener: (l: StorageListener) => storageListeners.splice(storageListeners.indexOf(l), 1),
      },
    },
    tabs: { query: vi.fn(async () => [{ id: 5, url: 'https://example.com/watch' }]) },
    windows: { getCurrent: vi.fn(async () => ({ id: 1 })) },
    permissions: {
      contains: vi.fn(async (p: { permissions: string[] }) => p.permissions.every((x) => permissions.has(x))),
      request: vi.fn(async (p: { permissions: string[] }) => {
        if (grantRequests) p.permissions.forEach((x) => permissions.add(x));
        return grantRequests;
      }),
      remove: vi.fn(async (p: { permissions: string[] }) => {
        p.permissions.forEach((x) => permissions.delete(x));
        return true;
      }),
    },
    scripting: { executeScript },
  });
});

let mounted: HTMLElement[] = [];
afterEach(() => {
  for (const root of mounted) render(null, root);
  mounted = [];
  document.body.innerHTML = '';
  vi.useRealTimers();
});

async function mount(): Promise<HTMLElement> {
  const root = document.createElement('div');
  document.body.append(root);
  mounted.push(root);
  render(h(App, {}), root);
  await flush(50);
  return root;
}

const TEST_ONLY = new Set(['hdrSection', 'vsrSection', 'powerStatus', 'aboutVersion']);
const $ = <T extends HTMLElement>(root: HTMLElement, id: string): T =>
  root.querySelector(TEST_ONLY.has(id) ? `[data-testid="${id}"]` : `#${id}`) as T;
function choose(root: HTMLElement, id: string, value: string | boolean): void {
  const el = $<HTMLInputElement>(root, id);
  if (typeof value === 'boolean') el.checked = value;
  else el.value = value;
  el.dispatchEvent(new Event('change', { bubbles: true }));
}
const lastSaved = () => saved.at(-1)?.[SETTINGS_KEY] as Record<string, unknown> | undefined;

describe('popup app & markup contracts', () => {
  it('matches slider ranges to PEAK_RANGE/PAPER_WHITE_RANGE, keeps unique ids, and merges external changes across throttled drags', async () => {
    const root = await mount();
    expect(Number($(root, 'peakNits').getAttribute('min'))).toBe(PEAK_RANGE.min);
    expect(Number($(root, 'peakNits').getAttribute('max'))).toBe(PEAK_RANGE.max);
    expect(Number($(root, 'paperWhite').getAttribute('min'))).toBe(PAPER_WHITE_RANGE.min);
    expect(Number($(root, 'paperWhite').getAttribute('max'))).toBe(PAPER_WHITE_RANGE.max);
    const ids = Array.from(root.querySelectorAll('[id]')).map((e) => e.id);
    expect(new Set(ids).size).toBe(ids.length);

    const slider = $<HTMLInputElement>(root, 'sharpness');
    slider.value = '0.1';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    slider.value = '0.4';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    const writes = saved.length;
    storageChange(SETTINGS_KEY, { ...lastSaved(), saturation: 1.3 });
    await flush(150);
    expect(saved.length).toBe(writes + 1);
    expect(lastSaved()).toMatchObject({ sharpness: 0.4, saturation: 1.3 });

    render(null, root);
    await flush(50);
    expect(storageListeners).toEqual([]);
    expect(listeners).toEqual([]);
  });

  it('handles Firefox synchronous permissions.contains throw, refused disconnect, save errors, and single companion query', async () => {
    vi.mocked(chrome.permissions.contains).mockImplementationOnce(((p: { permissions: string[] }) => {
      if (p.permissions.includes('system.display')) throw new Error('Type error');
      return Promise.resolve(false);
    }) as never);
    const root = await mount();
    expect($(root, 'aboutVersion').textContent).toBe('v1.2.3');

    for (const l of listeners)
      l({ type: 'uhdr-companion', status: 'connected', state: { ac: true, displays: [] }, detail: '' });
    await flush(1200);
    const asked = chrome.runtime.sendMessage as unknown as ReturnType<typeof vi.fn>;
    expect(asked.mock.calls.filter(([m]) => (m as { type: string }).type === 'uhdr-get-companion')).toHaveLength(1);
    expect(executeScript.mock.calls.length).toBeGreaterThanOrEqual(2);

    vi.mocked(chrome.permissions.remove).mockResolvedValueOnce(false as never);
    $<HTMLButtonElement>(root, 'companionBtn').click();
    await flush(50);
    expect($(root, 'companionBtn').textContent).not.toBe('Connect');

    saveError = 'QUOTA_BYTES quota exceeded';
    choose(root, 'vsr', false);
    await flush(50);
    expect($(root, 'saveMsg').textContent).toBe('Could not save: QUOTA_BYTES quota exceeded');
  });

  it('takes power from top frame (frameId 0), handles profile permission grant/refuse, and preserves unlessSame identity', async () => {
    const f = (state: string) => ({
      frame: 'https://example.com/',
      supported: true,
      gpu: null,
      overlays: [],
      failures: [],
      power: { state, source: 'battery-api' },
    });
    executeScript.mockResolvedValue([
      { frameId: 4, result: f('plugged') },
      { frameId: 0, result: f('battery') },
    ]);
    displayRes = { id: 7, name: 'Dell', isPrimary: true };
    const root = await mount();
    expect($(root, 'powerStatus').textContent).toContain('On battery');

    choose(root, 'profileOn', true);
    await flush(1);
    expect($<HTMLInputElement>(root, 'profileOn').checked).toBe(false);
    expect(saved).toEqual([]);

    grantRequests = true;
    choose(root, 'profileOn', true);
    await flush(1);
    expect(lastSaved()).toMatchObject({ profiles: { '7': { name: 'Dell', enabled: true } } });

    choose(root, 'preset', 'high');
    await flush(50);
    expect(lastSaved()).toMatchObject({ profiles: { '7': { values: { preset: 'high' } } } });
    choose(root, 'siteOff', true);
    await flush(50);
    expect(lastSaved()).toMatchObject({ disabledSites: ['example.com'] });
    $<HTMLButtonElement>(root, 'reset').click();
    await flush(50);
    $<HTMLButtonElement>(root, 'resetConfirm').click();
    await flush(50);
    expect(lastSaved()).toMatchObject({
      disabledSites: ['example.com'],
      profiles: { '7': { values: { preset: 'auto' } } },
    });

    const prev = [{ key: 'GPU', value: 'x' }];
    expect(unlessSame([{ key: 'GPU', value: 'x' }])(prev)).toBe(prev);
    expect(unlessSame([{ key: 'GPU', value: 'y' }])(prev)).not.toBe(prev);
  });
});

const button = (root: ParentNode, text: string): HTMLButtonElement =>
  Array.from(root.querySelectorAll('button')).find(
    (b) => b.textContent === text || b.getAttribute('aria-label') === text,
  )!;
const click = async (el: HTMLElement) => {
  el.click();
  await flush(20);
};

describe('popup layout & interactions', () => {
  it('moves between the four tabs with the arrow, Home and End keys, keeping every panel mounted', async () => {
    const root = await mount();
    const tabs = () => Array.from(root.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
    const panels = () => Array.from(root.querySelectorAll<HTMLElement>('[role="tabpanel"]'));
    const shown = () =>
      panels()
        .filter((p) => !p.hidden)
        .map((p) => p.id);
    expect(tabs().map((t) => t.textContent)).toEqual(['HDR', 'VSR', 'Setup', 'Status']);
    expect(panels()).toHaveLength(4);
    expect(shown()).toEqual(['tabHDR']);
    const press = async (key: string) => {
      tabs()
        .find((t) => t.getAttribute('aria-selected') === 'true')!
        .dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
      await flush(20);
    };
    for (const [key, panel] of [
      ['ArrowRight', 'tabVSR'],
      ['End', 'tabStatus'],
      ['ArrowRight', 'tabHDR'],
      ['ArrowLeft', 'tabStatus'],
      ['Home', 'tabHDR'],
    ] as const) {
      await press(key);
      expect(shown()).toEqual([panel]);
      expect(document.activeElement?.id).toBe(`tabBtn${panel.slice(3)}`);
    }
  });

  it('resets only after a second, confirming click, without window.confirm', async () => {
    const root = await mount();
    await click($(root, 'reset'));
    expect(saved).toEqual([]);
    expect(root.textContent).toContain('Reset settings to defaults?');
    expect(document.activeElement?.textContent).toBe('Cancel');
    await click(button(root, 'Cancel'));
    expect(saved).toEqual([]);
    expect(document.activeElement?.id).toBe('reset');
    await click($(root, 'reset'));
    await click($(root, 'resetConfirm'));
    expect(lastSaved()).toMatchObject({ hdr: true });
    expect($(root, 'reset')).not.toBeNull();
  });

  it('deletes a saved profile only after confirming it inline', async () => {
    stored = { [SETTINGS_KEY]: { profiles: { '3': { name: 'Dell', enabled: true, values: {} } } } };
    const root = await mount();
    const list = () => $(root, 'profileList');
    const del = 'Delete profile Dell [3]';
    await click(button(list(), del));
    await click(button(list(), 'Cancel'));
    expect(saved).toEqual([]);
    await click(button(list(), del));
    await click(button(list(), 'Confirm'));
    expect(lastSaved()).toMatchObject({ profiles: {} });
    expect(Object.keys(lastSaved()!.profiles as object)).toEqual([]);
  });

  it('shows the state in the pill and leaves out blank hints', async () => {
    probe.answer = { hdr: null, vsr: null };
    stored = { [SETTINGS_KEY]: {} };
    companionRes = { type: 'uhdr-companion', status: 'connected', state: { ac: true, displays: [] }, detail: '' };
    const root = await mount();
    const pill = () => $(root, 'statePill').textContent;
    expect(root.querySelector('#companionDetail')).toBeNull();
    expect($(root, 'peakNote').childNodes).toHaveLength(0);
    expect(pill()).toBe('Active');
    for (const [id, value, text] of [
      ['vsr', false, 'HDR only'],
      ['hdr', false, 'Nothing on'],
      ['vsr', true, 'VSR only'],
      ['siteOff', true, 'Paused here'],
      ['enabled', false, 'Off'],
    ] as const) {
      choose(root, id, value);
      await flush(20);
      expect(pill()).toBe(text);
    }
    probe.answer = { hdr: 'no WebGPU', vsr: 'no WebGPU' };
    expect($(await mount(), 'statePill').textContent).toBe('Unsupported');
  });

  it('marks Android on the root element, for 44px targets whatever pointer it reports', async () => {
    for (const [agent, android] of [
      ['Mozilla/5.0 (X11; Linux x86_64) Gecko/141.0 Firefox/141.0', false],
      ['Mozilla/5.0 (Android 14; Mobile; rv:141.0) Gecko/141.0 Firefox/141.0', true],
    ] as const) {
      vi.spyOn(navigator, 'userAgent', 'get').mockReturnValue(agent);
      const app = document.createElement('div');
      app.id = 'app';
      document.body.append(app);
      mounted.push(app);
      vi.resetModules();
      await import('../src/entrypoints/popup/main');
      expect(document.documentElement.classList.contains('android')).toBe(android);
      render(null, app);
      app.remove();
    }
    document.documentElement.classList.remove('android');
    vi.restoreAllMocks();
  });
});
