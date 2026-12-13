// @vitest-environment happy-dom
// The popup's container against a fake `chrome`: it loads the stored settings, saves what the user changes, and shows the page status.
import { h, render } from 'preact';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App, unlessSame } from '../src/popup/app';
import { SETTINGS_KEY } from '../src/shared/settings';

let stored: Record<string, unknown>;
let saved: Record<string, unknown>[];
let executeScript: ReturnType<typeof vi.fn>;
let permissions: Set<string>;
let listeners: ((msg: unknown) => void)[];
/** What the background answers for the popup window's monitor (only with the system.display permission, like the real one). */
let displayRes: { id: number; name: string; isPrimary?: boolean } | null;
/** What the background answers about the companion app. */
let companionRes: Record<string, unknown>;
/** Set to make the next storage write fail. */
let saveError: string | undefined;
/** Whether chrome.permissions.request grants what it is asked for. */
let grantRequests: boolean;
/** The sideload build: the only one whose manifest declares nativeMessaging, so the popup offers the companion app. */
let sideload: boolean;
type StorageListener = (changes: Record<string, { newValue?: unknown }>, area: string) => void;
let storageListeners: StorageListener[];
/** A change to local storage, as chrome.storage.onChanged reports it (to every listener, for our own writes too). */
const storageChange = (key: string, newValue: unknown): void =>
  storageListeners.forEach((l) => l({ [key]: { newValue } }, 'local'));

beforeEach(() => {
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
  // Unmount first: a mounted popup keeps polling, and would reach for `chrome` after it is gone.
  for (const root of mounted) render(null, root);
  mounted = [];
  // `chrome` stays stubbed (the next test stubs it afresh): Preact may still run an unmounted popup's effect clean-up on a timer.
  document.body.innerHTML = '';
});

async function mount(): Promise<HTMLElement> {
  const root = document.createElement('div');
  document.body.append(root);
  mounted.push(root);
  render(h(App, {}), root);
  await vi.waitFor(() => expect(root.querySelector('#hdr')).not.toBeNull());
  return root;
}

/** Elements only the tests look for carry a `data-testid`; the others are controls, addressed by their id. */
const TEST_ONLY = new Set(['hdrSection', 'powerStatus', 'aboutVersion']);
const $ = <T extends HTMLElement>(root: HTMLElement, id: string): T =>
  root.querySelector(TEST_ONLY.has(id) ? `[data-testid="${id}"]` : `#${id}`) as T;

/** Sets a form control the way the user would and fires its change event. */
function choose(root: HTMLElement, id: string, value: string | boolean): void {
  const el = $<HTMLInputElement>(root, id);
  if (typeof value === 'boolean') el.checked = value;
  else el.value = value;
  el.dispatchEvent(new Event('change', { bubbles: true }));
}

const lastSaved = () => saved.at(-1)?.[SETTINGS_KEY] as Record<string, unknown> | undefined;

describe('popup app', () => {
  it('draws the stored settings, the site and the version', async () => {
    const root = await mount();
    expect($<HTMLInputElement>(root, 'hdr').checked).toBe(false);
    expect($<HTMLInputElement>(root, 'vsr').checked).toBe(true);
    expect($(root, 'siteLabel').textContent).toBe('Disable on example.com');
    expect($(root, 'aboutVersion').textContent).toBe('v1.2.3');
  });

  it('takes over settings changed elsewhere (another popup), and stops listening once closed', async () => {
    const root = await mount();
    expect($<HTMLInputElement>(root, 'hdr').checked).toBe(false);
    storageChange(SETTINGS_KEY, { hdr: true, saturation: 1.2 });
    await vi.waitFor(() => expect($<HTMLInputElement>(root, 'hdr').checked).toBe(true));
    choose(root, 'vsr', false); // our next save carries the other popup's change
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ hdr: true, saturation: 1.2, vsr: false }));
    render(null, root);
    await vi.waitFor(() => expect(storageListeners).toEqual([]));
  });

  it('saves a change at once and draws it', async () => {
    const root = await mount();
    const hdr = $<HTMLInputElement>(root, 'hdr');
    hdr.checked = true;
    hdr.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(saved.at(-1)?.[SETTINGS_KEY]).toMatchObject({ hdr: true }));
    await vi.waitFor(() => expect($(root, 'hdrSection').classList.contains('off')).toBe(false));
  });

  it('saves the battery settings and says what they change in the Status panel', async () => {
    const root = await mount();
    const vsr = $<HTMLInputElement>(root, 'batteryVsr');
    expect(vsr.checked).toBe(false);
    expect(root.querySelector('#batteryPreset')).toBeNull();
    vsr.checked = true;
    vsr.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(saved.at(-1)?.[SETTINGS_KEY]).toMatchObject({ batteryVsr: true }));
    vsr.checked = false;
    vsr.dispatchEvent(new Event('change', { bubbles: true }));
    const hdr = $<HTMLInputElement>(root, 'batteryHdr');
    hdr.checked = false;
    hdr.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() =>
      expect(saved.at(-1)?.[SETTINGS_KEY]).toMatchObject({ batteryVsr: false, batteryHdr: false, enabled: true }),
    );
    expect($(root, 'powerStatus').textContent).toContain('On battery: extension off');
  });

  it('saves the last value of a slider drag', async () => {
    const root = await mount();
    const slider = $<HTMLInputElement>(root, 'sharpness');
    for (const v of ['0.1', '0.2', '0.3']) {
      slider.value = v;
      slider.dispatchEvent(new Event('input', { bubbles: true }));
    }
    slider.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(saved.at(-1)?.[SETTINGS_KEY]).toMatchObject({ sharpness: 0.3 }));
    expect($(root, 'sharpnessVal').textContent).toBe('30%');
  });

  it('a change from elsewhere during a drag is kept: the pending write saves both', async () => {
    const root = await mount();
    const slider = $<HTMLInputElement>(root, 'sharpness');
    slider.value = '0.1';
    slider.dispatchEvent(new Event('input', { bubbles: true })); // written at once
    slider.value = '0.4';
    slider.dispatchEvent(new Event('input', { bubbles: true })); // throttled: waits
    const writes = saved.length;
    storageChange(SETTINGS_KEY, { ...lastSaved(), saturation: 1.3 }); // another window
    await vi.waitFor(() => expect(saved.length).toBe(writes + 1));
    expect(lastSaved()).toMatchObject({ sharpness: 0.4, saturation: 1.3 });
  });

  it('shows why the page cannot be inspected', async () => {
    executeScript.mockRejectedValue(new Error('restricted'));
    const root = await mount();
    await vi.waitFor(() => expect($(root, 'status').textContent).toBe('Page: cannot be inspected (restricted page)'));
  });

  it('says how to allow this extension when the companion app refuses it, and Disconnect forgets the link', async () => {
    const root = await mount();
    await vi.waitFor(() => expect($(root, 'companionStatus').textContent).toBe('not installed'));
    expect($(root, 'companionDetail').textContent).toContain('uhdr-native --register abcdefghijklmnopabcdefghijklmnop');
    $<HTMLButtonElement>(root, 'companionBtn').click();
    await vi.waitFor(() => expect($(root, 'companionBtn').textContent).toBe('Connect'));
    expect($(root, 'companionStatus').textContent).toBe('off');
    expect($(root, 'companionDetail').textContent).toBe('');
  });

  it('a build without nativeMessaging (store, Firefox) shows no companion app', async () => {
    sideload = false;
    permissions = new Set();
    companionRes = { type: 'uhdr-companion', status: 'off', state: null, detail: '' };
    const root = await mount();
    // happy-dom has no Battery API: the note says so without pointing at the app
    await vi.waitFor(() => expect($(root, 'powerNote').textContent).toContain('Pick Plugged in if this computer'));
    expect(root.querySelector('#companionBtn')).toBeNull();
    expect(root.querySelector<HTMLOptionElement>('#peakPreset option[value="auto"]')!.hidden).toBe(true);
  });

  it('keeps a chosen Auto peak in the dropdown while the companion app is hidden', async () => {
    sideload = false;
    stored = { [SETTINGS_KEY]: { peakAuto: true } };
    const root = await mount();
    await vi.waitFor(() => expect($(root, 'peakNote').textContent).toContain('no data from the companion app'));
    expect(root.querySelector<HTMLOptionElement>('#peakPreset option[value="auto"]')!.hidden).toBe(false);
  });

  it('opens in Firefox, which throws on a permission name it does not know', async () => {
    sideload = false;
    // Firefox checks the arguments before the call: an unknown name is a synchronous throw, not a rejected promise
    vi.mocked(chrome.permissions.contains).mockImplementation(((p: { permissions: string[] }) => {
      if (p.permissions.includes('system.display')) throw new Error('Type error for parameter permissions');
      return Promise.resolve(false);
    }) as never);
    const root = await mount();
    expect($(root, 'aboutVersion').textContent).toBe('v1.2.3');
  });

  it('a Disconnect the browser refuses keeps the link', async () => {
    const root = await mount();
    await vi.waitFor(() => expect($(root, 'companionStatus').textContent).toBe('not installed'));
    vi.mocked(chrome.permissions.remove).mockResolvedValueOnce(false as never);
    $<HTMLButtonElement>(root, 'companionBtn').click();
    await new Promise((r) => setTimeout(r, 0));
    expect($(root, 'companionBtn').textContent).not.toBe('Connect');
    expect($(root, 'companionStatus').textContent).toBe('not installed');
  });

  it("takes the companion app's state from the background's messages and asks for it only once", async () => {
    const root = await mount();
    await vi.waitFor(() => expect($(root, 'companionStatus').textContent).toBe('not installed'));
    for (const l of listeners)
      l({ type: 'uhdr-companion', status: 'connected', state: { ac: true, displays: [] }, detail: '' });
    await vi.waitFor(() => expect($(root, 'companionStatus').textContent).toBe('connected'));
    await new Promise((r) => setTimeout(r, 1200)); // past one poll of the page status
    const asked = chrome.runtime.sendMessage as unknown as ReturnType<typeof vi.fn>;
    expect(asked.mock.calls.filter(([m]) => (m as { type: string }).type === 'uhdr-get-companion')).toHaveLength(1);
    expect(executeScript.mock.calls.length).toBeGreaterThanOrEqual(2);
  });

  it('stops listening when the popup goes away', async () => {
    const root = await mount();
    expect(listeners).toHaveLength(1);
    render(null, root);
    await vi.waitFor(() => expect(listeners).toHaveLength(0));
  });
});

describe('popup settings', () => {
  it('saves the peak preset, the upscaling preset and the power source', async () => {
    const root = await mount();
    choose(root, 'peakPreset', '600');
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ peakNits: 600, paperWhite: 138, peakAuto: false }));
    expect($<HTMLSelectElement>(root, 'peakPreset').value).toBe('600');
    choose(root, 'preset', 'high');
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ preset: 'high' }));
    expect($(root, 'presetNote').textContent).toContain('three times the work of Medium');
    choose(root, 'powerSource', 'battery');
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ powerSource: 'battery' }));
    expect($(root, 'powerNote').textContent).toBe('Always treated as on battery: the battery options apply.');
  });

  it('a peak and white pair that matches no preset shows Custom', async () => {
    stored = { [SETTINGS_KEY]: { peakNits: 1234, paperWhite: 210 } };
    const root = await mount();
    expect($<HTMLSelectElement>(root, 'peakPreset').value).toBe('custom');
  });

  it("Auto peak takes the companion app's numbers for this monitor and locks the sliders", async () => {
    stored = { [SETTINGS_KEY]: { peakAuto: true } };
    const root = await mount();
    expect($(root, 'peakNote').textContent).toContain('no data from the companion app');
    for (const l of listeners)
      l({
        type: 'uhdr-companion',
        status: 'connected',
        detail: '',
        state: {
          ac: true,
          displays: [{ id: '1', name: 'Dell', primary: true, hdr: true, peakNits: 600, sdrWhiteNits: 240 }],
        },
      });
    await vi.waitFor(() => expect($(root, 'peakNote').textContent).toContain('come from the companion app'));
    expect($<HTMLInputElement>(root, 'peakNits').value).toBe('600');
    expect($<HTMLInputElement>(root, 'paperWhite').value).toBe('240');
    expect($<HTMLInputElement>(root, 'peakNits').disabled).toBe(true);
  });

  it('turns the site off and on', async () => {
    const root = await mount();
    choose(root, 'siteOff', true);
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ disabledSites: ['example.com'] }));
    choose(root, 'siteOff', false);
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ disabledSites: [] }));
  });

  it('reset puts the defaults back but keeps the disabled sites', async () => {
    stored = { [SETTINGS_KEY]: { sharpness: 0.1, disabledSites: ['a.com'] } };
    const root = await mount();
    $<HTMLButtonElement>(root, 'reset').click();
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ sharpness: 0.6, disabledSites: ['a.com'] }));
  });

  it('says when a save failed', async () => {
    const root = await mount();
    saveError = 'QUOTA_BYTES quota exceeded';
    choose(root, 'vsr', false);
    await vi.waitFor(() => expect($(root, 'saveMsg').textContent).toBe('Could not save: QUOTA_BYTES quota exceeded'));
  });

  it('shows the status of the frames in the page', async () => {
    executeScript.mockResolvedValue([
      {
        result: {
          frame: 'https://example.com/watch',
          supported: true,
          gpu: { vendor: 'acme', architecture: 'rdna', device: '', description: '' },
          overlays: [],
          failures: [],
          power: { state: 'plugged', source: 'battery-api' },
        },
      },
    ]);
    const root = await mount();
    await vi.waitFor(() => expect($(root, 'status').textContent).toContain('GPU: acme / rdna'));
  });
});

it('takes the power state from the top frame, wherever it is listed', async () => {
  const frame = (state: string) => ({
    frame: 'https://example.com/',
    supported: true,
    gpu: null,
    overlays: [],
    failures: [],
    power: { state, source: 'battery-api' },
  });
  executeScript.mockResolvedValue([
    { frameId: 4, result: frame('plugged') },
    { frameId: 0, result: frame('battery') },
  ]);
  const root = await mount();
  await vi.waitFor(() => expect($(root, 'powerStatus').textContent).toContain('On battery'));
});

describe('per-monitor profiles', () => {
  it('asks for display access from the checkbox, then makes a profile for this monitor', async () => {
    displayRes = { id: 7, name: 'Dell', isPrimary: true };
    grantRequests = true;
    const root = await mount();
    expect($(root, 'monitorName').textContent).toBe('needs display access');
    choose(root, 'profileOn', true);
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ profiles: { '7': { name: 'Dell', enabled: true } } }));
    expect($(root, 'monitorName').textContent).toBe('Dell (primary)');
    expect($<HTMLInputElement>(root, 'profileOn').checked).toBe(true);
  });

  it('a refused request leaves the box unticked', async () => {
    const root = await mount();
    choose(root, 'profileOn', true);
    await vi.waitFor(() => expect(chrome.permissions.request).toHaveBeenCalled());
    await vi.waitFor(() => expect($<HTMLInputElement>(root, 'profileOn').checked).toBe(false));
    expect(saved).toEqual([]);
  });

  it("edits go to this monitor's profile while it is on, and a profile can be deleted", async () => {
    permissions.add('system.display');
    displayRes = { id: 7, name: 'Dell' };
    stored = {
      [SETTINGS_KEY]: {
        sharpness: 0.6,
        profiles: {
          '7': { name: 'Dell', enabled: true, values: { sharpness: 0.2 } },
          '9': { name: 'LG', enabled: false, values: {} },
        },
      },
    };
    const root = await mount();
    await vi.waitFor(() => expect($(root, 'monitorName').textContent).toBe('Dell'));
    expect($<HTMLInputElement>(root, 'sharpness').value).toBe('0.2');
    expect($(root, 'profileList').textContent).toContain('Dell [7] (this monitor)');
    expect($(root, 'profileList').textContent).toContain('LG [9] - off');
    choose(root, 'vsr', false);
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ profiles: { '7': { values: { vsr: false } } } }));
    expect(lastSaved()).toMatchObject({ vsr: true }); // the global setting is untouched
    root.querySelectorAll<HTMLButtonElement>('#profileList button')[1]!.click();
    await vi.waitFor(() => expect(Object.keys((lastSaved() as { profiles: object }).profiles)).toEqual(['7']));
    choose(root, 'profileOn', false);
    await vi.waitFor(() => expect(lastSaved()).toMatchObject({ profiles: { '7': { enabled: false } } }));
    expect($<HTMLInputElement>(root, 'sharpness').value).toBe('0.6');
  });
});

describe('unlessSame', () => {
  it('keeps the old value when the new one holds the same data, so the popup does not draw again', () => {
    const prev = [{ key: 'GPU', value: 'x' }];
    expect(unlessSame([{ key: 'GPU', value: 'x' }])(prev)).toBe(prev);
    const next = [{ key: 'GPU', value: 'y' }];
    expect(unlessSame(next)(prev)).toBe(next);
    expect(unlessSame(null)(null)).toBe(null);
  });
});
