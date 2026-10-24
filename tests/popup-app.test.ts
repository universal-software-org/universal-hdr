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

beforeEach(() => {
  stored = { [SETTINGS_KEY]: { hdr: false } };
  saved = [];
  permissions = new Set(['nativeMessaging']);
  executeScript = vi.fn(async () => [{ result: null }]);
  listeners = [];
  const runtime = {
    onMessage: {
      addListener: (cb: (msg: unknown) => void) => listeners.push(cb),
      removeListener: (cb: (msg: unknown) => void) => listeners.splice(listeners.indexOf(cb), 1),
    },
    id: 'abcdefghijklmnopabcdefghijklmnop',
    lastError: undefined,
    getManifest: () => ({ version: '1.2.3', optional_permissions: ['system.display', 'nativeMessaging'] }),
    sendMessage: vi.fn((msg: { type: string }, cb?: (res: unknown) => void) => {
      const res =
        msg.type === 'uhdr-get-companion'
          ? { type: 'uhdr-companion', status: 'missing', state: null, detail: 'host not found' }
          : { display: null };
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
          saved.push(structuredClone(v));
          cb?.();
        }),
      },
    },
    tabs: { query: vi.fn(async () => [{ id: 5, url: 'https://example.com/watch' }]) },
    windows: { getCurrent: vi.fn(async () => ({ id: 1 })) },
    permissions: {
      contains: vi.fn(async (p: { permissions: string[] }) => p.permissions.every((x) => permissions.has(x))),
      request: vi.fn(async () => false),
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
  vi.unstubAllGlobals();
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

const $ = <T extends HTMLElement>(root: HTMLElement, id: string): T => root.querySelector(`#${id}`) as T;

describe('popup app', () => {
  it('draws the stored settings, the site and the version', async () => {
    const root = await mount();
    expect($<HTMLInputElement>(root, 'hdr').checked).toBe(false);
    expect($<HTMLInputElement>(root, 'vsr').checked).toBe(true);
    expect($(root, 'siteLabel').textContent).toBe('Disable on example.com');
    expect($(root, 'aboutVersion').textContent).toBe('v1.2.3');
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
    expect($<HTMLSelectElement>(root, 'batteryPreset').disabled).toBe(true);
    vsr.checked = true;
    vsr.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(saved.at(-1)?.[SETTINGS_KEY]).toMatchObject({ batteryVsr: true }));
    const select = $<HTMLSelectElement>(root, 'batteryPreset');
    await vi.waitFor(() => expect(select.disabled).toBe(false));
    select.value = 'low';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() => expect(saved.at(-1)?.[SETTINGS_KEY]).toMatchObject({ batteryPreset: 'low' }));
    const off = $<HTMLInputElement>(root, 'batteryEnabled');
    off.checked = false;
    off.dispatchEvent(new Event('change', { bubbles: true }));
    await vi.waitFor(() =>
      expect(saved.at(-1)?.[SETTINGS_KEY]).toMatchObject({ batteryEnabled: false, enabled: true }),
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

describe('unlessSame', () => {
  it('keeps the old value when the new one holds the same data, so the popup does not draw again', () => {
    const prev = [{ key: 'GPU', value: 'x' }];
    expect(unlessSame([{ key: 'GPU', value: 'x' }])(prev)).toBe(prev);
    const next = [{ key: 'GPU', value: 'y' }];
    expect(unlessSame(next)(prev)).toBe(next);
    expect(unlessSame(null)(null)).toBe(null);
  });
});
