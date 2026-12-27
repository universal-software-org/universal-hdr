// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Audits the built popup in both themes, on the desktop popup and as Firefox for Android shows it (a 360px touch page), filled with
// long names and dimmed by the battery: WCAG AA contrast, no overflow, single-row bars, no blank gaps, focus rings and touch targets.
import { expect, test } from '@playwright/test';
import type { BrowserContext, BrowserContextOptions, Page } from '@playwright/test';
import { PAGE, launch } from './harness';

const HOST = `${'a-very-long-subdomain.'.repeat(2)}video-hosting.example`.slice(0, 60);
const PROFILES = Object.fromEntries(
  [1, 2, 3].map((i) => [
    `${2779098405 + i}`,
    { name: `Alienware AW3225QF 32 inch 4K QD-OLED Gaming Monitor number ${i}`, enabled: i !== 2, values: {} },
  ]),
);

const FORMS: Record<string, BrowserContextOptions> = {
  desktop: { viewport: { width: 388, height: 600 } },
  android: {
    viewport: { width: 360, height: 780 },
    hasTouch: true,
    isMobile: true,
    userAgent:
      'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0 Mobile Safari/537.36',
  },
};
const TABS = ['HDR', 'VSR', 'Setup', 'Status'];

/** The tab, monitor, companion app and page status the popup would get, with names long enough to break a careless layout. */
function stress(host: string): void {
  const c = chrome as unknown as Record<string, Record<string, unknown>>;
  c.tabs!.query = async () => [{ id: 1, url: `https://${host}/watch` }];
  c.permissions!.contains = async () => true;
  const overlay = {
    srcW: 1920,
    srcH: 1080,
    w: 3840,
    h: 2160,
    fps: 60,
    state: 'running',
    upscaler: 'Auto: Lite (AI, one pass) for this 2x upscale on an integrated GPU',
    hdrOn: true,
    toneMapping: true,
  };
  c.scripting!.executeScript = async () => [
    {
      frameId: 0,
      result: {
        frame: `https://${host}/`,
        platform: 'windows',
        supported: true,
        enabled: true,
        displayHdr: true,
        hdrAvailable: true,
        gpu: { vendor: 'intel', architecture: 'xe-2lpg', description: 'Intel(R) Arc(TM) B390 Graphics' },
        overlays: [overlay, overlay],
        failures: [{ src: `https://${host}/${'segment'.repeat(20)}.mp4`, reason: 'cross-origin video cannot be read' }],
      },
    },
  ];
  c.runtime!.sendMessage = (msg: { type: string }, cb?: (res: unknown) => void) => {
    const res =
      msg.type === 'uhdr-get-companion'
        ? { type: 'uhdr-companion', status: 'missing', state: null, detail: 'Specified native host not found.' }
        : {
            display: { id: 2779098406, name: 'Alienware AW3225QF 32 inch 4K QD-OLED Gaming Monitor', isPrimary: true },
          };
    cb?.(res);
    return Promise.resolve(res);
  };
}

/** Every layout and contrast fault of what the popup shows right now. */
function faults(touch: boolean): string[] {
  const out: string[] = [];
  const root = document.documentElement;
  const name = (el: Element): string =>
    `${el.tagName.toLowerCase()}${el.id ? `#${el.id}` : ''}.${el.className} "${el.textContent?.trim().slice(0, 40)}"`;
  const visible = (el: Element): boolean => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden' && !el.closest('.sr-only');
  };
  const rgba = (css: string): number[] => {
    const n = css.match(/[\d.]+/g)!.map(Number);
    return [n[0]!, n[1]!, n[2]!, n[3] ?? 1];
  };
  const over = (top: number[], under: number[], alpha: number): number[] =>
    [0, 1, 2].map((i) => top[i]! * alpha + under[i]! * (1 - alpha));
  const background = (el: Element | null): number[] => {
    if (!el) return [255, 255, 255];
    const c = rgba(getComputedStyle(el).backgroundColor);
    return c[3] === 1 ? c.slice(0, 3) : over(c, background(el.parentElement), c[3]!);
  };
  const opacity = (el: Element | null): number =>
    el ? Number(getComputedStyle(el).opacity) * opacity(el.parentElement) : 1;
  const luminance = (c: number[]): number =>
    [0.2126, 0.7152, 0.0722].reduce((sum, k, i) => {
      const v = c[i]! / 255;
      return sum + k * (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
    }, 0);
  const ratio = (a: number[], b: number[]): number => {
    const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
    return (hi! + 0.05) / (lo! + 0.05);
  };

  const all = Array.from(document.body.querySelectorAll('*')).filter((el) => !el.closest('option'));
  if (root.scrollWidth > root.clientWidth) out.push(`horizontal overflow ${root.scrollWidth} > ${root.clientWidth}`);
  for (const el of all.filter(visible)) {
    if (el.getBoundingClientRect().right > root.clientWidth + 0.5) out.push(`clipped on the right: ${name(el)}`);
    // Text: notes saying why something is off must be readable even inside an inert section.
    const text = Array.from(el.childNodes).some((n) => n.nodeType === Node.TEXT_NODE && n.textContent!.trim());
    if (!text || (el.closest('[inert], :disabled') && !el.closest('.note'))) continue;
    const bg = background(el);
    const fg = rgba(getComputedStyle(el).color);
    const got = ratio(over(fg, bg, fg[3]! * opacity(el)), bg);
    if (got < 4.5) out.push(`contrast ${got.toFixed(2)}: ${name(el)}`);
  }
  for (const input of Array.from(document.querySelectorAll<HTMLInputElement>('.switch input')).filter(visible)) {
    if (input.closest('[inert]') || input.disabled) continue;
    const track = getComputedStyle(input.nextElementSibling!);
    const got = ratio(rgba(track.borderTopColor), background(input.parentElement));
    if (got < 3) out.push(`switch contrast ${got.toFixed(2)}: ${input.id}`);
  }

  for (const el of Array.from(document.querySelectorAll('.hint, #saveMsg, #companionDetail, #peakNote, p, div'))) {
    if (el.textContent.trim() || el.children.length) continue;
    const s = getComputedStyle(el);
    const taken = el.getBoundingClientRect().height + parseFloat(s.marginTop) + parseFloat(s.marginBottom);
    if (s.display !== 'none' && taken > 0) out.push(`blank element takes ${taken}px: ${name(el)}`);
  }

  for (const row of ['header', '.subbar', '.tabs']) {
    const items = Array.from(document.querySelector(row)!.children).filter(visible);
    const boxes = items.map((el) => el.getBoundingClientRect());
    if (Math.max(...boxes.map((b) => b.top)) >= Math.min(...boxes.map((b) => b.bottom)))
      out.push(`${row} wraps onto a second row`);
  }

  if (touch) {
    for (const el of Array.from(document.querySelectorAll('button, select, input, summary, a')).filter(visible)) {
      const r = el.getBoundingClientRect();
      if (r.width < 43.5 || r.height < 43.5) out.push(`target ${r.width}x${r.height}: ${name(el)}`);
    }
  }
  return out;
}

let context: BrowserContext;
test.afterEach(() => context?.close());

async function openPopup(form: BrowserContextOptions, scheme: 'light' | 'dark', stored: object): Promise<Page> {
  context = await launch(undefined, PAGE, { ...form, colorScheme: scheme, reducedMotion: 'reduce' });
  const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'));
  await worker.evaluate((s) => chrome.storage.local.set({ uhdr: s }), stored);
  await context.addInitScript(stress, HOST);
  const page = await context.newPage();
  await page.goto(`chrome-extension://${new URL(worker.url()).host}/popup.html`);
  await expect(page.getByRole('tablist')).toBeVisible();
  return page;
}

for (const [form, options] of Object.entries(FORMS)) {
  for (const scheme of ['light', 'dark'] as const) {
    for (const [state, stored] of Object.entries({
      running: { powerSource: 'plugged', profiles: PROFILES },
      battery: { powerSource: 'battery', batteryHdr: false, batteryVsr: false, profiles: PROFILES },
      off: { enabled: false, profiles: PROFILES },
    })) {
      test(`popup UI: ${form}, ${scheme}, ${state}`, async () => {
        const info = test.info();
        const page = await openPopup(options, scheme, stored);
        const touch = form === 'android';
        expect(await page.evaluate(() => document.documentElement.classList.contains('android'))).toBe(touch);
        expect(await page.evaluate(() => document.body.getBoundingClientRect().width)).toBe(touch ? 360 : 388);
        await expect(page.locator('#siteLabel')).toHaveAttribute('title', `Disable on ${HOST}`);
        for (const tab of TABS) {
          await page.getByRole('tab', { name: tab, exact: true }).click();
          await page.screenshot({ path: info.outputPath(`${tab}.png`), fullPage: true });
          expect(await page.evaluate(faults, touch), `${tab}, closed`).toEqual([]);
          await page.evaluate(() => document.querySelectorAll('details').forEach((d) => (d.open = true)));
          expect(await page.evaluate(faults, touch), `${tab}, expanded`).toEqual([]);
          await page.evaluate(() => document.querySelectorAll('details').forEach((d) => (d.open = false)));
        }
        if (state !== 'running') return;

        // The confirmations take the buttons' places.
        await page.getByRole('tab', { name: 'Setup' }).click();
        await page.locator('#reset').click();
        await page.locator('summary', { hasText: 'Saved profiles' }).click();
        await page.locator('#profileList button.del').first().click();
        await page.screenshot({ path: info.outputPath('confirm.png'), fullPage: true });
        expect(await page.evaluate(faults, touch), 'confirmations').toEqual([]);

        // Keyboard: the tabs move with the arrows, and the focused one shows its ring.
        await page.getByRole('tab', { name: 'Setup' }).focus();
        await page.keyboard.press('ArrowRight');
        const status = page.getByRole('tab', { name: 'Status' });
        await expect(status).toBeFocused();
        await expect(status).toHaveAttribute('aria-selected', 'true');
        await expect(status).toHaveCSS('outline-style', 'solid');
        await expect(status).toHaveCSS('outline-width', '2px');
        await page.keyboard.press('Home');
        await expect(page.getByRole('tab', { name: 'HDR', exact: true })).toBeFocused();
      });
    }
  }
}
