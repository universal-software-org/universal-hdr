// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The built extension in a real Chromium on software WebGPU (SwiftShader): the content script finds a video, the overlay's passes run
// with the real WGSL, and what they draw is the video's picture. The headless browser does not composite a WebGPU canvas, so the
// drawn pixels are read back on the GPU by the opt-in probe (src/content/probe.ts). Run with `npm run test:e2e` (builds first).
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect, test } from '@playwright/test';
import type { BrowserContext, Page, Worker } from '@playwright/test';
import type { Settings, StatusFrame } from '../src/shared/types';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const extension = path.join(root, '.output/chrome-mv3');
const ORIGIN = 'https://uhdr.test';

// A 320x180 picture shown at 960x540 (a 3x upscale): red left half, gray right half, and a moving square along the top so that
// frames keep coming. Played through a <video> from canvas.captureStream(), so no codec or media file is needed.
const PAGE = `<!doctype html><meta charset=utf-8>
<script>localStorage.setItem('uhdr-probe', '1')</script>
<style>body{margin:0;background:#000}video{display:block;width:960px;height:540px}</style>
<video id=v muted autoplay playsinline></video>
<script>
  const c = document.createElement('canvas'); c.width = 320; c.height = 180;
  const x = c.getContext('2d');
  let t = 0;
  (function paint() {
    x.fillStyle = 'rgb(200,40,40)'; x.fillRect(0, 0, 160, 180);
    x.fillStyle = 'rgb(128,128,128)'; x.fillRect(160, 0, 160, 180);
    x.fillStyle = '#fff'; x.fillRect((t++ * 4) % 312, 2, 8, 8);
    requestAnimationFrame(paint);
  })();
  const v = document.getElementById('v');
  v.srcObject = c.captureStream(30);
</script>`;

let context: BrowserContext;
let worker: Worker;

test.beforeEach(async () => {
  context = await chromium.launchPersistentContext('', {
    channel: 'chromium',
    viewport: { width: 1000, height: 600 },
    args: [
      `--disable-extensions-except=${extension}`,
      `--load-extension=${extension}`,
      // Software WebGPU that can import video frames: ANGLE on Vulkan, with SwiftShader as the Vulkan driver. (The plain SwiftShader
      // adapter loses the device on importExternalTexture.)
      '--enable-unsafe-webgpu',
      '--enable-unsafe-swiftshader',
      '--use-gl=angle',
      '--use-angle=vulkan',
      '--enable-features=Vulkan',
      '--use-vulkan=swiftshader',
      '--disable-vulkan-surface',
    ],
    // ANGLE finds its Vulkan driver through the system loader: on a machine with none installed (CI) GL does not start, and without GL
    // no video frame can be imported. The browser ships SwiftShader's driver manifest next to its executable.
    env: {
      ...process.env,
      VK_ICD_FILENAMES: path.join(path.dirname(chromium.executablePath()), 'vk_swiftshader_icd.json'),
    },
  });
  await context.route(`${ORIGIN}/**`, (route) => route.fulfill({ contentType: 'text/html', body: PAGE }));
  worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'));
});

test.afterEach(() => context?.close());

/** Stores settings (merged over the defaults by the extension), as the popup would. Plugged in, so the battery options stay out of it. */
async function store(settings: Partial<Settings>): Promise<void> {
  await worker.evaluate((s) => chrome.storage.local.set({ uhdr: s }), { powerSource: 'plugged', ...settings });
}

/** The content script's status for the test page, read the way the popup reads it. */
function status(): Promise<StatusFrame | undefined> {
  return worker.evaluate(async (origin) => {
    const [tab] = await chrome.tabs.query({ url: `${origin}/*` });
    if (tab?.id === undefined) return undefined;
    const [r] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => (globalThis as { __uhdrStatus?: () => unknown }).__uhdrStatus?.(),
    });
    return r?.result as StatusFrame | undefined;
  }, ORIGIN);
}

async function openPage(): Promise<Page> {
  const page = await context.newPage();
  await page.goto(`${ORIGIN}/`);
  return page;
}

/** chrome://gpu's feature status and GPU process log, as text: what the browser could not set up on this machine. */
async function gpuReport(): Promise<string> {
  const page = await context.newPage();
  try {
    await page.goto('chrome://gpu');
    await page.waitForTimeout(1000); // the page fills itself in
    const text = await page.evaluate(() => {
      const walk = (n: Node): string =>
        (n instanceof Element && n.shadowRoot ? walk(n.shadowRoot) : '') +
        [...n.childNodes].map((c) => (c.nodeType === Node.TEXT_NODE ? c.textContent : walk(c))).join(' ');
      return walk(document.body).replace(/\s+/g, ' ');
    });
    const between = (from: string, to: string): string => {
      const i = text.indexOf(from);
      if (i < 0) return '';
      const j = text.indexOf(to, i);
      return text.slice(i, j < 0 ? i + 2000 : j).slice(0, 2000);
    };
    return [
      between('Graphics Feature Status', 'Version Information'),
      between('Problems Detected', 'Version Information'),
      between('Log Messages', 'Download'),
    ].join('\n');
  } finally {
    await page.close();
  }
}

/** Waits until one overlay runs with the popup's upscaler label `upscaler`, then returns its status. */
async function running(upscaler: string) {
  try {
    await expect
      .poll(async () => (await status())?.overlays[0], { timeout: 30_000 })
      .toMatchObject({ state: 'running', srcW: 320, srcH: 180, upscaler });
  } catch (err) {
    // The page's own account (WebGPU support, the GPU error, failed videos) says why no overlay ran, which the poll alone does not.
    const s = await status().catch((e: unknown) => String(e));
    const gpu = await gpuReport().catch((e: unknown) => String(e));
    throw new Error(
      `${err instanceof Error ? err.message : String(err)}\nstatus: ${JSON.stringify(s, null, 2)}\nchrome://gpu: ${gpu}`,
      { cause: err },
    );
  }
  return (await status())!.overlays[0]!;
}

/**
 * The overlay as shown: the canvas covers the video exactly, the video is hidden, and the drawn picture is the video's (red on the left,
 * gray on the right). On this SDR display the output is sRGB-encoded and close to the source, give or take the tone and sharpening.
 */
async function expectPicture(page: Page): Promise<void> {
  const canvas = page.locator('canvas[data-uhdr]');
  await expect(canvas).toHaveCount(1);
  expect(await canvas.boundingBox()).toEqual(await page.locator('video').boundingBox());
  await expect(page.locator('video')).toHaveCSS('opacity', '0');
  await expect(async () => {
    const probe = (await status())?.overlays[0]?.probe;
    expect(probe, 'probe read back').toBeTruthy();
    const [left, right] = probe!;
    const [lr, lg, lb] = left!;
    const [rr, rg, rb] = right!;
    expect(lr, 'left is red').toBeCloseTo(200 / 255, 1);
    expect(Math.max(lg, lb), 'left is red').toBeLessThan(0.3);
    expect(rg, 'right is mid gray').toBeCloseTo(128 / 255, 1);
    expect(Math.max(rr, rg, rb) - Math.min(rr, rg, rb), 'right is gray').toBeLessThan(0.03);
  }).toPass({ timeout: 15_000 });
}

test('EASU: the overlay replaces the video with the upscaled picture', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  const ov = await running('Low (EASU)');
  expect(ov).toMatchObject({ w: 960, h: 540, tier: 'low', hdrAvailable: false, sourceHdr: false });
  await expectPicture(page);
});

for (const [preset, label] of [
  ['lite', 'Lite'],
  ['medium', 'Medium'],
  ['high', 'High'],
  ['max', 'Max'],
] as const) {
  test(`AI preset ${preset}: the network runs and the picture stays the video's`, async () => {
    await store({ preset });
    const page = await openPage();
    const ov = await running(label);
    expect(ov.tier).toBe(preset);
    expect(ov.upscalerNote).toBeNull();
    await expectPicture(page);
  });
}

test('clean-up off and on, and the settings change while running', async () => {
  await store({ preset: 'low', cleanup: 0 });
  const page = await openPage();
  expect((await running('Low (EASU)')).cleanup).toBe(0);
  await store({ preset: 'low', cleanup: 0.8, sharpness: 1 });
  await expect.poll(async () => (await status())?.overlays[0]?.cleanup).toBeCloseTo(0.8);
  await expectPicture(page);
});

test('turning the extension off restores the video, and on brings the overlay back', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await store({ preset: 'low', enabled: false });
  await expect(page.locator('canvas[data-uhdr]')).toHaveCount(0);
  await expect(page.locator('video')).toHaveCSS('opacity', '1');
  await store({ preset: 'low', enabled: true });
  await running('Low (EASU)');
  await expectPicture(page);
});

test('a site on the disabled list is left alone', async () => {
  await store({ preset: 'low', disabledSites: ['uhdr.test'] });
  const page = await openPage();
  await expect.poll(async () => (await status())?.siteDisabled).toBe(true);
  await page.waitForTimeout(500);
  await expect(page.locator('canvas[data-uhdr]')).toHaveCount(0);
});

test('a removed video takes its overlay with it', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await page.evaluate(() => document.querySelector('video')!.remove());
  await expect(page.locator('canvas[data-uhdr]')).toHaveCount(0);
  await expect.poll(async () => (await status())?.overlays.length).toBe(0);
});

// The update itself cannot be run here: Chromium does not bring back an extension loaded from the command line after
// chrome.runtime.reload(). What the re-injection does to a page is run instead, into a page whose copy is alive (unit-tested with fakes:
// the takeover of an orphaned copy and the clean-up after a destroyed one, tests/content-index.test.ts and tests/content-start.test.ts).
test('injecting the content script again into a running page, as the background does after an update, leaves one working copy', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await worker.evaluate(async (origin) => {
    const [tab] = await chrome.tabs.query({ url: `${origin}/*` });
    const target = { tabId: tab!.id!, allFrames: true };
    const file = chrome.runtime.getManifest().content_scripts![0]!.js![0]!;
    await chrome.scripting.executeScript({
      target,
      func: () => ((globalThis as { __uhdrReinjected?: boolean }).__uhdrReinjected = true),
    });
    await chrome.scripting.executeScript({ target, files: [file] });
  }, ORIGIN);
  await page.waitForTimeout(1000);
  await running('Low (EASU)');
  await expectPicture(page); // exactly one canvas, the video hidden, the picture drawn
});
