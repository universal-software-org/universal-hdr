// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The built extension in a real Chromium on software WebGPU (SwiftShader): the content script finds a video, the overlay's passes run
// with the real WGSL, and what they draw is the video's picture. The headless browser does not composite a WebGPU canvas, so the
// drawn pixels are read back on the GPU by the opt-in probe (src/content/probe.ts). Run with `npm run test:e2e` (builds first).
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect, test } from '@playwright/test';
import type { BrowserContext, BrowserContextOptions, Page, Worker } from '@playwright/test';
import type { Settings, StatusFrame } from '../src/shared/types';

export const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const extension = path.join(root, '.output/chrome-mv3');
export const ORIGIN = 'https://uhdr.test';

// A 320x180 picture shown at 960x540 (a 3x upscale): red left half, gray right half, and a moving square along the top so that
// frames keep coming. Played through a <video> from canvas.captureStream(), so no codec or media file is needed.
export const PAGE = `<!doctype html><meta charset=utf-8>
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

/** Launches Chromium with the built extension(s) and software WebGPU, and serves the test page at ORIGIN. */
export async function launch(
  extensions: string[] = [extension],
  page: string = PAGE,
  options: BrowserContextOptions = {},
): Promise<BrowserContext> {
  const list = extensions.join(',');
  const context = await chromium.launchPersistentContext('', {
    channel: 'chromium',
    viewport: { width: 1000, height: 600 },
    ...options,
    args: [
      `--disable-extensions-except=${list}`,
      `--load-extension=${list}`,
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
  await context.route(`${ORIGIN}/**`, (route) => route.fulfill({ contentType: 'text/html', body: page }));
  return context;
}

/** The browser of the running test. */
export const session = {} as { context: BrowserContext; worker: Worker };

/** Starts the browser for a test (call from beforeEach; afterEach closes it). */
export function browserPerTest(): void {
  test.beforeEach(async () => {
    session.context = await launch();
    session.worker = session.context.serviceWorkers()[0] ?? (await session.context.waitForEvent('serviceworker'));
  });
  test.afterEach(() => session.context?.close());
}

/** Stores settings (merged over the defaults by the extension), as the popup would. Plugged in, so the battery options stay out of it. */
export async function store(settings: Partial<Settings>): Promise<void> {
  await session.worker.evaluate((s) => chrome.storage.local.set({ uhdr: s }), { powerSource: 'plugged', ...settings });
}

/** The content script's status for the test page, read the way the popup reads it. */
export function status(): Promise<StatusFrame | undefined> {
  return session.worker.evaluate(async (origin) => {
    const [tab] = await chrome.tabs.query({ url: `${origin}/*` });
    if (tab?.id === undefined) return undefined;
    const [r] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => (globalThis as { __uhdrStatus?: () => unknown }).__uhdrStatus?.(),
    });
    return r?.result as StatusFrame | undefined;
  }, ORIGIN);
}

export async function openPage(): Promise<Page> {
  const page = await session.context.newPage();
  await page.goto(`${ORIGIN}/`);
  return page;
}

/** chrome://gpu's feature status and GPU process log, as text: what the browser could not set up on this machine. */
export async function gpuReport(): Promise<string> {
  const page = await session.context.newPage();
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
export async function running(upscaler: string) {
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

export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

/**
 * The overlay as shown: the canvas covers the video exactly, the video is hidden, and the drawn picture is the video's (red on the left,
 * gray on the right). On this SDR display the output is sRGB-encoded and close to the source, give or take the tone and sharpening.
 */
export async function expectPicture(page: Page): Promise<void> {
  const canvas = page.locator('canvas[data-uhdr]');
  await expect(canvas).toHaveCount(1);
  expect(await canvas.boundingBox()).toEqual(await page.locator('video').boundingBox());
  await expect(page.locator('video')).toHaveCSS('opacity', '0');
  await expect(async () => {
    const overlay = (await status())?.overlays[0];
    const probe = overlay?.probe;
    expect(probe, 'probe read back').toBeTruthy();
    // A Chromium with the srgb-linear canvas color space (the overlay's first choice) leaves the probe linear; one without it gets the
    // shader's sRGB encoding. Compare in whichever the overlay reports.
    const linear = overlay?.encoding === 'linear';
    const expected = (v: number): number => (linear ? srgbToLinear(v / 255) : v / 255);
    const [left, right] = probe!;
    const [lr, lg, lb] = left!;
    const [rr, rg, rb] = right!;
    expect(lr, 'left is red').toBeCloseTo(expected(200), 1);
    expect(Math.max(lg, lb), 'left is red').toBeLessThan(0.3);
    expect(rg, 'right is mid gray').toBeCloseTo(expected(128), 1);
    expect(Math.max(rr, rg, rb) - Math.min(rr, rg, rb), 'right is gray').toBeLessThan(0.03);
  }).toPass({ timeout: 15_000 });
}
