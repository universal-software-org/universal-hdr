// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The built extension in a real Chromium on software WebGPU (SwiftShader): the content script finds a video, the overlay's passes run
// with the real WGSL, and what they draw is the video's picture. The headless browser does not composite a WebGPU canvas, so the
// drawn pixels are read back on the GPU by the opt-in probe (src/content/probe.ts). Run with `npm run test:e2e` (builds first).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import {
  ORIGIN,
  expectPicture,
  extension,
  launch,
  openPage,
  running,
  session,
  status,
  store,
  browserPerTest,
} from './harness';

browserPerTest();

test('EASU: the overlay replaces the video with the upscaled picture', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  const ov = await running('Low (EASU)');
  expect(ov).toMatchObject({ w: 960, h: 540, tier: 'low', hdrAvailable: false, sourceHdr: false });
  await expectPicture(page);
});

test('HDR without VSR: single-pass direct path draws the picture at native video resolution', async () => {
  await store({ preset: 'low', hdr: true, vsr: false, adaptive: 1 });
  const page = await openPage();
  const ov = await running('Low (EASU)');
  expect(ov).toMatchObject({ w: 320, h: 180, vsrOn: false, hdrOn: true, sourceHdr: false });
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

test('the settings change while running', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await store({ preset: 'low', sharpness: 1 });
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
  await session.worker.evaluate(async (origin) => {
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

// Two installed copies (a store build and a sideload: different extension IDs) both run in one page, each in its own JS world, so
// neither sees the other's module state; only the DOM is shared. Exactly one of them may drive a video.
test('two installed copies of the extension: one overlay per video, and the page stays responsive', async () => {
  await session.context.close();
  const second = fs.mkdtempSync(path.join(os.tmpdir(), 'uhdr-copy-'));
  fs.cpSync(extension, second, { recursive: true });
  session.context = await launch([extension, second]);
  const context = session.context;
  while (context.serviceWorkers().length < 2) await context.waitForEvent('serviceworker');
  expect(new Set(context.serviceWorkers().map((w) => new URL(w.url()).host)).size).toBe(2);
  for (const w of context.serviceWorkers())
    await w.evaluate((s) => chrome.storage.local.set({ uhdr: s }), { powerSource: 'plugged', preset: 'low' });

  const page = await context.newPage();
  await page.addInitScript(() => {
    const w = window as unknown as { __gaps: number[]; __long: number };
    w.__gaps = [];
    w.__long = 0;
    let last = performance.now();
    const tick = (t: number): void => {
      w.__gaps.push(t - last);
      last = t;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    new PerformanceObserver((l) => {
      w.__long += l.getEntries().length;
    }).observe({ type: 'longtask', buffered: true });
  });
  await page.goto(`${ORIGIN}/`);
  // Give both copies time to start and to fight over the video, if they do.
  const seen = new Set<number>();
  for (let i = 0; i < 20; i++) {
    seen.add(await page.locator('canvas[data-uhdr]').count());
    await page.waitForTimeout(250);
  }
  expect(
    [...seen].filter((n) => n > 1),
    'never two overlays over one video',
  ).toEqual([]);
  await expect(page.locator('canvas[data-uhdr]')).toHaveCount(1);
  await expect(page.locator('video')).toHaveCSS('opacity', '0');
  const { gaps, long } = await page.evaluate(() => {
    const w = window as unknown as { __gaps: number[]; __long: number };
    return { gaps: w.__gaps.slice(5), long: w.__long };
  });
  expect(gaps.length, 'frames kept coming').toBeGreaterThan(60);
  expect(Math.max(...gaps), 'longest frame gap (ms)').toBeLessThan(250);
  expect(long, 'long tasks').toBe(0);
  fs.rmSync(second, { recursive: true, force: true });
});
