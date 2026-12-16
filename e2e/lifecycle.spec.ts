// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The overlay's life in a real Chromium: the cases formal/SPEC.md (R4, R6, R7, R8) names, which the unit tests only run against a fake
// device. The GPU device is lost for real by killing the browser's GPU process.
import { execFileSync } from 'node:child_process';
import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';
import { browserPerTest, expectPicture, openPage, running, status, store } from './harness';

browserPerTest();

/** Kills the GPU process of the test browser (found by its profile directory, so no other browser is touched). */
function killGpuProcess(): void {
  const pids = execFileSync('ps', ['-eo', 'pid,args'], { encoding: 'utf8' })
    .split('\n')
    .filter((l) => l.includes('type=gpu-process') && l.includes('playwright_chromiumdev_profile'))
    .map((l) => Number(l.trim().split(/\s+/)[0]));
  expect(pids.length, 'a GPU process to kill').toBeGreaterThan(0);
  for (const pid of pids) process.kill(pid, 'SIGKILL');
}

/** Kills the GPU process and waits until the content script has heard that its device is lost. */
async function loseDevice(page: Page): Promise<void> {
  const heard = page.waitForEvent('console', {
    predicate: (m) => m.text().includes('GPU device lost'),
    timeout: 30_000,
  });
  killGpuProcess();
  await heard;
}

/** The overlay runs again and draws frames. */
async function recovered(): Promise<void> {
  await expect
    .poll(async () => (await status())?.overlays[0], { timeout: 30_000 })
    .toMatchObject({ state: 'running', upscaler: 'Low (EASU)', fps: expect.any(Number) });
  await expect.poll(async () => (await status())?.overlays[0]?.fps ?? 0, { timeout: 30_000 }).toBeGreaterThan(5);
}

const overlayCount = async (): Promise<number> => (await status())?.overlays.length ?? 0;

/** The overlay of a video is gone for good: no canvas, the video shows itself again, and nothing is running. */
async function expectGivenBack(page: Page): Promise<void> {
  await expect(page.locator('canvas[data-uhdr]')).toHaveCount(0);
  await expect(page.locator('video').first()).toHaveCSS('opacity', '1');
  await expect.poll(overlayCount).toBe(0);
}

test('a lost GPU device: the overlay starts again on a new one and draws the same picture', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await loseDevice(page);
  await recovered();
  await expectPicture(page);
});

test('a lost GPU device with two videos: both overlays recover on one new device', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await page.evaluate(() => {
    const second = document.createElement('video');
    second.muted = true;
    second.autoplay = true;
    second.style.cssText = 'display:block;width:640px;height:360px';
    second.srcObject = (document.getElementById('v') as HTMLVideoElement).srcObject;
    document.body.append(second);
  });
  await expect.poll(overlayCount, { timeout: 30_000 }).toBe(2);
  await loseDevice(page);
  await expect
    .poll(async () => (await status())?.overlays.map((o) => o.state), { timeout: 30_000 })
    .toEqual(['running', 'running']);
  await expect(page.locator('canvas[data-uhdr]')).toHaveCount(2);
  for (const video of await page.locator('video').all()) await expect(video).toHaveCSS('opacity', '0');
});

test('a second loss within a minute ends the overlay and gives the video back', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await loseDevice(page);
  await recovered();
  await loseDevice(page);
  await expectGivenBack(page);
  expect((await status())?.failures[0]?.reason).toMatch(/lost twice/);
});

test('turning the extension off at any moment of start-up leaves the video as it was', async () => {
  for (const delay of [0, 15, 40, 90, 200, 450]) {
    await store({ preset: 'low', enabled: true });
    const page = await openPage();
    await page.waitForTimeout(delay);
    await store({ preset: 'low', enabled: false });
    await page.waitForTimeout(600);
    await expectGivenBack(page);
    await store({ preset: 'low', enabled: true });
    await running('Low (EASU)'); // and it can still start afterwards
    await page.close();
  }
});

test('a video scrolled out of view stops drawing, and draws again when it is back', async () => {
  await store({ preset: 'low' });
  const page = await openPage();
  await running('Low (EASU)');
  await page.evaluate(() => {
    document.body.style.paddingBottom = '4000px';
    window.scrollTo(0, 3000);
  });
  await expect.poll(async () => (await status())?.overlays[0]?.fps, { timeout: 15_000 }).toBe(0);
  await page.evaluate(() => window.scrollTo(0, 0));
  await expect.poll(async () => (await status())?.overlays[0]?.fps ?? 0, { timeout: 15_000 }).toBeGreaterThan(0);
  await expectPicture(page);
});
