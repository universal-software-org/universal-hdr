// The shaders and weights the content script gets from the background worker: asked once, asked again after a failure.
import { beforeEach, expect, it, vi } from 'vitest';

type Reply = (res?: unknown) => void;
let answer: (cb: Reply) => void;
let lastError: { message: string } | undefined;
const sendMessage = vi.fn((_msg: unknown, cb: Reply) => answer(cb));

beforeEach(() => {
  vi.resetModules();
  sendMessage.mockClear();
  lastError = undefined;
  vi.stubGlobal('chrome', {
    runtime: {
      sendMessage,
      get lastError() {
        return lastError;
      },
    },
  });
});

const ASSETS = { wgsl: 'fn vs_main() {}', weights: { m: 'AAAA' } };

it('asks the background once, and keeps the answer', async () => {
  answer = (cb) => setTimeout(() => cb(ASSETS), 0);
  const { loadAssets, loadedAssets } = await import('../src/content/assets');
  expect(() => loadedAssets()).toThrow('shaders not loaded');
  const [a, b] = await Promise.all([loadAssets(), loadAssets()]);
  expect(a).toBe(ASSETS);
  expect(b).toBe(ASSETS);
  expect(await loadAssets()).toBe(ASSETS);
  expect(loadedAssets()).toBe(ASSETS);
  expect(sendMessage).toHaveBeenCalledOnce();
  expect(sendMessage.mock.calls[0]![0]).toEqual({ type: 'uhdr-get-assets' });
});

it('fails on no answer or an orphaned context, and asks again on the next call', async () => {
  const { loadAssets } = await import('../src/content/assets');
  answer = (cb) => {
    lastError = { message: 'Receiving end does not exist.' };
    cb(undefined);
    lastError = undefined;
  };
  await expect(loadAssets()).rejects.toThrow('Could not load the shaders: Receiving end does not exist.');
  answer = () => {
    throw new Error('Extension context invalidated.');
  };
  await expect(loadAssets()).rejects.toThrow('Extension context invalidated.');
  answer = (cb) => cb({ nonsense: true });
  await expect(loadAssets()).rejects.toThrow('no answer from the extension');
  answer = (cb) => cb(ASSETS);
  await expect(loadAssets()).resolves.toBe(ASSETS);
  expect(sendMessage).toHaveBeenCalledTimes(4);
});
