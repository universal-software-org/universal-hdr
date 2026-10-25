// @vitest-environment happy-dom
// "Disable on this site" in the content script's state: the frame's own host, and the top page's host from the frame's ancestors or, where the
// browser does not list them (Firefox), from the background.
import { afterEach, describe, expect, it } from 'vitest';
import { knowsTopHost, setStoredSettings, setTopHost, siteDisabled, state } from '../src/content/state';

/** Makes this window an iframe (its `top` another window), with or without location.ancestorOrigins. */
function asIframe(ancestors: string[] | undefined): void {
  Object.defineProperty(window, 'top', { configurable: true, get: () => ({}) });
  Object.defineProperty(location, 'ancestorOrigins', { configurable: true, get: () => ancestors });
}

afterEach(() => {
  Object.defineProperty(window, 'top', { configurable: true, get: () => window });
  Object.defineProperty(location, 'ancestorOrigins', { configurable: true, get: () => undefined });
  state.topHost = '';
  setStoredSettings({});
});

describe('siteDisabled', () => {
  it('the top frame: its own host', () => {
    setStoredSettings({ disabledSites: [location.hostname] });
    expect(knowsTopHost()).toBe(true);
    expect(siteDisabled()).toBe(true);
    setStoredSettings({ disabledSites: ['other.example'] });
    expect(siteDisabled()).toBe(false);
  });

  it('an iframe in Chrome: the outermost ancestor', () => {
    asIframe(['https://player.example', 'https://top.example']);
    expect(knowsTopHost()).toBe(true);
    setStoredSettings({ disabledSites: ['top.example'] });
    expect(siteDisabled()).toBe(true);
  });

  it('an iframe in Firefox: the host the background named, nothing before it answers', () => {
    asIframe(undefined);
    expect(knowsTopHost()).toBe(false);
    setStoredSettings({ disabledSites: ['top.example'] });
    expect(siteDisabled()).toBe(false);
    expect(setTopHost('top.example')).toBe(true);
    expect(setTopHost('top.example')).toBe(false);
    expect(siteDisabled()).toBe(true);
  });
});
