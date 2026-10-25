// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Chrome does not inject an installed or updated extension into pages that are already open, and the old copy there is orphaned (dead): the
// background injects the content script itself, so the user does not have to reload every tab. A first script marks each frame's world as
// re-injected, so the new copy announces itself and the old one stops (see src/content/index.ts).
//
// Legacy copies (pre-release builds from before that announcement existed) cannot be taken over: they keep scanning and would add a second
// overlay, so their frames are skipped and still need one reload. They are recognised by `window.__uhdrLoaded` (no current copy sets it) or,
// if that world is not shared with this one, by an overlay canvas without a takeover-aware owner: no `data-uhdr-owner` on <html> and not
// marked data-uhdr="2". markReinjected's legacy check can go once no such build can still be running in an open tab.

/** Injects the content script into every frame of every open web page that has no legacy copy. Not in Firefox, which does it itself. */
export async function reinjectContentScript(): Promise<void> {
  // Firefox injects the manifest's content scripts into open tabs itself: injecting here too would run two live copies in each page.
  if (import.meta.env.FIREFOX) return;
  const file = chrome.runtime.getManifest().content_scripts?.[0]?.js?.[0];
  if (!file) return;
  let tabs: chrome.tabs.Tab[];
  try {
    tabs = await chrome.tabs.query({});
  } catch {
    return;
  }
  await Promise.all(
    tabs.map(async (tab) => {
      if (tab.id === undefined || !tab.url || !/^(https?|file):/.test(tab.url)) return;
      const tabId = tab.id;
      const target = { tabId, allFrames: true };
      try {
        const results = await chrome.scripting.executeScript({ target, func: markReinjected });
        const fresh = results.filter((r) => !r.result).map((r) => r.frameId);
        if (fresh.length === results.length) await chrome.scripting.executeScript({ target, files: [file] });
        else if (fresh.length)
          await chrome.scripting.executeScript({ target: { tabId, frameIds: fresh }, files: [file] });
      } catch {
        // Restricted pages (Web Store, chrome://, file URLs without access) reject: expected.
      }
    }),
  );
}

/** Runs in each frame before the re-injection: marks this world as re-injected and says whether a legacy copy runs there. */
export function markReinjected(): boolean {
  (globalThis as { __uhdrReinjected?: boolean }).__uhdrReinjected = true;
  return (
    !!(window as unknown as { __uhdrLoaded?: boolean }).__uhdrLoaded ||
    (!document.documentElement.hasAttribute('data-uhdr-owner') &&
      !!document.querySelector('canvas[data-uhdr]:not([data-uhdr="2"])'))
  );
}
