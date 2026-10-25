// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Chrome does not inject an installed or updated extension into pages that are already open, and the old copy there is orphaned (dead): the
// background injects the content script itself, so the user does not have to reload every tab. A first script marks each frame's world as
// re-injected, so the new copy announces itself and the old one stops (see src/content/index.ts).

/** Injects the content script into every frame of every open web page. Not in Firefox, which does it itself. */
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
      const target = { tabId: tab.id, allFrames: true };
      try {
        await chrome.scripting.executeScript({ target, func: markReinjected });
        await chrome.scripting.executeScript({ target, files: [file] });
      } catch {
        // Restricted pages (Web Store, chrome://, file URLs without access) reject: expected.
      }
    }),
  );
}

/** Runs in each frame before the re-injection: marks this world as re-injected. */
export function markReinjected(): void {
  (globalThis as { __uhdrReinjected?: boolean }).__uhdrReinjected = true;
}
