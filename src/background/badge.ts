// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Keeps the toolbar badge of each tab: content frames report what they would like to show, the badge is the best of them.
import { BADGE_STYLE, mergeBadges, type Badge } from '../shared/badge';

/** The part of chrome.action used here (a parameter so it can be faked in tests). */
export interface ActionApi {
  setBadgeText(d: { tabId: number; text: string }): unknown;
  setBadgeBackgroundColor(d: { tabId: number; color: string }): unknown;
  setBadgeTextColor?(d: { tabId: number; color: string }): unknown;
}

export class TabBadges {
  private readonly frames = new Map<number, Map<number, Badge>>(); // tabId -> frameId -> badge

  constructor(private readonly action: ActionApi) {}

  /** A frame reports its badge (null = nothing to show). */
  report(tabId: number, frameId: number, badge: Badge | null): void {
    let byFrame = this.frames.get(tabId);
    if (!byFrame) this.frames.set(tabId, (byFrame = new Map()));
    if (badge) byFrame.set(frameId, badge);
    else byFrame.delete(frameId);
    this.apply(tabId);
  }

  /** The tab navigates or closes: forget its frames (Chrome clears the badge of a navigated tab itself). */
  forget(tabId: number): void {
    this.frames.delete(tabId);
  }

  private apply(tabId: number): void {
    const best = mergeBadges([...(this.frames.get(tabId)?.values() ?? [])]);
    const call = (r: unknown): void => {
      if (r && typeof (r as Promise<unknown>).catch === 'function') (r as Promise<unknown>).catch(() => {});
    };
    try {
      call(this.action.setBadgeText({ tabId, text: best ? best.text : '' }));
      if (best) {
        const s = BADGE_STYLE[best.kind];
        call(this.action.setBadgeBackgroundColor({ tabId, color: s.color }));
        call(this.action.setBadgeTextColor?.({ tabId, color: s.textColor }));
      }
    } catch (_) {
      /* the tab is gone */
    }
  }
}
