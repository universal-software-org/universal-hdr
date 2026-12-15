// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Two installed copies of the extension (a store build and a sideload: different extension IDs) both run in one page, each in its own JS
// world, so neither sees the other's module state; only the DOM is shared. Both would put an overlay over the same video and fight over it.
// A copy therefore claims a video with an attribute on it, set in the same synchronous step that checks it (so two copies cannot both win),
// and leaves a video that another live copy has claimed alone. Whether the claimant is alive is asked over the DOM too: an event on the
// window that every running copy answers at once, by setting an attribute on the document element. A copy that died without cleaning up
// (a destroyed Firefox world, an orphaned one) answers nothing, so its marker does not block anyone.
export const OWNER_ATTR = 'data-uhdr-owner';
const PING_EVENT = 'uhdr-ping';
const ALIVE_PREFIX = 'data-uhdr-alive-';

/** This copy's name in the DOM. */
export const COPY_ID = Math.random().toString(36).slice(2, 10);

/** Set by the content script: whether this copy still works (not stopped, extension still there). */
let alive: () => boolean = () => true;

/** Starts answering other copies' questions whether this one is alive. */
export function answerPings(isAlive: () => boolean): void {
  alive = isAlive;
  window.addEventListener(PING_EVENT, () => {
    if (alive()) document.documentElement.setAttribute(ALIVE_PREFIX + COPY_ID, '');
  });
}

/** Whether the copy `id` answers right now. */
export function isLive(id: string): boolean {
  if (id === COPY_ID) return alive();
  const el = document.documentElement;
  el.removeAttribute(ALIVE_PREFIX + id);
  window.dispatchEvent(new Event(PING_EVENT)); // listeners of every world run before this returns
  const answered = el.hasAttribute(ALIVE_PREFIX + id);
  // Every live copy answered, this one too: take all the answers off the page again.
  for (const name of el.getAttributeNames()) if (name.startsWith(ALIVE_PREFIX)) el.removeAttribute(name);
  return answered;
}

/** Whether another live copy has claimed `video`. */
export function ownedByOther(video: Element): boolean {
  const owner = video.getAttribute(OWNER_ATTR);
  return !!owner && owner !== COPY_ID && isLive(owner);
}

/** Claims `video` unless another live copy holds it. Synchronous, so it is settled before any overlay starts. */
export function claimVideo(video: Element): boolean {
  if (ownedByOther(video)) return false;
  video.setAttribute(OWNER_ATTR, COPY_ID);
  return true;
}

/** Gives the claim up (only if it is this copy's). */
export function releaseVideo(video: Element): void {
  if (video.getAttribute(OWNER_ATTR) === COPY_ID) video.removeAttribute(OWNER_ATTR);
}

/** Whether a canvas of an overlay (data-uhdr holds its copy's id) belongs to another live copy. */
export function canvasOfOther(canvas: Element): boolean {
  const id = canvas.getAttribute('data-uhdr');
  return !!id && id !== COPY_ID && isLive(id);
}
