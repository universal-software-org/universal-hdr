// @vitest-environment happy-dom
// Two installed copies share only the DOM: a video is claimed by an attribute, and a claim counts only while its copy answers.
import { beforeEach, expect, it } from 'vitest';
import { COPY_ID, OWNER_ATTR, answerPings, canvasOfOther, claimVideo, releaseVideo } from '../src/content/claim';
import { restoreLeftovers } from '../src/content/placement';

let video: HTMLVideoElement;
let alive = true;
answerPings(() => alive);

/** What another copy's world does: it answers the ping with its own alive attribute. */
function otherCopy(id: string, isAlive: () => boolean): void {
  window.addEventListener('uhdr-ping', () => {
    if (isAlive()) document.documentElement.setAttribute(`data-uhdr-alive-${id}`, '');
  });
}

beforeEach(() => {
  document.body.replaceChildren();
  video = document.createElement('video');
  document.body.append(video);
});

it('claims a free video and releases it', () => {
  expect(claimVideo(video)).toBe(true);
  expect(video.getAttribute(OWNER_ATTR)).toBe(COPY_ID);
  releaseVideo(video);
  expect(video.hasAttribute(OWNER_ATTR)).toBe(false);
});

it('leaves a video claimed by another live copy alone, and its canvas and opacity', () => {
  let live = true;
  otherCopy('other1', () => live);
  video.setAttribute(OWNER_ATTR, 'other1');
  expect(claimVideo(video)).toBe(false);
  expect(video.getAttribute(OWNER_ATTR)).toBe('other1');
  releaseVideo(video); // not ours
  expect(video.getAttribute(OWNER_ATTR)).toBe('other1');

  const canvas = document.createElement('canvas');
  canvas.setAttribute('data-uhdr', 'other1');
  video.after(canvas);
  restoreLeftovers(document);
  expect(canvas.isConnected).toBe(true);
  expect(canvasOfOther(canvas)).toBe(true);

  live = false; // the copy dies without cleaning up
  expect(claimVideo(video)).toBe(true);
  restoreLeftovers(document);
  expect(canvas.isConnected).toBe(false);
});

it('takes over a video claimed by a copy that never answers', () => {
  video.setAttribute(OWNER_ATTR, 'gone');
  expect(claimVideo(video)).toBe(true);
  expect(video.getAttribute(OWNER_ATTR)).toBe(COPY_ID);
});

it('leaves no alive marker on the page after asking', () => {
  otherCopy('other2', () => true);
  video.setAttribute(OWNER_ATTR, 'other2');
  expect(claimVideo(video)).toBe(false);
  expect(document.documentElement.getAttributeNames().filter((n) => n.startsWith('data-uhdr-alive-'))).toEqual([]);
});
