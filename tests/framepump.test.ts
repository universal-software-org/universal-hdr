// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { describe, expect, it } from 'vitest';
import { FramePump } from '../src/content/framepump';

// A video that records its pending requestVideoFrameCallback registrations.
function fakeVideo() {
  let next = 1;
  const pending = new Map<number, () => void>();
  return {
    pending,
    requestVideoFrameCallback: (cb: () => void) => {
      pending.set(next, cb);
      return next++;
    },
    cancelVideoFrameCallback: (id: number) => void pending.delete(id),
    /** The browser delivering a frame to every pending callback. */
    deliver() {
      const cbs = [...pending.values()];
      pending.clear();
      for (const cb of cbs) cb();
    },
  };
}

function setup(visible = true) {
  const video = fakeVideo();
  const state = { visible, frames: 0 };
  const pump: FramePump = new FramePump(
    video,
    () => {
      state.frames++;
      pump.next();
    },
    () => state.visible,
  );
  return { video, state, pump };
}

describe('FramePump', () => {
  it('keeps exactly one callback pending while the video is on screen', () => {
    const { video, state, pump } = setup();
    pump.arm();
    expect(video.pending.size).toBe(1);
    video.deliver();
    video.deliver();
    expect(state.frames).toBe(2);
    expect(video.pending.size).toBe(1);
  });

  it('arm() replaces the pending callback instead of adding a second', () => {
    const { video, pump } = setup();
    pump.arm();
    pump.arm();
    pump.arm();
    expect(video.pending.size).toBe(1);
  });

  // The YouTube reset: a callback left pending on a scrolled-away, paused video makes the player drop the media source.
  it('leaves nothing pending once the video goes offscreen', () => {
    const { video, state, pump } = setup();
    pump.arm();
    state.visible = false;
    pump.cancel();
    expect(video.pending.size).toBe(0);
    expect(pump.pending).toBe(false);
  });

  it('does not re-register from the frame handler or arm() while offscreen', () => {
    const { video, state, pump } = setup();
    pump.arm();
    state.visible = false; // a frame is already in flight when the observer reports offscreen
    video.deliver();
    expect(video.pending.size).toBe(0);
    pump.arm(); // for example a source change or the watchdog
    pump.next();
    expect(video.pending.size).toBe(0);
  });

  it('resumes when the video comes back on screen', () => {
    const { video, state, pump } = setup();
    pump.arm();
    state.visible = false;
    pump.cancel();
    state.visible = true;
    pump.arm();
    expect(video.pending.size).toBe(1);
    video.deliver();
    expect(video.pending.size).toBe(1);
  });

  it('cancel() is safe with nothing pending and on a video without cancelVideoFrameCallback', () => {
    const { pump } = setup();
    expect(() => pump.cancel()).not.toThrow();
    const bare = { requestVideoFrameCallback: () => 7 };
    const p = new FramePump(
      bare,
      () => {},
      () => true,
    );
    p.arm();
    expect(() => p.cancel()).not.toThrow();
    expect(p.pending).toBe(false);
  });
});
