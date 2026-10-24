// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/** The part of a video element the pump uses. */
export interface FrameVideo {
  requestVideoFrameCallback(cb: () => void): number;
  cancelVideoFrameCallback?(id: number): void;
}

/**
 * Keeps one requestVideoFrameCallback pending on a video while `wanted()` says frames are needed, and none otherwise.
 * A callback left pending on a video that is scrolled away and paused makes YouTube's player drop the media source (the paused frame turns
 * back into the thumbnail), so nothing is registered while the video is offscreen.
 */
export class FramePump {
  private id = 0;

  constructor(
    private readonly video: FrameVideo,
    private readonly onFrame: () => void,
    private readonly wanted: () => boolean,
  ) {}

  /** Whether a callback is currently registered. */
  get pending(): boolean {
    return this.id !== 0;
  }

  /** Drops any pending callback and registers a fresh one if frames are wanted. */
  arm(): void {
    this.cancel();
    this.next();
  }

  /** Registers the next callback if frames are wanted and none is pending; call it from the frame handler. */
  next(): void {
    if (this.id === 0 && this.wanted()) this.id = this.video.requestVideoFrameCallback(this.fired);
  }

  cancel(): void {
    const id = this.id;
    this.id = 0;
    if (!id) return;
    try {
      this.video.cancelVideoFrameCallback?.(id);
    } catch (_) {
      /* the video is gone */
    }
  }

  private fired = (): void => {
    this.id = 0;
    this.onFrame();
  };
}
