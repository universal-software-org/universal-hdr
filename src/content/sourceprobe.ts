// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/** How often a source is looked at again (in frames, about every 2 s): a site can switch the stream's transfer without a new source URL. */
const REPROBE_EVERY = 120;
/** Failed looks at one source after which it is left alone until the next re-probe (a tainted or not yet decodable source). */
const MAX_FAILS = 5;

/**
 * Tells a native HDR source (PQ or HLG transfer) from an SDR one, from the colour space of the decoded frame (VideoFrame wraps it, so a
 * look is cheap). Looks on the first frame of a source and then every REPROBE_EVERY frames.
 */
export class SourceProbe {
  hdr = false;
  /** The transfer of the last frame looked at ('pq', 'hlg', 'bt709', ...), null before one was. */
  transfer: string | null = null;
  private count = 0;
  private src: string | undefined = undefined;
  private fails = 0;

  /** A new source loads into the video: look at its first frame. */
  reset(): void {
    this.count = 0;
    this.src = '';
  }

  /** Called per drawn frame; returns true when `hdr` changed. */
  check(video: HTMLVideoElement): boolean {
    this.count += 1;
    if (this.count % REPROBE_EVERY !== 1 && this.src === video.currentSrc) return false;
    if (typeof VideoFrame !== 'function') return false;
    let frame: VideoFrame | undefined;
    try {
      frame = new VideoFrame(video);
      this.src = video.currentSrc; // remembered only once the look worked, so a failed one is retried on the next frame
      // DOM typings omit the HDR transfers 'pq' / 'hlg', so widen to string.
      const t = (frame.colorSpace && frame.colorSpace.transfer) as string | null | undefined;
      this.transfer = t || null;
      this.fails = 0;
      const hdr = t === 'pq' || t === 'hlg';
      if (hdr === this.hdr) return false;
      this.hdr = hdr;
      return true;
    } catch {
      // No frame yet (a source just changed) or an unsupported source: keep the previous answer; after a few tries stop asking until the next re-probe.
      if (++this.fails >= MAX_FAILS) this.src = video.currentSrc;
      return false;
    } finally {
      if (frame) frame.close();
    }
  }
}
