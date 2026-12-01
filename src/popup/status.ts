// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { parsePlatform, platformNote } from '../shared/platform';
import { onBattery } from '../shared/power';
import type { PagePower } from '../shared/power';
import { type Settings, type StatusFrame } from '../shared/types';

function percent(v: number | string): string {
  return `${Math.round(Number(v) * 100)}%`;
}

export const SLIDERS = {
  paperWhite: (v: number | string) => `${Math.round(Number(v))} nits`,
  peakNits: (v: number | string) => `${Math.round(Number(v))} nits`,
  hdrStrength: percent,
  saturation: percent,
  // Shown as the 8-bit code the floor removes (0.006 ~ 1.5/255).
  blackFloor: (v: number | string) => `${Math.round(Number(v) * 255)}/255`,
  // The stored value is an exponent on linear luma; shown as the display gamma it gives at mid-gray (sRGB ~ 2.2).
  shadowGamma: (v: number | string) => `gamma ${(Number(v) * 2.2).toFixed(2)}`,
  sharpness: percent,
  adaptive: percent,
} as const;

export type SliderKey = keyof typeof SLIDERS;

const POWER_WORDS = { plugged: 'plugged in', battery: 'on battery' } as const;
const POWER_SOURCE_WORDS = { setting: 'your setting', app: 'companion app', 'battery-api': 'browser' } as const;

/** The Power lines of the Status panel: what is used and which detector decided it, plus a warning line when nothing detected it. */
export function describePagePower(p: PagePower): { text: string; used: string | null } {
  if (p.state === 'unknown' || p.source === 'none')
    return { text: 'not detected', used: 'treated as on battery (nothing detected)' };
  return { text: `${POWER_WORDS[p.state]} (${POWER_SOURCE_WORDS[p.source]})`, used: null };
}

/** One `Key: value` line of the Status panel; `cls` colours the value. */
export interface StatusLine {
  key: string;
  value: string;
  cls?: 'ok' | 'warn' | 'bad';
}

/** A line of its own, or a group of lines about one video or one fallback (drawn as a separated item). */
export type StatusBlock = StatusLine | StatusLine[];

const ln = (key: string, value: string, cls?: StatusLine['cls']): StatusLine =>
  cls ? { key, value, cls } : { key, value };

/** The Status panel for the frames of the active tab (the top frame first). */
export function statusBlocks(frames: StatusFrame[]): StatusBlock[] {
  const out: StatusBlock[] = [];
  const [firstFrame] = frames;
  if (!firstFrame) return [ln('Page', 'extension not active on this page', 'warn')];

  const first = frames.find((f) => f.gpu) || firstFrame;
  const unsupported = frames.every((f) => !f.supported);
  if (unsupported) return [ln('WebGPU', firstFrame.gpuError || 'not available', 'bad')];

  const gpu = first.gpu;
  if (gpu) {
    const name = [gpu.vendor, gpu.architecture || gpu.device, gpu.description].filter(Boolean).join(' / ');
    out.push(ln('GPU', name || 'WebGPU active (adapter details hidden by the browser)'));
  } else {
    out.push(ln('GPU', 'not initialised yet (no video eligible)', 'warn'));
  }

  const displayHdr = frames.some((f) => f.displayHdr);
  const tone = frames.some((f) => f.overlays.some((o) => o.toneMapping));
  const hdrAvail = frames.some((f) => f.hdrAvailable && f.overlays.length);
  // hdrOn is the effective switch (the battery switch applied), so HDR turned off on battery reads as off, not as active.
  const hdrRuns = frames.some((f) => f.hdrAvailable && f.overlays.some((o) => o.hdrOn));
  const platform = parsePlatform(first.platform);
  const note = platformNote(platform);
  out.push(ln('Platform', note ? `${platform} - ${note}` : platform, note ? 'warn' : undefined));
  if (!displayHdr)
    out.push(ln('Display HDR', 'off - HDR is disabled for this display in the OS, SDR output only', 'warn'));
  else out.push(ln('Display HDR', 'on', 'ok'));
  if (frames.some((f) => f.overlays.length)) {
    out.push(ln('Extended tone mapping', tone ? 'available' : 'unavailable', tone ? 'ok' : 'warn'));
    if (!hdrAvail) out.push(ln('HDR output', 'inactive (SDR clamp)', 'warn'));
    else out.push(ln('HDR output', hdrRuns ? 'active' : 'off (HDR switched off)', hdrRuns ? 'ok' : 'warn'));
  }

  const siteOff = frames.some((f) => f.siteDisabled);
  const enabled = frames.every((f) => f.enabled);
  if (!enabled) out.push(ln('State', 'disabled', 'warn'));
  else if (siteOff) out.push(ln('State', 'disabled on this site', 'warn'));

  let count = 0;
  for (const f of frames) {
    for (const o of f.overlays) {
      count += 1;
      const item = [
        ln(`Video ${count}`, `${o.srcW}x${o.srcH} \u2192 ${o.w}x${o.h}`),
        ln('FPS', String(o.fps)),
        ln('State', o.state),
      ];
      if (o.upscaler) item.push(ln('Upscaler', o.upscaler));
      if (o.upscalerNote)
        item.push(ln('Upscaler note', o.upscalerNote.text, o.upscalerNote.severity === 'error' ? 'bad' : 'warn'));
      if (o.sourceHdr)
        item.push(
          ln(
            'Source',
            `native HDR (${(o.sourceTransfer || 'hdr').toUpperCase()}) - overlay bypassed, played natively`,
            'ok',
          ),
        );
      if (o.colorSpace) item.push(ln('Canvas', `${o.colorSpace}, ${o.encoding} output`));
      out.push(item);
    }
  }
  if (count === 0 && enabled && !siteOff) out.push(ln('Videos', 'none processed', 'warn'));

  const seen = new Set<string>();
  for (const f of frames) {
    for (const fail of f.failures) {
      const key = `${fail.src}|${fail.reason}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push([ln('Fallback', fail.reason, 'bad'), ln('Source', fail.src)]);
    }
  }
  return out;
}

/** What the battery settings change, for the Status panel while on battery. */
export function batteryEffect(s: Pick<Settings, 'batteryVsr' | 'batteryHdr'>): string {
  if (!s.batteryVsr && !s.batteryHdr) return 'extension off';
  const parts = [s.batteryVsr ? 'upscaler Low (EASU)' : 'upscaling off'];
  if (!s.batteryHdr) parts.push('HDR off');
  return parts.join(', ');
}

/**
 * The Power lines of the Status panel: what is used and which detector decided it, a warning line when nothing detected it, and what the
 * battery settings change while they apply.
 */
export function powerLines(p: PagePower, s: Settings): StatusLine[] {
  const { text, used } = describePagePower(p);
  const out = used ? [ln('Power', text), ln('Power used', used, 'warn')] : [ln('Power', text)];
  if (onBattery(p.state))
    out.push(ln('On battery', batteryEffect(s), s.batteryVsr || s.batteryHdr ? undefined : 'warn'));
  return out;
}
