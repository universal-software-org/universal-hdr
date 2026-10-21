// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { parsePlatform, platformNote } from '../shared/platform';
import type { PagePower, StatusFrame } from '../shared/types';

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
  cleanup: percent,
} as const;

export type SliderKey = keyof typeof SLIDERS;

/** The Power lines for a page's own view (see PagePower): what it uses and where it comes from, and what happens when nothing is detected. */
export function describePagePower(p: PagePower): { text: string; used: string | null } {
  if (p.state === 'unknown') return { text: 'not detected', used: 'treated as on battery (nothing detected)' };
  return { text: `${p.state === 'plugged' ? 'plugged in' : 'on battery'} (${p.source})`, used: null };
}

/** What Auto goes by when it differs from what was detected (your own choice, or nothing detected); null when they agree. */
export function describeUsedPower(source: 'auto' | 'plugged' | 'battery', app: boolean | null, web: boolean | null): string | null {
  if (source === 'plugged') return app === true || (app === null && web === true) ? null : 'plugged in (your setting)';
  if (source === 'battery') return app === false || (app === null && web === false) ? null : 'on battery (your setting)';
  return app === null && web === null ? 'treated as on battery (nothing detected)' : null;
}

/** What the machine reports about its power, for the popup's Power row: the companion app wins over the Battery API (null = no answer). */
export function describeDetectedPower(app: boolean | null, web: boolean | null): string {
  const word = (ac: boolean) => (ac ? 'plugged in' : 'on battery');
  if (app !== null) return `${word(app)} (companion app)`;
  if (web !== null) return `${word(web)} (browser)`;
  return 'not detected';
}

export function line(parent: Element, key: string, value: string, cls?: string): HTMLElement {
  const doc = parent.ownerDocument;
  const d = doc.createElement('div');
  d.className = 'status-line';
  const k = doc.createElement('span');
  k.className = 'k';
  k.textContent = `${key}: `;
  const v = doc.createElement('span');
  if (cls) v.className = cls;
  v.textContent = value;
  d.append(k, v);
  parent.appendChild(d);
  return d;
}

export function renderStatus(frames: StatusFrame[], root: HTMLElement): void {
  const doc = root.ownerDocument;
  root.replaceChildren();

  const [firstFrame] = frames;
  if (!firstFrame) {
    line(root, 'Page', 'extension not active on this page', 'warn');
    return;
  }

  const first = frames.find((f) => f.gpu) || firstFrame;
  const unsupported = frames.every((f) => !f.supported);
  if (unsupported) {
    line(root, 'WebGPU', firstFrame.gpuError || 'not available', 'bad');
    return;
  }

  const gpu = first.gpu;
  if (gpu) {
    const name = [gpu.vendor, gpu.architecture || gpu.device, gpu.description].filter(Boolean).join(' / ');
    line(root, 'GPU', name || 'WebGPU active (adapter details hidden by the browser)');
  } else {
    line(root, 'GPU', 'not initialised yet (no video eligible)', 'warn');
  }

  const displayHdr = frames.some((f) => f.displayHdr);
  const tone = frames.some((f) => f.overlays.some((o) => o.toneMapping));
  const hdrAvail = frames.some((f) => f.hdrAvailable && f.overlays.length);
  const platform = parsePlatform(first.platform);
  const note = platformNote(platform);
  line(root, 'Platform', note ? `${platform} - ${note}` : platform, note ? 'warn' : undefined);
  if (!displayHdr) line(root, 'Display HDR', 'off - HDR is disabled for this display in the OS, SDR output only', 'warn');
  else line(root, 'Display HDR', 'on', 'ok');
  if (frames.some((f) => f.overlays.length)) {
    line(root, 'Extended tone mapping', tone ? 'available' : 'unavailable', tone ? 'ok' : 'warn');
    line(root, 'HDR output', hdrAvail ? 'active' : 'inactive (SDR clamp)', hdrAvail ? 'ok' : 'warn');
  }

  const siteOff = frames.some((f) => f.siteDisabled);
  const enabled = frames.every((f) => f.enabled);
  if (!enabled) line(root, 'State', 'disabled', 'warn');
  else if (siteOff) line(root, 'State', 'disabled on this site', 'warn');

  let count = 0;
  for (const f of frames) {
    for (const o of f.overlays) {
      count += 1;
      const item = doc.createElement('div');
      item.className = 'overlay-item';
      line(item, `Video ${count}`, `${o.srcW}x${o.srcH} \u2192 ${o.w}x${o.h}`);
      line(item, 'FPS', String(o.fps));
      line(item, 'State', o.state);
      if (o.upscaler) line(item, 'Upscaler', o.upscaler);
      if (o.upscalerNote) line(item, 'Upscaler note', o.upscalerNote, o.upscalerNote.startsWith('AI unavailable') ? 'bad' : 'warn');
      if (o.sourceHdr) line(item, 'Source', `native HDR (${(o.sourceTransfer || 'hdr').toUpperCase()}) - overlay bypassed, played natively`, 'ok');
      if (o.colorSpace) line(item, 'Canvas', `${o.colorSpace}, ${o.encoding} output`);
      root.appendChild(item);
    }
  }
  if (count === 0 && enabled && !siteOff) line(root, 'Videos', 'none processed', 'warn');

  const seen = new Set<string>();
  for (const f of frames) {
    for (const fail of f.failures) {
      const key = `${fail.src}|${fail.reason}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const item = doc.createElement('div');
      item.className = 'overlay-item';
      line(item, 'Fallback', fail.reason, 'bad');
      line(item, 'Source', fail.src);
      root.appendChild(item);
    }
  }
}
