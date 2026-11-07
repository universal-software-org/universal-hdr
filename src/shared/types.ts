// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Types shared by the content script (producer), popup (consumer) and background worker.
import type { Badge } from './badge';
import type { CompanionState, CompanionStatus } from './companion';
import type { PagePower, PowerSource } from './power';
import type { ProfileKey } from './settings';

export type Encoding = 'auto' | 'srgb' | 'linear';
/** Upscaling quality: 'auto' picks from the upscale factor, the video's pixel rate and the power state; 'low' is plain EASU, 'lite' is the one-pass MicroSR kernel predictor in place of EASU, 'medium' / 'high' / 'max' run a neural net. */
export type Preset = 'auto' | 'low' | 'lite' | 'medium' | 'high' | 'max';

export interface Settings {
  enabled: boolean;
  hdr: boolean;
  vsr: boolean;
  paperWhite: number;
  peakNits: number;
  /** Take peak and SDR white from the companion app (when connected and the monitor shows HDR) instead of peakNits / paperWhite. */
  peakAuto: boolean;
  hdrStrength: number;
  saturation: number;
  blackFloor: number;
  shadowGamma: number;
  sharpness: number;
  adaptive: number;
  cleanup: number;
  encoding: Encoding;
  preset: Preset;
  powerSource: PowerSource;
  /** On battery (or when the power state is unknown): which parts still run. Global, never per monitor. */
  batteryVsr: boolean;
  batteryHdr: boolean;
  batteryEnabled: boolean;
  disabledSites: string[];
  profiles: Record<string, Profile>;
}

/** A setting a display profile can override: the ones marked `profile` in SETTING_DEFS (settings.ts). */
export type { ProfileKey };

export type ProfileValues = Partial<Pick<Settings, ProfileKey>>;

export interface Profile {
  name: string;
  enabled: boolean;
  values: ProfileValues;
}

/** Display as seen by the popup / content script (id is a string in content, number in background). */
export interface DisplayRef {
  id: string | number;
  name: string;
  /** Extra text that tells monitors apart in the UI, e.g. 'primary'. Not persisted. */
  detail?: string;
  /** Whether it is the OS's primary monitor (used to match the companion app's entry). Not persisted. */
  isPrimary?: boolean;
}

/** Display as resolved by the background worker. */
export interface ResolvedDisplay {
  id: string;
  name: string;
  isPrimary: boolean;
  bounds: { left: number; top: number; width: number; height: number };
}

export type RuntimeMessage =
  | { type: 'uhdr-get-companion' }
  | { type: 'uhdr-companion'; state: CompanionState | null; status: CompanionStatus; detail?: string }
  | { type: 'uhdr-get-display'; windowId?: number }
  | { type: 'uhdr-display'; display: ResolvedDisplay | DisplayRef | null }
  | { type: 'uhdr-badge'; badge: Badge | null }
  /** From a frame setting up its GPU: the shaders and weights, which are kept out of the content script (src/content/assets.ts). */
  | { type: 'uhdr-get-assets' }
  /** From a (re)started background worker: its badge map is empty, so every frame reports its badge again. */
  | { type: 'uhdr-report-badge' };

/** What the background answers to each request; the other messages get no answer. */
export interface RuntimeReplies {
  'uhdr-get-companion': Extract<RuntimeMessage, { type: 'uhdr-companion' }>;
  /** `topHost` is the host name of the sender tab's page ('' for the popup), for a frame that cannot read its ancestors' origins. */
  'uhdr-get-display': { display: ResolvedDisplay | null; topHost: string };
  /** The WGSL source, and the base64 weight blob of every network by model id. */
  'uhdr-get-assets': { wgsl: string; weights: Readonly<Record<string, string>> };
}

export interface GpuInfo {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
}

/** Per-video status line data (content Overlay.status() -> popup). */
/** Why the AI upscaler is not running, and how the popup shows it: an `error` when the AI build failed, otherwise a `warn`. */
export interface UpscalerNote {
  text: string;
  severity: 'error' | 'warn';
}

export interface OverlayStatus {
  w: number;
  h: number;
  srcW: number;
  srcH: number;
  fps: number;
  state: string;
  hdrAvailable: boolean;
  toneMapping: boolean;
  sourceHdr: boolean;
  sourceTransfer: string | null;
  colorSpace: string;
  encoding: string;
  upscaler: string;
  /** The tier that is running now (plain EASU = 'low'), for the toolbar badge. */
  tier: string;
  /** The HDR and Super Resolution switches (the toolbar badge shows them). */
  hdrOn: boolean;
  vsrOn: boolean;
  /** Why the selected upscaler is not the one running (AI pipeline build failed / video not upscaled enough), else null. */
  upscalerNote: UpscalerNote | null;
  adaptive: number;
  cleanup: number;
  /** Output pixels at PROBE_POINTS (RGBA), only when the page opted in (src/content/probe.ts); null until the first read-back. */
  probe?: [number, number, number, number][] | null;
}

export interface FailureEntry {
  src: string;
  reason: string;
}

/** Per-frame status returned by globalThis.__uhdrStatus() (content -> popup). */
export interface StatusFrame {
  frame: string;
  supported: boolean;
  secureContext: boolean;
  platform: string;
  enabled: boolean;
  display: DisplayRef | null;
  profileActive: boolean;
  siteDisabled: boolean;
  gpu: GpuInfo | null;
  gpuError: string | null;
  hdrAvailable: boolean;
  displayHdr: boolean;
  /** The power state this page uses; the popup's own view can differ (the Battery API is missing on http pages). */
  power: PagePower;
  overlays: OverlayStatus[];
  failures: FailureEntry[];
}
