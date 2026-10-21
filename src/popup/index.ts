// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import {
  SETTINGS_KEY, displayLabel, getValue as getV, deleteProfile, isProfileActive, listProfiles, mergeSettings,
  POWER_SOURCES, resetToDefaults, setProfileEnabled, setSiteDisabled, setValue as setV,
} from '../shared/settings';
import { detectPlatform } from '../shared/platform';
import { PEAK_PRESETS, autoPeak, matchingPreset, paperWhiteHint, windowsSdrHint } from '../shared/presets';
import { powerOfAc, resolvePower } from '../shared/power';
import type { PagePower, PowerState } from '../shared/power';
import { REMEMBERED_DISPLAYS_KEY, matchCompanionDisplay, parseRememberedDisplays } from '../shared/companion';
import type { CompanionDisplay, CompanionState, CompanionStatus } from '../shared/companion';
import type { DisplayRef, ProfileKey, RuntimeMessage, Settings, StatusFrame } from '../shared/types';
import { SLIDERS, describePagePower, line, renderStatus } from './status';
import type { SliderKey } from './status';

const CHECKS = ['enabled', 'hdr', 'vsr'] as const;
const ENCODINGS = ['auto', 'srgb', 'linear'];
const PRESETS = ['auto', 'low', 'lite', 'medium', 'high', 'max'];
const PRESET_NOTES: Record<string, string> = {
  auto: 'Chooses for you, by how much picture quality each extra watt buys. Small upscales get Lite, small or slow videos get Medium or High when plugged in, and big or fast ones fall back to plain EASU (Low). On battery, or when the power state is unknown, it never goes above Lite. Never Max.',
  low: 'Plain EASU upscaling: fastest, and best left on for clean, sharp footage you do not need to enhance.',
  lite: 'A tiny one-pass network that replaces EASU itself (no extra passes). Roughly a quarter of Medium\'s extra GPU power and a bit less sharp; best at modest upscales of about 1.3x to 1.6x, where the bigger networks gain little more.',
  medium: 'A very small neural network. Light on the GPU and the battery; helps most on text, screen content and news at modest upscales.',
  high: 'About three times the work of Medium: a clear step up on text, screen content and clean footage.',
  max: 'The largest network (ArtCNN, the sharpening version). Best quality on text, screen content and modest upscales, but the heaviest: it may stutter on weaker GPUs.',
};
const POWER_NOTES: Record<string, string> = {
  auto: 'Detected for you: from the companion app if it is connected, otherwise from the browser. On battery, the Auto upscaler goes no higher than Lite.',
  plugged: 'Always treated as plugged in, so the Auto upscaler may use Medium or High.',
  battery: 'Always treated as on battery, so the Auto upscaler goes no higher than Lite.',
};
const SLIDER_IDS = Object.keys(SLIDERS) as SliderKey[];

function $(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} not found`);
  return el;
}
// The popup markup guarantees these ids are <input> / <select> elements.
const input = (id: string): HTMLInputElement => $(id) as HTMLInputElement;
const select = (id: string): HTMLSelectElement => $(id) as HTMLSelectElement;

let settings: Settings = mergeSettings(null);
let activeTab: chrome.tabs.Tab | null = null;
let host = '';
let hasDisplayAccess = false; // optional 'system.display' permission granted
/** The optional companion-app link as the popup sees it. */
const companion = {
  access: false, // optional 'nativeMessaging' permission granted
  status: 'off' as CompanionStatus,
  state: null as CompanionState | null,
  detail: '', // why it is not connected, when known
  /** The displays of the app's previous report, used by Auto until a live one arrives. */
  remembered: [] as CompanionDisplay[],
  /** Whether this build can offer the link at all (the Firefox build has no nativeMessaging permission to request). */
  offered: (chrome.runtime.getManifest().optional_permissions as string[] | undefined)?.includes('nativeMessaging') ?? false,
};
let pagePower: PagePower | null = null; // what the page itself uses (its Battery API differs from the popup's on http pages)
let batteryPower: PowerState = 'unknown'; // the popup's own Battery API answer (missing in Brave and Firefox)
let display: DisplayRef | null = null; // { id, name } of the monitor the popup's window is on, or null

const getValue = <K extends keyof Settings>(key: K): Settings[K] => getV(settings, display, key);
/** Peak and SDR white from the companion app while 'Auto' is chosen and the monitor reports HDR, else null. */
function autoValues(): { peakNits: number; paperWhite: number } | null {
  if (!getValue('peakAuto')) return null;
  const hint = display ? { name: display.name, isPrimary: display.isPrimary ?? false } : null;
  return autoPeak(matchCompanionDisplay(companion.state?.displays ?? companion.remembered, hint));
}
/** What the shader will use: the companion's numbers under Auto, otherwise the stored ones. */
const effective = (key: 'peakNits' | 'paperWhite'): number => autoValues()?.[key] ?? getValue(key);
const setValue = (key: ProfileKey | 'enabled', v: unknown): void => setV(settings, display, key, v);
const profileActive = (): boolean => isProfileActive(settings, display);

// --- persistence ---------------------------------------------------------------
// chrome.storage.local (not sync): sync allows only 120 writes/minute, which live
// slider dragging exceeds within seconds and then silently drops the final value.

const THROTTLE_MS = 80;
/** How long the first draw waits for the companion's answer, so a stalled background does not hold the popup up. */
const COMPANION_FIRST_ANSWER_MS = 400;
let lastWrite = 0;
let trailingTimer: ReturnType<typeof setTimeout> | undefined;

function writeNow(): void {
  lastWrite = Date.now();
  chrome.storage.local.set({ [SETTINGS_KEY]: settings }, () => {
    const err = chrome.runtime.lastError;
    $('saveMsg').textContent = err ? `Could not save: ${err.message}` : '';
  });
}

function scheduleSave(): void {
  clearTimeout(trailingTimer);
  const wait = THROTTLE_MS - (Date.now() - lastWrite);
  if (wait <= 0) writeNow();
  else trailingTimer = setTimeout(writeNow, wait);
}

function flushSave(): void {
  clearTimeout(trailingTimer);
  writeNow();
}

// --- UI binding -----------------------------------------------------------------

function paperWhiteText(): string {
  return paperWhiteHint(effective('paperWhite'), effective('peakNits'), getValue('shadowGamma'));
}

/** The Battery API is missing in Brave and Firefox; without it (and the companion app) Auto-detect cannot tell. */
function powerNote(): string {
  const base = POWER_NOTES[settings.powerSource] ?? '';
  if (settings.powerSource !== 'auto') return base;
  const hasApi = typeof (navigator as Navigator & { getBattery?: unknown }).getBattery === 'function';
  return hasApi || companion.state ? base : 'This browser has no battery information and the companion app is not connected, so the power state is treated as on battery (the Auto upscaler goes no higher than Lite). Pick Plugged in, or connect the companion app.';
}

const COMPANION_TEXT: Record<CompanionStatus, string> = {
  off: 'off',
  connecting: 'connecting...',
  connected: 'connected',
  missing: 'not installed',
};

/** Hides the companion-app controls in a build that cannot offer the link. */
function hideUnofferedCompanion(): void {
  if (companion.offered) return;
  document.querySelectorAll<HTMLElement>('[data-companion]').forEach((el) => { el.hidden = true; });
}

function refreshCompanion(): void {
  $('companionStatus').textContent = COMPANION_TEXT[companion.access ? companion.status : 'off'];
  $('companionBtn').textContent = companion.access ? 'Disconnect' : 'Connect';
  // Why it is not connected: the browser's own error, or what the background found (it is not asked when the permission is missing).
  // The app only talks to extension IDs it was registered for, and an unpacked build's ID depends on where it was loaded from.
  const idNote = companion.status === 'missing' ? ` (This extension's ID is ${chrome.runtime.id}; the app must allow it: uhdr-native --register ${chrome.runtime.id})` : '';
  $('companionDetail').textContent = !companion.access ? '' : companion.status === 'connected' ? '' : `${companion.detail}${idNote}`.trim();
}

/** The Power lines of the Status panel: the page's own view when there is one, otherwise what the popup can tell. */
function refreshPowerStatus(): void {
  const root = $('powerStatus');
  root.replaceChildren();
  const power = pagePower ?? resolvePower(settings.powerSource, powerOfAc(companion.state ? companion.state.ac : null), batteryPower);
  const { text, used } = describePagePower(power);
  line(root, 'Power', text);
  if (used) line(root, 'Power used', used, 'warn');
}

/** The note under the peak preset: where Auto's numbers come from, or why it uses the sliders. */
function peakNoteText(): string {
  if (!getValue('peakAuto')) return '';
  if (!autoValues()) return 'Auto: no data from the companion app for this monitor (not connected, or the monitor is not in HDR mode), so the values below are used.';
  if (!companion.state) return 'Auto: using the companion app\'s last report until it connects.';
  return 'Auto: peak brightness and SDR white come from the companion app for this monitor (its fixed panel peak and the Windows SDR white level).';
}

function refreshUi(): void {
  refreshCompanion();
  for (const id of CHECKS) input(id).checked = !!getValue(id);
  for (const id of SLIDER_IDS) {
    const v = id === 'peakNits' || id === 'paperWhite' ? effective(id) : getValue(id);
    input(id).value = String(v);
    $(`${id}Val`).textContent = SLIDERS[id](v);
  }
  const auto = !!getValue('peakAuto');
  input('peakNits').disabled = auto;
  input('paperWhite').disabled = auto;
  const enc = getValue('encoding');
  select('encoding').value = ENCODINGS.includes(enc) ? enc : 'auto';
  const preset = getValue('preset');
  select('preset').value = PRESETS.includes(preset) ? preset : 'auto';
  $('presetNote').textContent = PRESET_NOTES[select('preset').value] ?? '';
  refreshPowerStatus();
  select('powerSource').value = settings.powerSource;
  $('powerNote').textContent = powerNote();
  $('paperWhiteHint').textContent = paperWhiteText();
  $('paperWhiteWin').textContent = windowsSdrHint(effective('paperWhite'));
  const pi = matchingPreset(effective('peakNits'), effective('paperWhite'));
  select('peakPreset').value = auto ? 'auto' : pi >= 0 ? String(PEAK_PRESETS[pi]![0]) : 'custom';
  $('peakNote').textContent = peakNoteText();
  $('monitorName').textContent = display ? displayLabel(display) : (hasDisplayAccess ? 'unknown' : 'needs display access');
  // Without the permission the box stays clickable: ticking it asks for access.
  input('profileOn').disabled = !display && hasDisplayAccess;
  input('profileOn').checked = profileActive();
  $('profileId').textContent = display ? String(display.id) : '-';
  renderProfiles();
  input('siteOff').checked = !!host && settings.disabledSites.includes(host);
  input('siteOff').disabled = !host;
  $('siteLabel').textContent = host ? `Disable on ${host}` : 'Disable on this site';
  $('hdrSection').classList.toggle('disabled', !settings.enabled);
  $('vsrSection').classList.toggle('disabled', !settings.enabled);
  $('hdrSection').classList.toggle('off', !getValue('hdr'));
  $('vsrSection').classList.toggle('off', !getValue('vsr'));
}

function renderProfiles(): void {
  const list = $('profileList');
  const profiles = listProfiles(settings);
  $('profileCount').textContent = String(profiles.length);
  list.replaceChildren();
  if (!profiles.length) {
    const p = document.createElement('p');
    p.className = 'hint';
    p.textContent = 'No saved profiles.';
    list.append(p);
    return;
  }
  for (const [id, prof] of profiles) {
    const row = document.createElement('div');
    row.className = 'row';
    const label = document.createElement('span');
    label.className = 'pname';
    const current = display && String(display.id) === id ? ' (this monitor)' : '';
    label.textContent = `${prof.name || 'Display'} [${id}]${prof.enabled ? '' : ' - off'}${current}`;
    label.title = label.textContent;
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'del';
    del.textContent = '\u2715';
    del.title = 'Delete this profile';
    del.setAttribute('aria-label', 'Delete this profile');
    del.addEventListener('click', () => {
      deleteProfile(settings, id);
      refreshUi();
      flushSave();
    });
    row.append(label, del);
    list.append(row);
  }
}

function bind(): void {
  for (const id of CHECKS) {
    input(id).addEventListener('change', () => {
      setValue(id, input(id).checked);
      refreshUi();
      flushSave();
    });
  }

  for (const id of SLIDER_IDS) {
    const el = input(id);
    el.addEventListener('input', () => {
      const v = Number(el.value);
      setValue(id, v);
      $(`${id}Val`).textContent = SLIDERS[id](v);
      $('paperWhiteHint').textContent = paperWhiteText();
      $('paperWhiteWin').textContent = windowsSdrHint(getValue('paperWhite'));
      const mp = matchingPreset(getValue('peakNits'), getValue('paperWhite'));
      select('peakPreset').value = mp >= 0 ? String(PEAK_PRESETS[mp]![0]) : 'custom';
      scheduleSave();
    });
    el.addEventListener('change', flushSave);
  }

  select('encoding').addEventListener('change', () => {
    setValue('encoding', select('encoding').value);
    flushSave();
  });

  select('peakPreset').addEventListener('change', () => {
    setValue('peakAuto', select('peakPreset').value === 'auto');
    const row = PEAK_PRESETS.find((r) => String(r[0]) === select('peakPreset').value);
    if (row) {
      setValue('peakNits', row[0]);
      setValue('paperWhite', row[1]);
    }
    refreshUi();
    flushSave();
  });

  $('companionBtn').addEventListener('click', () => {
    // chrome.permissions.request needs the click's user gesture, so it must be the first call here.
    const perm: chrome.permissions.Permissions = { permissions: ['nativeMessaging'] };
    const done = (has: boolean) => {
      companion.access = has;
      if (!has) {
        // Disconnect forgets what the app reported; Auto falls back to the sliders.
        companion.remembered = [];
        companion.state = null;
      }
      refreshUi();
      void pollCompanion();
    };
    if (companion.access) chrome.permissions.remove(perm).then(() => done(false), () => done(true));
    else chrome.permissions.request(perm).then(done, () => done(false));
  });

  select('powerSource').addEventListener('change', () => {
    const v = select('powerSource').value;
    settings.powerSource = POWER_SOURCES.find((p) => p === v) ?? 'auto'; // global, never per monitor
    refreshUi();
    flushSave();
  });

  select('preset').addEventListener('change', () => {
    setValue('preset', select('preset').value);
    refreshUi();
    flushSave();
  });

  input('profileOn').addEventListener('change', () => {
    if (!display) {
      // chrome.permissions.request needs the click's user gesture, so it must be the first call here.
      if (!hasDisplayAccess && input('profileOn').checked) void requestDisplayAccess();
      else input('profileOn').checked = false;
      return;
    }
    setProfileEnabled(settings, display, input('profileOn').checked);
    refreshUi();
    flushSave();
  });

  input('siteOff').addEventListener('change', () => {
    if (!host) return;
    setSiteDisabled(settings, host, input('siteOff').checked);
    flushSave();
  });

  $('reset').addEventListener('click', () => {
    settings = resetToDefaults(settings, display);
    refreshUi();
    flushSave();
  });
}

// --- status panel ---------------------------------------------------------------

async function pollStatus(): Promise<void> {
  if (!activeTab || activeTab.id === undefined) {
    renderStatus([], $('status'));
    pagePower = null;
    refreshPowerStatus();
    return;
  }
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId: activeTab.id, allFrames: true },
      func: () => (globalThis.__uhdrStatus ? globalThis.__uhdrStatus() : null),
    });
    const frames = results.map((r) => r.result).filter((r): r is StatusFrame => !!r);
    renderStatus(frames, $('status'));
    pagePower = frames[0]?.power ?? null; // the top frame comes first
  } catch (_) {
    const root = $('status');
    root.replaceChildren();
    line(root, 'Page', 'cannot be inspected (restricted page)', 'warn');
    pagePower = null;
  }
  refreshPowerStatus();
}

// --- display detection ------------------------------------------------------------

function queryDisplay(windowId: number | undefined): Promise<DisplayRef | null> {
  return new Promise((resolve) => {
    try {
      const msg: RuntimeMessage = { type: 'uhdr-get-display', ...(windowId !== undefined ? { windowId } : {}) };
      chrome.runtime.sendMessage(msg, (res: { display?: { id: string | number; name?: string; isPrimary?: boolean } | null } | undefined) => {
        void chrome.runtime.lastError; // no background worker / permission denied
        const d = res && res.display;
        if (!d) return resolve(null);
        resolve({ id: d.id, name: d.name || '', ...(d.isPrimary ? { detail: 'primary', isPrimary: true } : {}) });
      });
    } catch (_) {
      resolve(null);
    }
  });
}

async function updateDisplay(): Promise<void> {
  let next: DisplayRef | null = null;
  try {
    const win = await chrome.windows.getCurrent();
    next = await queryDisplay(win.id);
  } catch (_) {
    next = null;
  }
  // Keep the last known monitor on a transient lookup failure so edits don't silently
  // switch from the monitor profile to the global settings mid-session.
  if (!next && display) return;
  const changed = (next ? String(next.id) : null) !== (display ? String(display.id) : null)
    || (next && display && (next.name !== display.name || next.detail !== display.detail || next.isPrimary !== display.isPrimary));
  display = next;
  if (changed) refreshUi();
}

async function pollCompanion(): Promise<void> {
  try {
    const res = await chrome.runtime.sendMessage({ type: 'uhdr-get-companion' } satisfies RuntimeMessage);
    if (res && res.type === 'uhdr-companion') {
      if (res.state) companion.remembered = res.state.displays; // the latest report is the one to fall back to
      const detail = res.detail ?? '';
      const changed = JSON.stringify(res.state) !== JSON.stringify(companion.state) || res.status !== companion.status || detail !== companion.detail;
      companion.status = res.status;
      companion.state = res.state;
      companion.detail = detail;
      if (changed) refreshUi();
    }
  } catch (_) { /* no background */ }
}

async function requestDisplayAccess(): Promise<void> {
  let granted = false;
  try {
    granted = await chrome.permissions.request({ permissions: ['system.display'] });
  } catch (_) { /* ignore */ }
  hasDisplayAccess = granted;
  if (granted) {
    await updateDisplay();
    if (display) {
      setProfileEnabled(settings, display, true);
      flushSave();
    }
  }
  refreshUi();
}

// --- init -----------------------------------------------------------------------

/** Shows only the help text for the current platform (elements marked data-os). */
function showPlatformHelp(): void {
  const platform = detectPlatform();
  document.querySelectorAll<HTMLElement>('[data-os]').forEach((el) => {
    el.hidden = el.dataset.os !== platform;
  });
}

/** Settings / About tabs. */
function bindTabs(): void {
  const names = ['Settings', 'About'] as const;
  const show = (name: (typeof names)[number]): void => {
    for (const n of names) {
      $(`tabBtn${n}`).setAttribute('aria-selected', String(n === name));
      $(`tab${n}`).hidden = n !== name;
    }
  };
  for (const n of names) $(`tabBtn${n}`).addEventListener('click', () => show(n));
  try {
    $('aboutVersion').textContent = `v${chrome.runtime.getManifest().version}`;
  } catch (_) { /* not an extension page */ }
}

/** Follows the browser's Battery API where it exists, so the Power row can show what the browser detects. */
function watchBrowserBattery(): void {
  const nav = navigator as Navigator & {
    getBattery?: () => Promise<{ charging: boolean; addEventListener(type: 'chargingchange', cb: () => void): void }>;
  };
  if (typeof nav.getBattery !== 'function') return;
  nav.getBattery().then((b) => {
    const update = () => {
      batteryPower = b.charging ? 'plugged' : 'battery';
      refreshUi();
    };
    b.addEventListener('chargingchange', update);
    update();
  }, () => { /* stays not detected */ });
}

async function init(): Promise<void> {
  bindTabs();
  showPlatformHelp();
  hideUnofferedCompanion();
  const stored = await chrome.storage.local.get([SETTINGS_KEY, REMEMBERED_DISPLAYS_KEY]);
  settings = mergeSettings(stored[SETTINGS_KEY]);
  companion.remembered = parseRememberedDisplays(stored[REMEMBERED_DISPLAYS_KEY]);

  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  activeTab = tabs[0] || null;
  try {
    const url = activeTab && activeTab.url ? new URL(activeTab.url) : null;
    host = url && /^https?:$/.test(url.protocol) ? url.hostname : '';
  } catch (_) {
    host = '';
  }

  try {
    hasDisplayAccess = await chrome.permissions.contains({ permissions: ['system.display'] });
  } catch (_) {
    hasDisplayAccess = false;
  }
  watchBrowserBattery();
  try {
    companion.access = await chrome.permissions.contains({ permissions: ['nativeMessaging'] });
  } catch (_) {
    companion.access = false;
  }
  // The companion's numbers decide what Auto shows, so have them before the first draw (a stalled background must not hold the popup up).
  if (companion.access) await Promise.race([pollCompanion(), new Promise((r) => setTimeout(r, COMPANION_FIRST_ANSWER_MS))]);
  await updateDisplay();

  bind();
  refreshUi();
  void pollStatus();
  setInterval(() => {
    void pollStatus();
    void updateDisplay();
    void pollCompanion();
  }, 1000);
}

void init();
