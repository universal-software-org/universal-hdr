// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The popup's state and its browser side: stored settings, the active tab and its status, the monitor, the companion app and the power
// state. It computes a `PopupModel` for the markup in view.tsx.
import { useEffect, useReducer, useRef, useState } from 'preact/hooks';
import {
  SETTINGS_KEY,
  displayLabel,
  getValue as getV,
  deleteProfile,
  isProfileActive,
  listProfiles,
  mergeSettings,
  ENCODINGS,
  POWER_SOURCES,
  PRESETS,
  resetToDefaults,
  setProfileEnabled,
  setSiteDisabled,
  setValue as setV,
} from '../shared/settings';
import { detectPlatform } from '../shared/platform';
import { PEAK_PRESETS, autoPeak, matchingPreset, paperWhiteHint, windowsSdrHint } from '../shared/presets';
import { followBattery, hasBatteryApi, onBattery, powerOfAc, resolvePower } from '../shared/power';
import type { PagePower, PowerState } from '../shared/power';
import { REMEMBERED_DISPLAYS_KEY, matchCompanionDisplay, parseRememberedDisplays } from '../shared/companion';
import type { CompanionDisplay, CompanionState, CompanionStatus } from '../shared/companion';
import type { DisplayRef, ProfileKey, RuntimeMessage, RuntimeReplies, Settings, StatusFrame } from '../shared/types';
import { SLIDERS, powerLines, statusBlocks } from './status';
import type { SliderKey, StatusBlock } from './status';
import { ASSUME_SUPPORTED, probeSupport } from './support';
import type { BrowserSupport } from './support';
import { PopupView } from './view';
import type { PopupActions, PopupModel, Tab } from './view';

const PRESET_NOTES: Record<string, string> = {
  auto: 'Chooses for each video, by how much picture quality each extra watt buys. Plugged in on a discrete GPU it picks between Low, Lite, Medium and High (never Max). On battery, with unknown power or on an integrated GPU it goes no higher than Lite, and uses plain EASU for big or fast videos. Plain EASU too when the picture is scaled up by 1.3x or less.',
  low: 'Plain EASU upscaling (AMD FSR 1), no AI: the cheapest, and all you need for clean, sharp footage or when the picture is scaled up by 1.3x or less.',
  lite: "A tiny one-pass network (about 600 weights) that replaces EASU and filters colour too. The cheapest AI option at small upscales (about 9% of Max's work at 1.4x), but its cost grows with the square of the scale: from 2x up it costs more than Medium. Adds about 0.7 dB over Low at 1.4x, less at larger scales.",
  medium:
    "A very small network (about 1,500 weights, four passes on the source), around 12% of Max's work whatever the scale. Adds about 0.9 dB over Low at 1.4x and 0.4 dB at 3x. Helps most on text, screen content and news; 0 to 0.4 dB on animation and live action.",
  high: 'About three times the work of Medium (36% of Max) for roughly 0.25 dB more at 1.4x. Worth it mainly for text, screen content and clean footage on a desktop GPU.',
  max: 'The largest network (about 12,000 weights, seven passes): 2.8 times the work of High for roughly 0.15 dB more at 1.4x. Auto never picks it, and it may stutter on weaker GPUs.',
};
const POWER_NOTES: Record<string, string> = {
  auto: 'Detected for you: from the companion app if it is connected, otherwise from the browser. On battery the battery options apply (Run on battery below, and the ones in the HDR and Super Resolution sections).',
  // the same in builds without the companion app (see companionOffered)
  autoNoApp:
    'Detected for you by the browser. On battery the battery options apply (Run on battery below, and the ones in the HDR and Super Resolution sections).',
  plugged: 'Always treated as plugged in: the battery options are not used.',
  battery: 'Always treated as on battery: the battery options apply.',
};
const BATTERY_CHECKS = ['batteryVsr', 'batteryHdr', 'batteryEnabled'] as const;
const COMPANION_TEXT: Record<CompanionStatus, string> = {
  off: 'off',
  connecting: 'connecting...',
  connected: 'connected',
  missing: 'not installed',
};
const SLIDER_IDS = Object.keys(SLIDERS) as SliderKey[];

// chrome.storage.local (not sync): sync allows only 120 writes/minute, which live
// slider dragging exceeds within seconds and then silently drops the final value.
const THROTTLE_MS = 80;
/** How long the first draw waits for the companion's answer, so a stalled background does not hold the popup up. */
const COMPANION_FIRST_ANSWER_MS = 400;
/** How long the first draw waits for the browser-support probe; a slower answer fades the sections in later. */
const SUPPORT_FIRST_ANSWER_MS = 300;

/** The optional companion-app link as the popup sees it. */
interface Companion {
  access: boolean; // optional 'nativeMessaging' permission granted
  status: CompanionStatus;
  state: CompanionState | null;
  detail: string; // why it is not connected, when known
  /** The displays of the app's previous report, used by Auto until a live one arrives. */
  remembered: CompanionDisplay[];
}

/**
 * Whether this build can offer the link at all: only the sideload build declares the nativeMessaging permission (the app is not released
 * yet; the store and Firefox builds have nothing to request).
 */
const companionOffered = (): boolean =>
  chrome.runtime.getManifest().optional_permissions?.includes('nativeMessaging') ?? false;

/** The monitor the popup's window is on, from the background (null: unknown). */
function queryDisplay(windowId: number | undefined): Promise<DisplayRef | null> {
  return new Promise((resolve) => {
    try {
      const msg: RuntimeMessage = { type: 'uhdr-get-display', ...(windowId !== undefined ? { windowId } : {}) };
      chrome.runtime.sendMessage(msg, (res: RuntimeReplies['uhdr-get-display'] | undefined) => {
        void chrome.runtime.lastError; // no background worker / permission denied
        const d = res && res.display;
        if (!d) return resolve(null);
        resolve({ id: d.id, name: d.name || '', ...(d.isPrimary ? { detail: 'primary', isPrimary: true } : {}) });
      });
    } catch {
      resolve(null);
    }
  });
}

/** `next`, or `prev` when it holds the same data: handing a state setter the same value does not draw again. */
export const unlessSame =
  <T,>(next: T) =>
  (prev: T): T =>
    JSON.stringify(prev) === JSON.stringify(next) ? prev : next;

const sameDisplay = (a: DisplayRef | null, b: DisplayRef | null): boolean =>
  (a ? String(a.id) : null) === (b ? String(b.id) : null) &&
  (!a || !b || (a.name === b.name && a.detail === b.detail && a.isPrimary === b.isPrimary));

/** The keys whose values differ between `before` and `after`, with their values in `after`. */
function changedKeys(before: Settings, after: Settings): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(after) as (keyof Settings)[])
    if (JSON.stringify(after[k]) !== JSON.stringify(before[k])) out[k] = after[k];
  return out;
}

/** What the popup knows once storage, the tab and the permissions have been read. */
interface Loaded {
  settings: Settings;
  remembered: CompanionDisplay[];
  tabId: number | null;
  host: string;
  hasDisplayAccess: boolean;
  companionAccess: boolean;
}

async function load(): Promise<Loaded> {
  const stored = await chrome.storage.local.get([SETTINGS_KEY, REMEMBERED_DISPLAYS_KEY]);
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const tab = tabs[0] ?? null;
  let host = '';
  try {
    const url = tab?.url ? new URL(tab.url) : null;
    host = url && /^https?:$/.test(url.protocol) ? url.hostname : '';
  } catch {
    /* not a URL */
  }
  const has = (permission: chrome.runtime.ManifestPermission) =>
    chrome.permissions.contains({ permissions: [permission] }).catch(() => false);
  return {
    settings: mergeSettings(stored[SETTINGS_KEY]),
    remembered: parseRememberedDisplays(stored[REMEMBERED_DISPLAYS_KEY]),
    tabId: tab?.id ?? null,
    host,
    hasDisplayAccess: await has('system.display'),
    companionAccess: await has('nativeMessaging'),
  };
}

export function App() {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  useEffect(() => {
    void load().then(setLoaded);
  }, []);
  return loaded ? <Popup loaded={loaded} /> : null;
}

function Popup({ loaded }: { loaded: Loaded }) {
  const [settings, setSettings] = useState(loaded.settings);
  const [tab, setTab] = useState<Tab>('Settings');
  const [hasDisplayAccess, setHasDisplayAccess] = useState(loaded.hasDisplayAccess);
  const [display, setDisplay] = useState<DisplayRef | null>(null);
  const [companion, setCompanion] = useState<Companion>({
    access: loaded.companionAccess,
    status: 'off',
    state: null,
    detail: '',
    remembered: loaded.remembered,
  });
  const [pagePower, setPagePower] = useState<PagePower | null>(null); // what the page itself uses (its Battery API differs from the popup's on http pages)
  const [batteryPower, setBatteryPower] = useState<PowerState>('unknown'); // the popup's own Battery API answer (missing in Brave and Firefox)
  const [status, setStatus] = useState<StatusBlock[]>([]);
  const [support, setSupport] = useState<BrowserSupport>(ASSUME_SUPPORTED);
  const [saveMsg, setSaveMsg] = useState('');
  const [ready, setReady] = useState(false); // the first draw waits for the monitor and the companion's first answer
  // A checkbox the change handler refused stays as the user left it unless the component draws again.
  const [, redraw] = useReducer((n: number) => n + 1, 0);

  // The latest values for callbacks that outlive a render (timers, permission promises).
  const latest = useRef({ settings, display });
  latest.current = { settings, display };

  // persistence
  // `written`: the settings as last written (or loaded), to tell which keys this popup has changed since.
  const save = useRef({
    last: 0,
    timer: undefined as ReturnType<typeof setTimeout> | undefined,
    written: loaded.settings,
  });
  const writeNow = (): void => {
    save.current.last = Date.now();
    save.current.timer = undefined;
    save.current.written = latest.current.settings;
    chrome.storage.local.set({ [SETTINGS_KEY]: latest.current.settings }, () => {
      const err = chrome.runtime.lastError;
      setSaveMsg(err ? `Could not save: ${err.message}` : '');
    });
  };
  const persist = (throttled: boolean): void => {
    clearTimeout(save.current.timer);
    const wait = THROTTLE_MS - (Date.now() - save.current.last);
    if (!throttled || wait <= 0) writeNow();
    else save.current.timer = setTimeout(writeNow, wait);
  };
  /** Changes a copy of the settings (the shared helpers edit in place), draws it and saves it. */
  const update = (change: (s: Settings) => Settings | void, throttled = false): void => {
    const copy = structuredClone(latest.current.settings);
    const next = change(copy) ?? copy;
    latest.current.settings = next;
    setSettings(next);
    persist(throttled);
  };
  const setValue = (key: ProfileKey | 'enabled', v: unknown): void =>
    update((s) => setV(s, latest.current.display, key, v));

  // browser side
  const updateDisplay = async (): Promise<DisplayRef | null> => {
    let next: DisplayRef | null = null;
    try {
      next = await queryDisplay((await chrome.windows.getCurrent()).id);
    } catch {
      /* no window */
    }
    // Keep the last known monitor on a transient lookup failure so edits don't silently
    // switch from the monitor profile to the global settings mid-session.
    const prev = latest.current.display;
    const now = next ?? prev;
    if (!sameDisplay(now, prev)) {
      latest.current.display = now;
      setDisplay(now);
    }
    return now;
  };

  /** What the background says about the companion app: asked for by `askCompanion`, and sent by the background on every change. */
  const applyCompanion = (res: Extract<RuntimeMessage, { type: 'uhdr-companion' }>): void => {
    const detail = res.detail ?? '';
    setCompanion((c) => {
      const changed =
        JSON.stringify(res.state) !== JSON.stringify(c.state) || res.status !== c.status || detail !== c.detail;
      // The latest report is the one to fall back to.
      return changed
        ? {
            ...c,
            status: res.status,
            state: res.state,
            detail,
            remembered: res.state ? res.state.displays : c.remembered,
          }
        : c;
    });
  };

  const askCompanion = async (): Promise<void> => {
    try {
      const res: RuntimeReplies['uhdr-get-companion'] | undefined = await chrome.runtime.sendMessage({
        type: 'uhdr-get-companion',
      } satisfies RuntimeMessage);
      if (res?.type === 'uhdr-companion') applyCompanion(res);
    } catch {
      /* no background */
    }
  };

  const pollStatus = async (): Promise<void> => {
    if (loaded.tabId === null) {
      setStatus(unlessSame(statusBlocks([])));
      setPagePower(null);
      return;
    }
    try {
      const results = await chrome.scripting.executeScript({
        target: { tabId: loaded.tabId, allFrames: true },
        func: () => (globalThis.__uhdrStatus ? globalThis.__uhdrStatus() : null),
      });
      const frames = results.map((r) => r.result).filter((r): r is StatusFrame => !!r);
      setStatus(unlessSame(statusBlocks(frames)));
      const top = results.find((r) => r.frameId === 0)?.result;
      setPagePower(unlessSame(top?.power ?? null)); // the page's own reading (frames may differ, e.g. a frame without the Battery API)
    } catch {
      setStatus(
        unlessSame<StatusBlock[]>([{ key: 'Page', value: 'cannot be inspected (restricted page)', cls: 'warn' }]),
      );
      setPagePower(null);
    }
  };

  useEffect(() => {
    void followBattery(setBatteryPower);
    // The background sends the companion app's state whenever it changes; it is asked once, at the start.
    const onMessage = (msg: RuntimeMessage | null | undefined): void => {
      if (msg?.type === 'uhdr-companion') applyCompanion(msg);
    };
    chrome.runtime.onMessage.addListener(onMessage);
    // Settings changed elsewhere (another popup, a second window) are taken over. The keys this popup changed and has not written yet are
    // kept on top, so the pending write saves both changes. Our own writes come back here too and are equal.
    const onStorage = (changes: Record<string, chrome.storage.StorageChange>, area: string): void => {
      const change = changes[SETTINGS_KEY];
      if (area !== 'local' || !change) return;
      const outside = mergeSettings(change.newValue);
      const mine = latest.current.settings;
      const written = save.current.written;
      save.current.written = outside;
      const next =
        save.current.timer === undefined ? outside : mergeSettings({ ...outside, ...changedKeys(written, mine) });
      if (JSON.stringify(next) === JSON.stringify(mine)) return;
      latest.current.settings = next;
      setSettings(next);
    };
    chrome.storage.onChanged.addListener(onStorage);
    let timer: ReturnType<typeof setInterval> | undefined;
    let unmounted = false;
    void (async () => {
      const probed = probeSupport().then(
        (s) => {
          if (!unmounted) setSupport(unlessSame(s));
        },
        () => undefined, // unknown: keep assuming it works, the Status section reports what fails
      );
      // The companion's numbers decide what Auto shows, so have them before the first draw (a stalled background must not hold the popup up).
      if (loaded.companionAccess)
        await Promise.race([askCompanion(), new Promise((r) => setTimeout(r, COMPANION_FIRST_ANSWER_MS))]);
      await Promise.all([
        updateDisplay(),
        Promise.race([probed, new Promise((r) => setTimeout(r, SUPPORT_FIRST_ANSWER_MS))]),
      ]);
      if (unmounted) return;
      setReady(true);
      void pollStatus();
      // The page status and the monitor are not sent: read them every second.
      timer = setInterval(() => {
        void pollStatus();
        void updateDisplay();
      }, 1000);
    })();
    return () => {
      unmounted = true;
      clearInterval(timer);
      chrome.runtime.onMessage.removeListener(onMessage);
      chrome.storage.onChanged.removeListener(onStorage);
    };
    // Runs once on mount; the callbacks read the latest state through refs.
    // oxlint-disable-next-line react/exhaustive-deps
  }, []);

  const requestDisplayAccess = async (): Promise<void> => {
    let granted = false;
    try {
      granted = await chrome.permissions.request({ permissions: ['system.display'] });
    } catch {
      /* ignore */
    }
    setHasDisplayAccess(granted);
    if (!granted) return;
    const d = await updateDisplay();
    if (d) update((s) => setProfileEnabled(s, d, true));
  };

  // what is shown
  const getValue = <K extends keyof Settings>(key: K): Settings[K] => getV(settings, display, key);
  /** Peak and SDR white from the companion app while 'Auto' is chosen and the monitor reports HDR, else null. */
  const autoValues = (): { peakNits: number; paperWhite: number } | null => {
    if (!getValue('peakAuto')) return null;
    const hint = display ? { name: display.name, isPrimary: display.isPrimary ?? false } : null;
    return autoPeak(matchCompanionDisplay(companion.state?.displays ?? companion.remembered, hint));
  };
  /** What the shader will use: the companion's numbers under Auto, otherwise the stored ones. */
  const effective = (key: 'peakNits' | 'paperWhite'): number => autoValues()?.[key] ?? getValue(key);

  /** The Battery API is missing in Brave and Firefox; without it (and the companion app) Auto-detect cannot tell. */
  const powerNote = (): string => {
    const app = companionOffered();
    if (settings.powerSource !== 'auto') return POWER_NOTES[settings.powerSource] ?? '';
    if (hasBatteryApi() || companion.state) return POWER_NOTES[app ? 'auto' : 'autoNoApp']!;
    return app
      ? 'This browser has no battery information and the companion app is not connected, so the power state is treated as on battery and the battery options apply. Pick Plugged in, or connect the companion app.'
      : 'This browser has no battery information, so the power state is treated as on battery and the battery options apply. Pick Plugged in if this computer is not on battery.';
  };

  /** The note under the peak preset: where Auto's numbers come from, or why it uses the sliders. */
  const peakNote = (): string => {
    if (!getValue('peakAuto')) return '';
    if (!autoValues())
      return 'Auto: no data from the companion app for this monitor (not connected, or the monitor is not in HDR mode), so the values below are used.';
    if (!companion.state) return "Auto: using the companion app's last report until it connects.";
    return 'Auto: peak brightness and SDR white come from the companion app for this monitor (its fixed panel peak and the Windows SDR white level).';
  };

  if (!ready) return null;

  const auto = !!getValue('peakAuto');
  const pi = matchingPreset(effective('peakNits'), effective('paperWhite'));
  const enc = getValue('encoding');
  const preset = PRESETS.includes(getValue('preset')) ? getValue('preset') : 'auto';
  const power = pagePower ?? resolvePower(settings.powerSource, powerOfAc(companion.state?.ac ?? null), batteryPower);
  // Why it is not connected: the browser's own error, or what the background found (it is not asked when the permission is missing).
  // The app only talks to extension IDs it was registered for, and an unpacked build's ID depends on where it was loaded from.
  const idNote =
    companion.status === 'missing'
      ? ` (This extension's ID is ${chrome.runtime.id}; the app must allow it: uhdr-native --register ${chrome.runtime.id})`
      : '';
  const m: PopupModel = {
    tab,
    version: chrome.runtime.getManifest().version,
    platform: detectPlatform(),
    companionOffered: companionOffered(),
    companionStatus: COMPANION_TEXT[companion.access ? companion.status : 'off'],
    companionConnected: companion.access,
    companionDetail: !companion.access || companion.status === 'connected' ? '' : `${companion.detail}${idNote}`.trim(),
    powerSource: settings.powerSource,
    powerNote: powerNote(),
    monitorName: display ? displayLabel(display) : hasDisplayAccess ? 'unknown' : 'needs display access',
    profileId: display ? String(display.id) : '-',
    profileOn: isProfileActive(settings, display),
    // Without the permission the box stays clickable: ticking it asks for access.
    profileOnDisabled: !display && hasDisplayAccess,
    profiles: listProfiles(settings).map(([id, prof]) => {
      const current = display && String(display.id) === id ? ' (this monitor)' : '';
      return { id, label: `${prof.name || 'Display'} [${id}]${prof.enabled ? '' : ' - off'}${current}` };
    }),
    siteLabel: loaded.host ? `Disable on ${loaded.host}` : 'Disable on this site',
    siteOff: !!loaded.host && settings.disabledSites.includes(loaded.host),
    siteOffDisabled: !loaded.host,
    checks: {
      enabled: !!getValue('enabled'),
      hdr: !!getValue('hdr'),
      vsr: !!getValue('vsr'),
      batteryVsr: settings.batteryVsr,
      batteryHdr: settings.batteryHdr,
      batteryEnabled: settings.batteryEnabled,
    },
    sliders: Object.fromEntries(
      SLIDER_IDS.map((id) => [id, id === 'peakNits' || id === 'paperWhite' ? effective(id) : getValue(id)]),
    ) as Record<SliderKey, number>,
    peakAuto: auto,
    peakPreset: auto ? 'auto' : pi >= 0 ? String(PEAK_PRESETS[pi]![0]) : 'custom',
    peakNote: peakNote(),
    paperWhiteHint: paperWhiteHint(effective('paperWhite'), effective('peakNits'), getValue('shadowGamma')),
    paperWhiteWin: windowsSdrHint(effective('paperWhite')),
    encoding: ENCODINGS.includes(enc) ? enc : 'auto',
    preset,
    presetNote: PRESET_NOTES[preset] ?? '',
    onBattery: onBattery(power.state),
    support,
    status,
    power: powerLines(power, settings),
    saveMsg,
  };

  const on: PopupActions = {
    tab: setTab,
    check: (id, v) => {
      const battery = BATTERY_CHECKS.find((k) => k === id);
      if (battery)
        update((s) => {
          s[battery] = v; // global, never per monitor
        });
      else setValue(id as ProfileKey | 'enabled', v);
    },
    slide: (id, v) => update((s) => setV(s, latest.current.display, id, v), true),
    slideEnd: () => persist(false),
    encoding: (v) => setValue('encoding', v),
    peakPreset: (v) =>
      update((s) => {
        const d = latest.current.display;
        setV(s, d, 'peakAuto', v === 'auto');
        const row = PEAK_PRESETS.find((r) => String(r[0]) === v);
        if (row) {
          setV(s, d, 'peakNits', row[0]);
          setV(s, d, 'paperWhite', row[1]);
        }
      }),
    companion: () => {
      // chrome.permissions.request needs the click's user gesture, so it must be the first call here.
      const perm: chrome.permissions.Permissions = { permissions: ['nativeMessaging'] };
      const done = (has: boolean) => {
        // Disconnect forgets what the app reported; Auto falls back to the sliders.
        setCompanion((c) => (has ? { ...c, access: true } : { ...c, access: false, remembered: [], state: null }));
        void askCompanion();
      };
      if (companion.access)
        chrome.permissions.remove(perm).then(
          (removed) => done(!removed), // false: the browser kept it (a required permission cannot be removed)
          () => done(true),
        );
      else chrome.permissions.request(perm).then(done, () => done(false));
    },
    powerSource: (v) =>
      update((s) => {
        s.powerSource = POWER_SOURCES.find((p) => p === v) ?? 'auto'; // global, never per monitor
      }),
    preset: (v) => setValue('preset', v),
    profileOn: (v) => {
      if (!display) {
        // chrome.permissions.request needs the click's user gesture, so it must be the first call here.
        if (!hasDisplayAccess && v) void requestDisplayAccess();
        redraw(0); // the box shows the stored state, not the click
        return;
      }
      update((s) => setProfileEnabled(s, display, v));
    },
    siteOff: (v) => {
      if (loaded.host) update((s) => setSiteDisabled(s, loaded.host, v));
    },
    deleteProfile: (id) => update((s) => deleteProfile(s, id)),
    reset: () => update((s) => resetToDefaults(s, latest.current.display)),
  };

  return <PopupView m={m} on={on} />;
}
