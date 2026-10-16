'use strict';

const SETTINGS_KEY = 'uhdr';
const DEFAULTS = Object.freeze({
  enabled: true,
  hdr: true,
  vsr: true,
  paperWhite: 203,
  peakNits: 1000,
  hdrStrength: 0.75,
  saturation: 1.12,
  blackFloor: 0.006,
  shadowGamma: 1.08,
  sharpness: 0.6,
  adaptive: 0.6,
  cleanup: 0.4,
  encoding: 'auto',
  upscaler: 'easu',
  disabledSites: [],
  profiles: {},
});

const SLIDERS = {
  paperWhite: (v) => `${Math.round(v)} nits`,
  peakNits: (v) => `${Math.round(v)} nits`,
  hdrStrength: (v) => Number(v).toFixed(2),
  saturation: (v) => Number(v).toFixed(2),
  blackFloor: (v) => Number(v).toFixed(3),
  shadowGamma: (v) => Number(v).toFixed(2),
  sharpness: (v) => Number(v).toFixed(2),
  adaptive: (v) => Number(v).toFixed(2),
  cleanup: (v) => Number(v).toFixed(2),
};
const CHECKS = ['enabled', 'hdr', 'vsr'];
const PROFILE_KEYS = [
  'paperWhite', 'peakNits', 'hdrStrength', 'saturation', 'blackFloor',
  'shadowGamma', 'sharpness', 'adaptive', 'cleanup', 'hdr', 'vsr', 'encoding', 'upscaler',
];
const ENCODINGS = ['auto', 'srgb', 'linear'];
const UPSCALERS = ['easu', 'lanczos'];

const $ = (id) => document.getElementById(id);

let settings = { ...DEFAULTS, disabledSites: [] };
let activeTab = null;
let host = '';
let display = null; // { id, name } of the monitor the popup's window is on, or null

function merge(raw) {
  const s = { ...DEFAULTS, ...(raw && typeof raw === 'object' ? raw : {}) };
  if (!Array.isArray(s.disabledSites)) s.disabledSites = [];
  if (!s.profiles || typeof s.profiles !== 'object' || Array.isArray(s.profiles)) s.profiles = {};
  return s;
}

// --- per-monitor profile helpers -------------------------------------------------

function currentProfile() {
  if (!display) return null;
  const p = settings.profiles[String(display.id)];
  return p && typeof p === 'object' ? p : null;
}

function profileActive() {
  const p = currentProfile();
  return !!(p && p.enabled && p.values && typeof p.values === 'object');
}

// Object that edits should be written to: the monitor profile's values when active,
// otherwise the global settings. 'enabled' is always global.
function getTarget() {
  return profileActive() ? currentProfile().values : settings;
}

function setValue(key, v) {
  if (key === 'enabled') settings.enabled = v;
  else getTarget()[key] = v;
}

// Effective value as the content script would resolve it.
function getValue(key) {
  if (key !== 'enabled' && profileActive()) {
    const v = currentProfile().values[key];
    if (v !== undefined) return v;
  }
  return settings[key];
}

// --- persistence ---------------------------------------------------------------
// chrome.storage.local (not sync): sync allows only 120 writes/minute, which live
// slider dragging exceeds within seconds and then silently drops the final value.

const THROTTLE_MS = 80;
let lastWrite = 0;
let trailingTimer = 0;

function writeNow() {
  lastWrite = Date.now();
  chrome.storage.local.set({ [SETTINGS_KEY]: settings }, () => {
    const err = chrome.runtime.lastError;
    $('saveMsg').textContent = err ? `Could not save: ${err.message}` : '';
  });
}

function scheduleSave() {
  clearTimeout(trailingTimer);
  const wait = THROTTLE_MS - (Date.now() - lastWrite);
  if (wait <= 0) writeNow();
  else trailingTimer = setTimeout(writeNow, wait);
}

function flushSave() {
  clearTimeout(trailingTimer);
  writeNow();
}

// --- UI binding -----------------------------------------------------------------

function refreshUi() {
  for (const id of CHECKS) $(id).checked = !!getValue(id);
  for (const id of Object.keys(SLIDERS)) {
    $(id).value = String(getValue(id));
    $(`${id}Val`).textContent = SLIDERS[id](getValue(id));
  }
  const enc = getValue('encoding');
  $('encoding').value = ENCODINGS.includes(enc) ? enc : 'auto';
  const up = getValue('upscaler');
  $('upscaler').value = UPSCALERS.includes(up) ? up : 'easu';
  $('monitorName').textContent = display ? (display.name || `Display ${display.id}`) : 'unknown';
  $('profileOn').disabled = !display;
  $('profileOn').checked = profileActive();
  $('siteOff').checked = !!host && settings.disabledSites.includes(host);
  $('siteOff').disabled = !host;
  $('siteLabel').textContent = host ? `Disable on ${host}` : 'Disable on this site';
  $('hdrSection').classList.toggle('disabled', !settings.enabled);
  $('vsrSection').classList.toggle('disabled', !settings.enabled);
}

function bind() {
  for (const id of CHECKS) {
    $(id).addEventListener('change', () => {
      setValue(id, $(id).checked);
      refreshUi();
      flushSave();
    });
  }

  for (const id of Object.keys(SLIDERS)) {
    const el = $(id);
    el.addEventListener('input', () => {
      const v = Number(el.value);
      setValue(id, v);
      $(`${id}Val`).textContent = SLIDERS[id](v);
      scheduleSave();
    });
    el.addEventListener('change', flushSave);
  }

  $('encoding').addEventListener('change', () => {
    setValue('encoding', $('encoding').value);
    flushSave();
  });

  $('upscaler').addEventListener('change', () => {
    setValue('upscaler', $('upscaler').value);
    flushSave();
  });

  $('profileOn').addEventListener('change', () => {
    if (!display) return;
    const key = String(display.id);
    if ($('profileOn').checked) {
      const prev = currentProfile();
      if (prev && prev.values && typeof prev.values === 'object') {
        // Re-enable the values retained when the profile was last turned off.
        prev.enabled = true;
        prev.name = display.name || prev.name || '';
      } else {
        // Snapshot of what the user currently sees becomes the profile.
        const values = {};
        for (const k of PROFILE_KEYS) values[k] = getValue(k);
        settings.profiles[key] = { name: display.name || '', enabled: true, values };
      }
    } else if (currentProfile()) {
      currentProfile().enabled = false; // values retained for later
    }
    refreshUi();
    flushSave();
  });

  $('siteOff').addEventListener('change', () => {
    if (!host) return;
    const set = new Set(settings.disabledSites);
    if ($('siteOff').checked) set.add(host);
    else set.delete(host);
    settings.disabledSites = Array.from(set);
    flushSave();
  });

  $('reset').addEventListener('click', () => {
    if (profileActive()) {
      const values = {};
      for (const k of PROFILE_KEYS) values[k] = DEFAULTS[k];
      currentProfile().values = values;
    } else {
      const keep = { disabledSites: settings.disabledSites, profiles: settings.profiles };
      settings = { ...DEFAULTS, ...keep };
    }
    refreshUi();
    flushSave();
  });
}

// --- status panel ---------------------------------------------------------------

function line(parent, key, value, cls) {
  const d = document.createElement('div');
  d.className = 'status-line';
  const k = document.createElement('span');
  k.className = 'k';
  k.textContent = `${key}: `;
  const v = document.createElement('span');
  if (cls) v.className = cls;
  v.textContent = value;
  d.append(k, v);
  parent.appendChild(d);
  return d;
}

function renderStatus(frames) {
  const root = $('status');
  root.replaceChildren();

  if (!frames.length) {
    line(root, 'Page', 'extension not active on this page', 'warn');
    return;
  }

  const first = frames.find((f) => f.gpu) || frames[0];
  const unsupported = frames.every((f) => !f.supported);
  if (unsupported) {
    const f = frames[0];
    line(root, 'WebGPU', f.gpuError || 'not available', 'bad');
    return;
  }

  const gpu = first.gpu;
  if (gpu) {
    const name = [gpu.vendor, gpu.architecture || gpu.device, gpu.description].filter(Boolean).join(' / ');
    line(root, 'GPU', name || 'unknown adapter');
  } else {
    line(root, 'GPU', 'not initialised yet (no video eligible)', 'warn');
  }

  const displayHdr = frames.some((f) => f.displayHdr);
  const tone = frames.some((f) => f.overlays.some((o) => o.toneMapping));
  const hdrAvail = frames.some((f) => f.hdrAvailable && f.overlays.length);
  if (!displayHdr) line(root, 'Display HDR', 'off - Windows HDR is disabled, SDR output only', 'warn');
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
      const item = document.createElement('div');
      item.className = 'overlay-item';
      line(item, `Video ${count}`, `${o.srcW}x${o.srcH} → ${o.w}x${o.h}`);
      line(item, 'FPS', String(o.fps));
      line(item, 'State', o.state);
      if (o.upscaler) line(item, 'Upscaler', o.upscaler);
      if (o.sourceHdr) line(item, 'Source', `native HDR (${(o.sourceTransfer || 'hdr').toUpperCase()}) - tone mapping disabled`, 'ok');
      if (o.colorSpace) line(item, 'Canvas', `${o.colorSpace}, ${o.encoding} output`);
      root.appendChild(item);
    }
  }
  if (count === 0 && enabled && !siteOff) line(root, 'Videos', 'none processed', 'warn');

  const seen = new Set();
  for (const f of frames) {
    for (const fail of f.failures) {
      const key = `${fail.src}|${fail.reason}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const item = document.createElement('div');
      item.className = 'overlay-item';
      line(item, 'Fallback', fail.reason, 'bad');
      line(item, 'Source', fail.src);
      root.appendChild(item);
    }
  }
}

async function pollStatus() {
  if (!activeTab || activeTab.id === undefined) {
    renderStatus([]);
    return;
  }
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId: activeTab.id, allFrames: true },
      func: () => (globalThis.__uhdrStatus ? globalThis.__uhdrStatus() : null),
    });
    renderStatus(results.map((r) => r.result).filter(Boolean));
  } catch (err) {
    const root = $('status');
    root.replaceChildren();
    line(root, 'Page', 'cannot be inspected (restricted page)', 'warn');
  }
}

// --- display detection ------------------------------------------------------------

function queryDisplay(windowId) {
  return new Promise((resolve) => {
    try {
      chrome.runtime.sendMessage({ type: 'uhdr-get-display', windowId }, (res) => {
        void chrome.runtime.lastError; // no background worker / permission denied
        resolve(res && res.display ? { id: res.display.id, name: res.display.name || '' } : null);
      });
    } catch (_) {
      resolve(null);
    }
  });
}

async function updateDisplay() {
  let next = null;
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
    || (next && display && next.name !== display.name);
  display = next;
  if (changed) refreshUi();
}

// --- init -----------------------------------------------------------------------

async function init() {
  const stored = await chrome.storage.local.get(SETTINGS_KEY);
  settings = merge(stored[SETTINGS_KEY]);

  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  activeTab = tabs[0] || null;
  try {
    const url = activeTab && activeTab.url ? new URL(activeTab.url) : null;
    host = url && /^https?:$/.test(url.protocol) ? url.hostname : '';
  } catch (_) {
    host = '';
  }

  await updateDisplay();

  bind();
  refreshUi();
  pollStatus();
  setInterval(() => {
    pollStatus();
    updateDisplay();
  }, 1000);
}

init();
