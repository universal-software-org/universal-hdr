// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The popup's markup as Preact components. Everything here is drawn from `PopupModel` and reports through `PopupActions`; the state,
// storage and the browser APIs are in app.tsx. The styles are in ui.css.
import { AUTHOR, PRIVACY, SOURCE } from './about';
import type { ComponentChildren, JSX } from 'preact';
import { useEffect, useRef, useState } from 'preact/hooks';
import type { Platform } from '../shared/platform';
import type { PowerSource } from '../shared/power';
import { PEAK_PRESETS } from '../shared/presets';
import { RANGES } from '../shared/settings';
import { SLIDERS } from './status';
import type { BrowserSupport } from './support';
import type { SliderKey, StatusBlock, StatusLine } from './status';

export type Tab = 'HDR' | 'VSR' | 'Setup' | 'Status';
export type Check = 'enabled' | 'hdr' | 'vsr' | 'batteryVsr' | 'batteryHdr';

/** What the popup shows, computed by app.tsx. */
export interface PopupModel {
  tab: Tab;
  title: string;
  version: string;
  platform: Platform;
  /** This build can offer the companion app (its manifest declares the optional nativeMessaging permission). */
  companionOffered: boolean;
  companionStatus: string;
  companionConnected: boolean;
  companionDetail: string;
  powerSource: PowerSource;
  powerNote: string;
  monitorName: string;
  profileId: string;
  profileOn: boolean;
  profileOnDisabled: boolean;
  profiles: { id: string; label: string }[];
  siteLabel: string;
  siteOff: boolean;
  siteOffDisabled: boolean;
  checks: Record<Check, boolean>;
  sliders: Record<SliderKey, number>;
  /** Peak and SDR white come from the companion app (Auto): their sliders are locked. */
  peakAuto: boolean;
  peakPreset: string;
  peakNote: string;
  paperWhiteHint: string;
  paperWhiteWin: string;
  preset: string;
  /** One line under the upscaler ... */
  presetNote: string;
  /** ... and the full account of the chosen preset, behind a disclosure. */
  presetDetail: string;
  /** The page runs on battery (or the power state is unknown), so the battery switches apply. */
  onBattery: boolean;
  /** What this browser can run at all (src/popup/support.ts). */
  support: BrowserSupport;
  status: StatusBlock[];
  power: StatusLine[];
  saveMsg: string;
}

export interface PopupActions {
  tab(t: Tab): void;
  check(id: Check, on: boolean): void;
  /** A slider moves (saved throttled) ... */
  slide(id: SliderKey, v: number): void;
  /** ... and is let go (saved at once). */
  slideEnd(): void;
  peakPreset(v: string): void;
  companion(): void;
  powerSource(v: string): void;
  preset(v: string): void;
  profileOn(on: boolean): void;
  siteOff(on: boolean): void;
  deleteProfile(id: string): void;
  reset(): void;
}

/** What each tab reads: its slice of the model, so a tab cannot depend on the rest. */
type HeaderModel = Pick<
  PopupModel,
  'title' | 'checks' | 'onBattery' | 'support' | 'siteLabel' | 'siteOff' | 'siteOffDisabled'
>;
type SetupModel = Pick<
  PopupModel,
  | 'title'
  | 'version'
  | 'companionConnected'
  | 'companionDetail'
  | 'companionOffered'
  | 'companionStatus'
  | 'powerNote'
  | 'powerSource'
  | 'monitorName'
  | 'profileId'
  | 'profileOn'
  | 'profileOnDisabled'
  | 'profiles'
>;
type HdrModel = Pick<
  PopupModel,
  | 'companionOffered'
  | 'paperWhiteHint'
  | 'paperWhiteWin'
  | 'peakAuto'
  | 'peakNote'
  | 'peakPreset'
  | 'platform'
  | 'checks'
  | 'sliders'
  | 'onBattery'
  | 'support'
>;
type VsrModel = Pick<
  PopupModel,
  'preset' | 'presetNote' | 'presetDetail' | 'checks' | 'sliders' | 'onBattery' | 'support'
>;

export function Line({ line }: { line: StatusLine }) {
  return (
    <div class="status-line">
      <span class="k">{`${line.key}: `}</span>
      <span class={line.cls}>{line.value}</span>
    </div>
  );
}

export function StatusLines({ blocks }: { blocks: StatusBlock[] }) {
  return (
    <>
      {blocks.map((b, i) =>
        Array.isArray(b) ? (
          <div class="overlay-item" key={i}>
            {b.map((l, j) => (
              <Line line={l} key={j} />
            ))}
          </div>
        ) : (
          <Line line={b} key={i} />
        ),
      )}
    </>
  );
}

const val = (e: Event): string => (e.currentTarget as HTMLInputElement | HTMLSelectElement).value;
const checked = (e: Event): boolean => (e.currentTarget as HTMLInputElement).checked;

function Slider({
  id,
  label,
  m,
  on,
  disabled,
}: {
  id: SliderKey;
  label: string;
  m: Pick<PopupModel, 'sliders'>;
  on: Pick<PopupActions, 'slide' | 'slideEnd'>;
  disabled?: boolean;
}) {
  return (
    <div class="slider-row">
      <label for={id}>{label}</label>
      <span class="val" id={`${id}Val`}>
        {SLIDERS[id](m.sliders[id])}
      </span>
      <input
        type="range"
        id={id}
        min={RANGES[id].min}
        max={RANGES[id].max}
        step={RANGES[id].step}
        value={String(m.sliders[id])}
        disabled={disabled}
        aria-valuetext={SLIDERS[id](m.sliders[id])}
        onInput={(e) => on.slide(id, Number(val(e)))}
        onChange={() => on.slideEnd()}
      />
    </div>
  );
}

/** A checkbox drawn as a toggle switch. The input covers the whole box, so the box is the touch target. */
function Switch({
  id,
  checked: on,
  disabled,
  onChange,
}: {
  id: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (on: boolean) => void;
}) {
  return (
    <span class="switch">
      <input
        type="checkbox"
        role="switch"
        id={id}
        checked={on}
        disabled={disabled}
        onChange={(e) => onChange(checked(e))}
      />
      <span class="track" aria-hidden="true" />
    </span>
  );
}

/** A label and its switch on one row. */
function SwitchRow({
  id,
  label,
  m,
  on,
  heading,
}: {
  id: Check;
  label: string;
  m: Pick<PopupModel, 'checks'>;
  on: Pick<PopupActions, 'check'>;
  /** The switch heads its card. */
  heading?: boolean;
}) {
  const name = (
    <label class="name" for={id}>
      {label}
    </label>
  );
  return (
    <div class="row">
      {heading ? <h2>{name}</h2> : name}
      <Switch id={id} checked={m.checks[id]} onChange={(v) => on.check(id, v)} />
    </div>
  );
}

/** A button that does nothing until a second click, on the confirmation that takes its place. */
function TwoStep({
  trigger,
  question,
  confirmLabel,
  confirmId,
  onConfirm,
}: {
  trigger: JSX.IntrinsicElements['button'];
  question: string;
  confirmLabel: string;
  confirmId?: string;
  onConfirm: () => void;
}) {
  const [asking, setAsking] = useState(false);
  const open = useRef<HTMLButtonElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  const asked = useRef(false);
  // The clicked button is replaced, so move the focus to what takes its place (Cancel: the safe choice).
  useEffect(() => {
    if (asking) cancel.current?.focus();
    else if (asked.current) open.current?.focus();
    asked.current = asking;
  }, [asking]);
  if (!asking) return <button {...trigger} type="button" ref={open} onClick={() => setAsking(true)} />;
  return (
    <span class="confirm" role="group" aria-label={question}>
      <span class="question">{question}</span>
      <button type="button" ref={cancel} onClick={() => setAsking(false)}>
        Cancel
      </button>
      <button
        type="button"
        class="danger"
        id={confirmId}
        onClick={() => {
          setAsking(false);
          onConfirm();
        }}
      >
        {confirmLabel}
      </button>
    </span>
  );
}

/** Help text for one platform only. */
function OsHint({
  os,
  m,
  children,
}: {
  os: Platform;
  m: Pick<PopupModel, 'checks' | 'onBattery' | 'platform'>;
  children: ComponentChildren;
}) {
  return m.platform === os ? <p class="hint">{children}</p> : null;
}

const PRESET_OPTIONS: [string, string][] = [
  ['auto', 'Auto (recommended)'],
  ['low', 'Low (EASU, fastest)'],
  ['lite', 'Lite (AI, one pass, replaces EASU)'],
  ['medium', 'Medium (AI, small network)'],
  ['high', 'High (AI, larger network)'],
  ['max', 'Max (AI, best quality, heaviest)'],
];

/** A part the battery switch turns off right now (its own switch is on, the page is on battery and the battery switch is off). */
const offOnBattery = (
  m: Pick<PopupModel, 'checks' | 'onBattery'>,
  main: 'hdr' | 'vsr',
  battery: 'batteryHdr' | 'batteryVsr',
): boolean => m.onBattery && m.checks[main] && !m.checks[battery];

/** Whether a part runs now: its own switch is on and, on battery, its battery switch too. */
const partRuns = (
  m: Pick<PopupModel, 'checks' | 'onBattery'>,
  main: 'hdr' | 'vsr',
  battery: 'batteryHdr' | 'batteryVsr',
) => m.checks[main] && !offOnBattery(m, main, battery);

/** The extension is on but HDR and the upscaler are both off, so it leaves videos alone (applyPower turns it off). */
const nothingRuns = (m: Pick<PopupModel, 'checks' | 'onBattery'>): boolean =>
  m.checks.enabled && !partRuns(m, 'hdr', 'batteryHdr') && !partRuns(m, 'vsr', 'batteryVsr');

/**
 * The HDR and Super Resolution sections dim when their part is off, by its own switch or, on battery, by its battery switch. A part this
 * browser cannot run fades the whole section, switches included, with a note saying why.
 */
function sectionState(
  m: Pick<PopupModel, 'checks' | 'onBattery' | 'support'>,
  main: 'hdr' | 'vsr',
  battery: 'batteryHdr' | 'batteryVsr',
) {
  const unsupported = m.support[main];
  const disabled = !m.checks.enabled || !!unsupported;
  const off = !m.checks[main] || offOnBattery(m, main, battery);
  const cls = [unsupported && 'unsupported', disabled && 'disabled', off && 'off'].filter(Boolean).join(' ');
  return { disabled, off, unsupported, class: cls || undefined };
}

/** Why the section's part cannot run in this browser, under its heading. */
function UnsupportedNote({ id, why }: { id: string; why: string | null }) {
  return why ? (
    <p class="hint note warn" id={id}>
      {why}
    </p>
  ) : null;
}

/** What the extension does on this page right now, in two words, from the switches, the power state and the browser. */
function liveState(m: HeaderModel): { text: string; tone: 'good' | 'warn' | 'bad' | 'off' } {
  const hdr = !m.support.hdr && partRuns(m, 'hdr', 'batteryHdr');
  const vsr = !m.support.vsr && partRuns(m, 'vsr', 'batteryVsr');
  if (m.support.hdr && m.support.vsr) return { text: 'Unsupported', tone: 'bad' };
  if (!m.checks.enabled) return { text: 'Off', tone: 'off' };
  if (m.siteOff) return { text: 'Paused here', tone: 'warn' };
  if (hdr && vsr) return { text: 'Active', tone: 'good' };
  if (hdr) return { text: 'HDR only', tone: 'good' };
  if (vsr) return { text: 'VSR only', tone: 'good' };
  return { text: 'Nothing on', tone: 'warn' };
}

function Header({ m, on }: { m: HeaderModel; on: Pick<PopupActions, 'check' | 'siteOff'> }) {
  const state = liveState(m);
  return (
    <>
      <header>
        <img src="/icons/icon-48.png" alt="" width="24" height="24" />
        <h1 title={m.title}>{m.title}</h1>
        <label class="sr-only" for="enabled">
          Enabled
        </label>
        <Switch id="enabled" checked={m.checks.enabled} onChange={(v) => on.check('enabled', v)} />
      </header>
      <div class="subbar">
        <span class={`pill ${state.tone}`} id="statePill">
          {state.text}
        </span>
        <label class="site" for="siteOff" id="siteLabel" title={m.siteLabel}>
          {m.siteLabel}
        </label>
        <Switch id="siteOff" checked={m.siteOff} disabled={m.siteOffDisabled} onChange={(v) => on.siteOff(v)} />
      </div>
      {nothingRuns(m) && (
        <p class="banner" id="nothingRuns">
          SDR to HDR and Super Resolution are both off{m.onBattery ? ' on battery' : ''}, so videos are left as they
          are.
        </p>
      )}
    </>
  );
}

function PowerCard({ m, on }: { m: SetupModel; on: Pick<PopupActions, 'companion' | 'powerSource'> }) {
  return (
    <section class="card">
      <h2>Power & Companion</h2>
      <div class="row">
        <label class="name" for="powerSource">
          Power
        </label>
        <select id="powerSource" value={m.powerSource} onChange={(e) => on.powerSource(val(e))}>
          <option value="auto">Auto-detect</option>
          <option value="plugged">Plugged in</option>
          <option value="battery">On battery</option>
        </select>
      </div>
      <p class="hint" id="powerNote">
        {m.powerNote}
      </p>
      {m.companionOffered && (
        <>
          <div class="row">
            <span class="name">
              Companion app:{' '}
              <span class="val" id="companionStatus">
                {m.companionStatus}
              </span>
            </span>
            <button type="button" id="companionBtn" onClick={() => on.companion()}>
              {m.companionConnected ? 'Disconnect' : 'Connect'}
            </button>
          </div>
          {m.companionDetail && (
            <p class="hint" id="companionDetail">
              {m.companionDetail}
            </p>
          )}
          <details>
            <summary>About the companion app</summary>
            <p class="hint">
              The optional companion app tells the extension what the browser cannot: whether the PC is plugged in, and
              each monitor's real peak brightness and SDR white level. Connecting asks the browser for permission to
              talk to it. Without it, the Power setting relies on the browser's own battery information (if it has any)
              and Peak brightness uses the sliders.
            </p>
          </details>
        </>
      )}
    </section>
  );
}

function ProfilesCard({ m, on }: { m: SetupModel; on: Pick<PopupActions, 'deleteProfile' | 'profileOn'> }) {
  return (
    <section class="card">
      <h2>Monitor Profile</h2>
      <dl>
        <dt>Monitor</dt>
        <dd id="monitorName">{m.monitorName}</dd>
        <dt>Profile ID</dt>
        <dd id="profileId">{m.profileId}</dd>
      </dl>
      <div class="row">
        <label class="name" for="profileOn">
          Separate profile for this monitor
        </label>
        <Switch id="profileOn" checked={m.profileOn} disabled={m.profileOnDisabled} onChange={(v) => on.profileOn(v)} />
      </div>
      <details>
        <summary>
          Saved profiles (<span data-testid="profileCount">{m.profiles.length}</span>)
        </summary>
        <div id="profileList">
          {m.profiles.length === 0 && <p class="hint">No saved profiles.</p>}
          {m.profiles.map((p) => (
            <div class="row profile" key={p.id}>
              <span class="pname" title={p.label}>
                {p.label}
              </span>
              <TwoStep
                trigger={{
                  class: 'del',
                  title: `Delete profile ${p.label}`,
                  'aria-label': `Delete profile ${p.label}`,
                  children: '\u2715',
                }}
                question="Delete?"
                confirmLabel="Confirm"
                onConfirm={() => on.deleteProfile(p.id)}
              />
            </div>
          ))}
        </div>
      </details>
    </section>
  );
}

function About({ m }: { m: Pick<PopupModel, 'title' | 'version'> }) {
  return (
    <footer>
      <p>
        {m.title} <span data-testid="aboutVersion">{m.version && `v${m.version}`}</span>
      </p>
      <p>
        A{' '}
        <a data-testid="aboutPublisher" href={SOURCE} target="_blank" rel="noopener noreferrer">
          Universal Software
        </a>{' '}
        project by {AUTHOR}
      </p>
      <p>
        SDR-to-HDR inverse tone mapping and super resolution (EASU, MicroSR and small neural networks) for any HTML5
        video, run on your GPU with WebGPU. Nothing leaves your computer.
      </p>
      <p class="links">
        <a href={SOURCE} target="_blank" rel="noopener noreferrer">
          Source code and issues
        </a>
        <a href={PRIVACY} target="_blank" rel="noopener noreferrer">
          Privacy
        </a>
      </p>
      <p>Mozilla Public License 2.0. Includes AMD FidelityFX FSR 1 (MIT); see THIRD_PARTY_NOTICES in the source.</p>
    </footer>
  );
}

function HdrSection({ m, on }: { m: HdrModel; on: Pick<PopupActions, 'check' | 'slide' | 'slideEnd' | 'peakPreset'> }) {
  const hdr = sectionState(m, 'hdr', 'batteryHdr');
  return (
    <section data-testid="hdrSection" class={hdr.class} inert={hdr.disabled}>
      <div class="card">
        <SwitchRow id="hdr" label="SDR to HDR" heading m={m} on={on} />
        <UnsupportedNote id="hdrUnsupported" why={hdr.unsupported} />
        <div class="dim" inert={hdr.off}>
          <div class="field">
            <label for="peakPreset">Display peak preset</label>
            <select id="peakPreset" value={m.peakPreset} onChange={(e) => on.peakPreset(val(e))}>
              {/* kept while chosen, so a build without the companion app does not leave the dropdown blank */}
              <option value="auto" hidden={!m.companionOffered && m.peakPreset !== 'auto'}>
                Auto (from companion app)
              </option>
              <option value="custom" hidden disabled>
                Custom
              </option>
              {PEAK_PRESETS.map(([peak, white], i) => (
                <option value={String(peak)} key={peak}>
                  {i === 0 ? `${peak} nits (SDR white ${white})` : `${peak} nits (${white})`}
                </option>
              ))}
            </select>
          </div>
          <p class="hint" id="peakNote">
            {m.peakNote || null}
          </p>
          <Slider id="paperWhite" label="SDR white (set equal to OS)" disabled={m.peakAuto} m={m} on={on} />
          <p class="hint" id="paperWhiteHint">
            {m.paperWhiteHint}
          </p>
          {m.platform === 'windows' && (
            <p class="hint" id="paperWhiteWin">
              {m.paperWhiteWin}
            </p>
          )}
          <Slider id="peakNits" label="Peak brightness" disabled={m.peakAuto} m={m} on={on} />
          <Slider id="hdrStrength" label="HDR strength" m={m} on={on} />
          <Slider id="adaptive" label="Adaptive HDR (ease white pages)" m={m} on={on} />
          <details id="advancedPanel">
            <summary>Advanced</summary>
            <Slider id="saturation" label="Saturation" m={m} on={on} />
            <Slider id="blackFloor" label="Black floor" m={m} on={on} />
            <Slider id="shadowGamma" label="Shadow gamma" m={m} on={on} />
          </details>
          <details>
            <summary>HDR & OS setup help</summary>
            <p class="hint">
              Adaptive HDR eases the highlight boost when much of the picture is a flat, bright white or cream area,
              such as a white page, slide, paper or plain bright wall, so it does not blaze at full peak. Textured
              bright scenes (snow, sky, a white car) and strongly coloured areas are left alone. 0 turns it off and
              skips the scene analysis.
            </p>
            <p class="hint">
              Washed out? Under Advanced, raise Black floor or Saturation. Dark and crushed? Lower Black floor.
            </p>
            <p class="hint">
              Set SDR white equal to your OS{'\u2019'}s SDR white level. It does not change brightness {'\u2014'} use
              the OS brightness control for that. It only sets the highlight headroom (Peak {'\u00f7'} SDR white); a
              higher value means less highlight expansion.
            </p>
            <OsHint os="windows" m={m}>
              Windows: SDR white = 80 + {'\u201c'}SDR content brightness{'\u201d'} slider {'\u00d7'} 4 nits (0 = 80, 31{' '}
              {'\u2248'} 203, 100 = 480). Turn HDR on in Settings {'\u2192'} System {'\u2192'} Display {'\u2192'} Use
              HDR.
            </OsHint>
            <OsHint os="mac" m={m}>
              macOS: SDR white follows your display brightness, and the HDR headroom above it shrinks as brightness goes
              up, so lower brightness leaves more room for highlights. Built-in XDR displays are always HDR-capable; on
              external displays turn on {'\u201c'}High Dynamic Range{'\u201d'} in System Settings {'\u2192'} Displays.
            </OsHint>
            <OsHint os="mac" m={m}>
              MacBook Pro XDR: pick the 1500 nits preset, then set SDR white to match your current brightness.
            </OsHint>
            <p class="hint">Tested on Windows and macOS.</p>
          </details>
        </div>
      </div>
      <div class="card">
        <SwitchRow id="batteryHdr" label="SDR to HDR on battery" m={m} on={on} />
        {offOnBattery(m, 'hdr', 'batteryHdr') && (
          <p class="hint note" data-testid="hdrBatteryNote">
            Off while on battery. Turn on SDR to HDR on battery to keep it on.
          </p>
        )}
      </div>
    </section>
  );
}

function VsrSection({ m, on }: { m: VsrModel; on: Pick<PopupActions, 'check' | 'slide' | 'slideEnd' | 'preset'> }) {
  const vsr = sectionState(m, 'vsr', 'batteryVsr');
  return (
    <section data-testid="vsrSection" class={vsr.class} inert={vsr.disabled}>
      <div class="card">
        <SwitchRow id="vsr" label="Super Resolution" heading m={m} on={on} />
        <UnsupportedNote id="vsrUnsupported" why={vsr.unsupported} />
        <div class="dim" inert={vsr.off}>
          <div class="field">
            <label for="preset">Upscaler (plugged in)</label>
            <select id="preset" value={m.preset} onChange={(e) => on.preset(val(e))}>
              {PRESET_OPTIONS.map(([v, label]) => (
                <option value={v} key={v}>
                  {label}
                </option>
              ))}
            </select>
          </div>
          <p class="hint" id="presetNote">
            {m.presetNote}
          </p>
          <details>
            <summary>How Auto & AI upscalers work</summary>
            <p class="hint" id="presetDetail">
              {m.presetDetail}
            </p>
            <p class="hint">
              AI adds detail with a small neural network on the brightness channel and only kicks in when the picture is
              scaled up by more than 1.3{'\u00d7'}. Colour still comes from EASU, except with Lite, which filters colour
              itself. The Status tab shows what Auto picked and why.
            </p>
          </details>
          <Slider id="sharpness" label="Sharpness" m={m} on={on} />
        </div>
      </div>
      <div class="card">
        <SwitchRow id="batteryVsr" label="Upscale on battery" m={m} on={on} />
        <p class="hint note" data-testid="vsrBatteryNote">
          {offOnBattery(m, 'vsr', 'batteryVsr')
            ? 'Off while on battery. Turn on Upscale on battery to keep it on.'
            : 'On battery the upscaler is plain EASU (Low), never a network.'}
        </p>
      </div>
    </section>
  );
}

function StatusSection({ m }: { m: Pick<PopupModel, 'power' | 'status'> }) {
  const lines = m.status.filter((b) => !Array.isArray(b));
  const groups = m.status.filter((b) => Array.isArray(b));
  return (
    <>
      <div id="status">
        {lines.length > 0 && (
          <section class="card">
            <h2>Pipeline</h2>
            <StatusLines blocks={lines} />
          </section>
        )}
        <StatusLines blocks={groups} />
      </div>
      <section class="card">
        <h2>Power</h2>
        <div data-testid="powerStatus">
          <StatusLines blocks={m.power} />
        </div>
      </section>
    </>
  );
}

function Panel({ tab, current, children }: { tab: Tab; current: Tab; children: ComponentChildren }) {
  return (
    <div class="tabpanel" id={`tab${tab}`} role="tabpanel" aria-labelledby={`tabBtn${tab}`} hidden={current !== tab}>
      {children}
    </div>
  );
}

/** Left/Right/Home/End move between the tabs and select the one reached, as the tabs pattern expects. */
function tabKey(e: KeyboardEvent, tabs: Tab[], current: Tab, on: PopupActions): void {
  const i = tabs.indexOf(current);
  const target: Record<string, number> = {
    ArrowRight: (i + 1) % tabs.length,
    ArrowLeft: (i + tabs.length - 1) % tabs.length,
    Home: 0,
    End: tabs.length - 1,
  };
  const to = target[e.key];
  if (to === undefined) return;
  e.preventDefault();
  on.tab(tabs[to]!);
  document.getElementById(`tabBtn${tabs[to]}`)?.focus();
}

const TABS: Tab[] = ['HDR', 'VSR', 'Setup', 'Status'];

export function PopupView({ m, on }: { m: PopupModel; on: PopupActions }) {
  return (
    <>
      <Header m={m} on={on} />
      <div class="tabs" role="tablist">
        {TABS.map((t) => (
          <button
            type="button"
            role="tab"
            id={`tabBtn${t}`}
            aria-controls={`tab${t}`}
            aria-selected={m.tab === t ? 'true' : 'false'}
            tabIndex={m.tab === t ? 0 : -1}
            key={t}
            onClick={() => on.tab(t)}
            onKeyDown={(e) => tabKey(e, TABS, m.tab, on)}
          >
            {t}
          </button>
        ))}
      </div>
      <main>
        <div id="saveMsg" role="status" aria-live="polite">
          {m.saveMsg || null}
        </div>
        <Panel tab="HDR" current={m.tab}>
          <HdrSection m={m} on={on} />
        </Panel>
        <Panel tab="VSR" current={m.tab}>
          <VsrSection m={m} on={on} />
        </Panel>
        <Panel tab="Setup" current={m.tab}>
          <PowerCard m={m} on={on} />
          <ProfilesCard m={m} on={on} />
          <div class="reset">
            <TwoStep
              trigger={{ id: 'reset', children: 'Reset to defaults' }}
              question="Reset settings to defaults?"
              confirmLabel="Confirm reset"
              confirmId="resetConfirm"
              onConfirm={() => on.reset()}
            />
          </div>
          <About m={m} />
        </Panel>
        <Panel tab="Status" current={m.tab}>
          <StatusSection m={m} />
        </Panel>
      </main>
    </>
  );
}
