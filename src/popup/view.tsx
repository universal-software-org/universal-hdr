// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The popup's markup as Preact components. Everything here is drawn from `PopupModel` and reports through `PopupActions`; the state,
// storage and the browser APIs are in app.tsx. The styles stay in src/entrypoints/popup/index.html.
import { AUTHOR, PRIVACY, SOURCE, WEBSITE } from './about';
import type { ComponentChildren } from 'preact';
import type { Platform } from '../shared/platform';
import type { PowerSource } from '../shared/power';
import { PEAK_PRESETS } from '../shared/presets';
import { RANGES } from '../shared/settings';
import { SLIDERS } from './status';
import type { BrowserSupport } from './support';
import type { SliderKey, StatusBlock, StatusLine } from './status';

export type Tab = 'Settings' | 'About';
export type Check = 'enabled' | 'hdr' | 'vsr' | 'batteryVsr' | 'batteryHdr' | 'batteryEnabled';

/** What the popup shows, computed by app.tsx. */
export interface PopupModel {
  tab: Tab;
  version: string;
  platform: Platform;
  /** This build can offer the companion app (only the sideload build declares the nativeMessaging permission). */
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
  encoding: string;
  preset: string;
  presetNote: string;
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
  encoding(v: string): void;
  peakPreset(v: string): void;
  companion(): void;
  powerSource(v: string): void;
  preset(v: string): void;
  profileOn(on: boolean): void;
  siteOff(on: boolean): void;
  deleteProfile(id: string): void;
  reset(): void;
}

/** What each section of the Settings tab reads: its slice of the model, so a section cannot depend on the rest. */
type GeneralModel = Pick<
  PopupModel,
  | 'companionConnected'
  | 'companionDetail'
  | 'companionOffered'
  | 'companionStatus'
  | 'powerNote'
  | 'powerSource'
  | 'siteLabel'
  | 'siteOff'
  | 'siteOffDisabled'
  | 'checks'
  | 'onBattery'
  | 'support'
  | 'platform'
>;
type HdrModel = Pick<
  PopupModel,
  | 'companionOffered'
  | 'encoding'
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
type VsrModel = Pick<PopupModel, 'preset' | 'presetNote' | 'checks' | 'sliders' | 'onBattery' | 'support'>;
type ProfilesModel = Pick<PopupModel, 'monitorName' | 'profileId' | 'profileOn' | 'profileOnDisabled' | 'profiles'>;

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

function Checkbox({
  id,
  label,
  m,
  on,
}: {
  id: Check;
  label: string;
  m: Pick<PopupModel, 'checks'>;
  on: Pick<PopupActions, 'check'>;
}) {
  return (
    <>
      <label class="name" for={id}>
        {label}
      </label>
      <input type="checkbox" id={id} checked={m.checks[id]} onChange={(e) => on.check(id, checked(e))} />
    </>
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
  const disabled = !m.checks.enabled || (m.onBattery && !m.checks.batteryEnabled) || !!unsupported;
  const off = !m.checks[main] || offOnBattery(m, main, battery);
  const cls = [unsupported && 'unsupported', disabled && 'disabled', off && 'off'].filter(Boolean).join(' ');
  return { disabled, off, unsupported, class: cls || undefined };
}

/** Why the section's part cannot run in this browser, under its heading. */
function UnsupportedNote({ id, why }: { id: string; why: string | null }) {
  return why ? (
    <p class="hint warn" id={id}>
      {why}
    </p>
  ) : null;
}

function GeneralSection({
  m,
  on,
}: {
  m: GeneralModel;
  on: Pick<PopupActions, 'check' | 'companion' | 'powerSource' | 'siteOff'>;
}) {
  return (
    <section>
      <div class="row">
        <Checkbox id="enabled" label="Enabled" m={m} on={on} />
      </div>
      <div class="row">
        <label class="name" for="siteOff" id="siteLabel">
          {m.siteLabel}
        </label>
        <input
          type="checkbox"
          id="siteOff"
          checked={m.siteOff}
          disabled={m.siteOffDisabled}
          onChange={(e) => on.siteOff(checked(e))}
        />
      </div>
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
      <div class="row">
        <Checkbox id="batteryEnabled" label="Run on battery" m={m} on={on} />
      </div>
      {m.companionOffered && (
        <>
          <div class="row">
            <span>
              Companion app:{' '}
              <span class="val" id="companionStatus">
                {m.companionStatus}
              </span>
            </span>
            <button type="button" id="companionBtn" onClick={() => on.companion()}>
              {m.companionConnected ? 'Disconnect' : 'Connect'}
            </button>
          </div>
          <p class="hint" id="companionDetail">
            {m.companionDetail}
          </p>
          <p class="hint">
            The optional companion app tells the extension what the browser cannot: whether the PC is plugged in, and
            each monitor's real peak brightness and SDR white level. Connecting asks the browser for permission to talk
            to it. Without it, the Power setting relies on the browser's own battery information (if it has any) and
            Peak brightness uses the sliders.
          </p>
        </>
      )}
    </section>
  );
}

function ProfilesSection({ m, on }: { m: ProfilesModel; on: Pick<PopupActions, 'deleteProfile' | 'profileOn'> }) {
  return (
    <section>
      <div class="row">
        <span>
          Monitor:{' '}
          <span class="val" id="monitorName">
            {m.monitorName}
          </span>
        </span>
      </div>
      <div class="row">
        <span>
          Profile ID:{' '}
          <span class="val" id="profileId">
            {m.profileId}
          </span>
        </span>
      </div>
      <div class="row">
        <label class="name" for="profileOn">
          Separate profile for this monitor
        </label>
        <input
          type="checkbox"
          id="profileOn"
          checked={m.profileOn}
          disabled={m.profileOnDisabled}
          onChange={(e) => on.profileOn(checked(e))}
        />
      </div>
      <details class="help">
        <summary>
          Saved profiles (<span data-testid="profileCount">{m.profiles.length}</span>)
        </summary>
        <div id="profileList">
          {m.profiles.length === 0 && <p class="hint">No saved profiles.</p>}
          {m.profiles.map((p) => (
            <div class="row" key={p.id}>
              <span class="pname" title={p.label}>
                {p.label}
              </span>
              <button
                type="button"
                class="del"
                title={`Delete profile ${p.label}`}
                aria-label={`Delete profile ${p.label}`}
                onClick={() => on.deleteProfile(p.id)}
              >
                {'✕'}
              </button>
            </div>
          ))}
        </div>
      </details>
    </section>
  );
}

function HdrSection({
  m,
  on,
}: {
  m: HdrModel;
  on: Pick<PopupActions, 'check' | 'slide' | 'slideEnd' | 'encoding' | 'peakPreset'>;
}) {
  const hdr = sectionState(m, 'hdr', 'batteryHdr');
  return (
    <section data-testid="hdrSection" class={hdr.class} inert={hdr.disabled}>
      <h2>HDR</h2>
      <UnsupportedNote id="hdrUnsupported" why={hdr.unsupported} />
      <div class="row switch">
        <Checkbox id="hdr" label="Enable SDR to HDR" m={m} on={on} />
      </div>
      <div class="row switch">
        <Checkbox id="batteryHdr" label="SDR to HDR on battery" m={m} on={on} />
      </div>
      {offOnBattery(m, 'hdr', 'batteryHdr') && (
        <p class="hint switch" data-testid="hdrBatteryNote">
          Off while on battery. Tick SDR to HDR on battery to keep it on.
        </p>
      )}
      <div class="dim" inert={hdr.off}>
        <div class="row">
          <label class="name" for="peakPreset">
            Display peak preset
          </label>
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
          {m.peakNote}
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
        <p class="hint">
          Eases the highlight boost when much of the picture is a flat, bright white or cream area, such as a white
          page, slide, paper or plain bright wall, so it does not blaze at full peak. Textured bright scenes (snow, sky,
          a white car) and strongly coloured areas are left alone. 0 turns it off and skips the scene analysis.
        </p>
        <details class="help" id="advancedPanel">
          <summary>Advanced</summary>
          <Slider id="saturation" label="Saturation" m={m} on={on} />
          <Slider id="blackFloor" label="Black floor" m={m} on={on} />
          <Slider id="shadowGamma" label="Shadow gamma" m={m} on={on} />
        </details>
        <div class="row">
          <label class="name" for="encoding">
            Output encoding
          </label>
          <select id="encoding" value={m.encoding} onChange={(e) => on.encoding(val(e))}>
            <option value="auto">Auto</option>
            <option value="srgb">sRGB curve</option>
            <option value="linear">Linear</option>
          </select>
        </div>
        <details class="help">
          <summary>HDR help</summary>
          <p class="hint">
            Washed out? Under Advanced, raise Black floor or Saturation, or try Linear encoding. Dark and crushed? Lower
            Black floor or try the sRGB curve.
          </p>
          <p class="hint">
            Set SDR white equal to your OS{'’'}s SDR white level. It does not change brightness {'—'} use the OS
            brightness control for that. It only sets the highlight headroom (Peak {'÷'} SDR white); a higher value
            means less highlight expansion.
          </p>
          <OsHint os="windows" m={m}>
            Windows: SDR white = 80 + {'“'}SDR content brightness{'”'} slider {'×'} 4 nits (0 = 80, 31 {'≈'} 203, 100 =
            480). Turn HDR on in Settings {'→'} System {'→'} Display {'→'} Use HDR.
          </OsHint>
          <OsHint os="mac" m={m}>
            macOS: SDR white follows your display brightness, and the HDR headroom above it shrinks as brightness goes
            up, so lower brightness leaves more room for highlights. Built-in XDR displays are always HDR-capable; on
            external displays turn on {'“'}High Dynamic Range{'”'} in System Settings {'→'} Displays.
          </OsHint>
          <OsHint os="mac" m={m}>
            MacBook Pro XDR: pick the 1500 nits preset, then set SDR white to match your current brightness.
          </OsHint>
          <p class="hint">Tested on Windows and macOS.</p>
        </details>
      </div>
    </section>
  );
}

function VsrSection({ m, on }: { m: VsrModel; on: Pick<PopupActions, 'check' | 'slide' | 'slideEnd' | 'preset'> }) {
  const vsr = sectionState(m, 'vsr', 'batteryVsr');
  return (
    <section data-testid="vsrSection" class={vsr.class} inert={vsr.disabled}>
      <h2>Super Resolution</h2>
      <UnsupportedNote id="vsrUnsupported" why={vsr.unsupported} />
      <div class="row switch">
        <Checkbox id="vsr" label="Enable Upscale" m={m} on={on} />
      </div>
      <div class="row switch">
        <Checkbox id="batteryVsr" label="Upscale on battery" m={m} on={on} />
      </div>
      <p class="hint switch" data-testid="vsrBatteryNote">
        {offOnBattery(m, 'vsr', 'batteryVsr')
          ? 'Off while on battery. Tick Upscale on battery to keep it on.'
          : 'On battery the upscaler is plain EASU (Low), never a network.'}
      </p>
      <div class="dim" inert={vsr.off}>
        <div class="row">
          <label class="name" for="preset">
            Upscaler (plugged in)
          </label>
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
        <p class="hint">
          AI adds detail with a small neural network on the brightness channel and only kicks in when the picture is
          scaled up by more than 1.3{'×'}. Colour still comes from EASU, except with Lite, which filters colour itself.
          The Status section below shows what Auto picked and why.
        </p>
        <Slider id="sharpness" label="Sharpness" m={m} on={on} />
        <Slider id="cleanup" label="Source clean-up (deblock/denoise)" m={m} on={on} />
      </div>
    </section>
  );
}

function StatusSection({ m }: { m: Pick<PopupModel, 'power' | 'status'> }) {
  return (
    <section>
      <h2>Status</h2>
      <div id="status">
        <StatusLines blocks={m.status} />
      </div>
      <div data-testid="powerStatus">
        <StatusLines blocks={m.power} />
      </div>
    </section>
  );
}

function SettingsTab({ m, on }: { m: PopupModel; on: PopupActions }) {
  return (
    <div
      class="tabpanel"
      id="tabSettings"
      role="tabpanel"
      aria-labelledby="tabBtnSettings"
      hidden={m.tab !== 'Settings'}
    >
      <GeneralSection m={m} on={on} />
      <ProfilesSection m={m} on={on} />
      <HdrSection m={m} on={on} />
      <VsrSection m={m} on={on} />
      <StatusSection m={m} />

      <button id="reset" type="button" onClick={() => on.reset()}>
        Reset to defaults
      </button>
      <div class="hint" id="saveMsg" role="status" aria-live="polite">
        {m.saveMsg}
      </div>
    </div>
  );
}

function AboutTab({ m }: { m: PopupModel }) {
  return (
    <div class="tabpanel" id="tabAbout" role="tabpanel" aria-labelledby="tabBtnAbout" hidden={m.tab !== 'About'}>
      <section>
        <h2>About</h2>
        <p class="tight">
          Universal HDR + VSR{' '}
          <span class="val" data-testid="aboutVersion">
            {m.version && `v${m.version}`}
          </span>
        </p>
        <p class="tight">
          A{' '}
          <a data-testid="aboutPublisher" href={WEBSITE} target="_blank" rel="noopener noreferrer">
            Universal Software
          </a>{' '}
          project by {AUTHOR}
        </p>
        <p class="hint flush">
          SDR-to-HDR inverse tone mapping and super resolution (EASU, MicroSR and small neural networks) for any HTML5
          video, run on your GPU with WebGPU. Nothing leaves your computer.
        </p>
      </section>
      <section>
        <h2>Links and licences</h2>
        <p class="tight">
          <a href={SOURCE} target="_blank" rel="noopener noreferrer">
            Source code and issues
          </a>
          {' · '}
          <a href={PRIVACY} target="_blank" rel="noopener noreferrer">
            Privacy
          </a>
          {' · '}
          <a href={WEBSITE} target="_blank" rel="noopener noreferrer">
            Website
          </a>
        </p>
        <p class="hint flush">
          Mozilla Public License 2.0. Includes AMD FidelityFX FSR 1 (MIT); see THIRD_PARTY_NOTICES in the source.
        </p>
      </section>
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

export function PopupView({ m, on }: { m: PopupModel; on: PopupActions }) {
  const tabs: Tab[] = ['Settings', 'About'];
  return (
    <>
      <h1>Universal HDR + VSR</h1>
      <div class="tabs" role="tablist">
        {tabs.map((t) => (
          <button
            type="button"
            role="tab"
            id={`tabBtn${t}`}
            aria-controls={`tab${t}`}
            aria-selected={m.tab === t ? 'true' : 'false'}
            tabIndex={m.tab === t ? 0 : -1}
            key={t}
            onClick={() => on.tab(t)}
            onKeyDown={(e) => tabKey(e, tabs, m.tab, on)}
          >
            {t}
          </button>
        ))}
      </div>
      <SettingsTab m={m} on={on} />
      <AboutTab m={m} />
    </>
  );
}
