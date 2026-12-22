// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Automated GPU power per VSR preset (WSL + Windows Chrome, NVIDIA): builds the extension, starts ONE Chrome with a throwaway profile and the
// extension loaded, plays a looping 1080p clip, switches the preset through the extension's storage over the DevTools protocol and samples
// nvidia-smi for each. Prints the same table as tools/power-test.mjs. Nothing touches your own Chrome profile; Chrome is closed at the end.
//
// Usage: node tools/power-auto/run.mjs [--clip file.mp4] [--dst-width 2721] [--seconds 30] [--warmup 8] [--labels off,low,medium,high,max]
//        labels also: disabled (extension off), passthru (canvas, no HDR), hdr (= off)
//        [--csv out.csv] [--gpu 0] [--repeats 3] [--db low=2.1,medium=3.4] [--timing]
// --timing: also report the mean GPU ms per stage (ai / resample / final / total) for each label, from the content script's `uhdr-timing` log
//        (starts Chrome with --enable-webgpu-developer-features). Logs every 60 measured frames, so use --seconds 5 or more.
// --repeats N: run all labels N times, the order reversed every other round, and report each label's delta over the first label of the same
//        round with a within-noise check (an offload is only credited with a saving above that noise). Default 1 (the plain table).
// --db: quality gain of a label over the first one in dB (from tools/vsr-harness.mjs); adds a W per dB column to the repeats table.
// --gpu: the nvidia-smi GPU index, `mac` for macOS powermetrics (needs `sudo -n`; combined CPU + GPU + ANE power), or `intel` to read the Windows Energy Meter (RAPL) counters of an Intel SoC instead (package power with its
//        graphics and CPU parts; Windows then has to run Chrome on that GPU: Settings > Display > Graphics > chrome.exe > Power saving).
// --clip: a 1080p SDR clip (default: a generated ffmpeg test pattern, which is cheap to decode but fine for comparing presets).
// --ext: a built extension folder to test instead of building the working tree (to compare against an older build).
// --dst-width: on-screen video width in device pixels (default 2721 = 1080p at 1.4x). Needs a display at least that big for a fair result.
// Env: CHROME = path to chrome.exe (default: /mnt/c/Program Files/Google/Chrome/Application/chrome.exe).
//      CHROME_ARGS = extra Chrome switches, space separated (e.g. `--force_low_power_gpu` to run on the integrated GPU for --gpu intel).
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  collect,
  printRepeatTable,
  printTable,
  sampleOnce,
  sleep,
  stopSamplers,
  summarize,
  writeCsv,
} from '../power-lib.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : dflt;
};
const seconds = Number(arg('seconds', 30));
const warmup = Number(arg('warmup', 8));
const dstWidth = Number(arg('dst-width', 2721));
const labels = arg('labels', 'off,low,medium,high,max')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);
const csvPath = arg('csv', '');
const gpu = arg('gpu', '0');
const timing = process.argv.includes('--timing');
const repeats = Number(arg('repeats', 1));
const dbGain = Object.fromEntries(
  arg('db', '')
    .split(',')
    .filter(Boolean)
    .map((kv) => {
      const [k, v] = kv.split('=');
      return [k, Number(v)];
    }),
);
const chrome = process.env.CHROME || '/mnt/c/Program Files/Google/Chrome/Application/chrome.exe';
const HTTP_PORT = 8766;
const CDP_PORT = 9223;
if (!(seconds > 0) || !(warmup >= 0) || !(dstWidth > 0) || !labels.length || !(repeats >= 1))
  throw new Error('bad arguments (see the header of this file)');
sampleOnce(gpu); // fail early if nvidia-smi is missing

const winTemp = execFileSync('cmd.exe', ['/c', 'echo %TEMP%'], { encoding: 'utf8' }).trim();
const wslTemp = execFileSync('wslpath', ['-u', winTemp], { encoding: 'utf8' }).trim();
const profile = `${winTemp}\\uhdr-power-profile`;
const extWin = `${winTemp}\\uhdr-power-ext`;
const extWsl = path.join(wslTemp, 'uhdr-power-ext');
const profileWsl = path.join(wslTemp, 'uhdr-power-profile');
fs.rmSync(profileWsl, { recursive: true, force: true });

// The extension, copied somewhere Windows Chrome can read.
const extSrc = arg('ext', '') ? path.resolve(arg('ext', '')) : path.join(root, '.output/chrome-mv3'); // --ext: an already built extension folder (e.g. an older build to compare)
if (!arg('ext', '')) execFileSync('npx', ['wxt', 'build'], { cwd: root, stdio: 'inherit' });
fs.rmSync(extWsl, { recursive: true, force: true });
fs.cpSync(extSrc, extWsl, { recursive: true });

// The clip (served over http: content scripts do not run on file:// without a switch the user has not set).
let clip = arg('clip', '');
if (!clip) {
  clip = path.join(os.tmpdir(), 'uhdr-power-clip-1080p30.mp4');
  if (!fs.existsSync(clip)) {
    const r = spawnSync(
      'ffmpeg',
      [
        '-v',
        'error',
        '-f',
        'lavfi',
        '-i',
        'testsrc2=size=1920x1080:rate=30',
        '-t',
        '30',
        '-pix_fmt',
        'yuv420p',
        '-c:v',
        'libx264',
        '-preset',
        'veryfast',
        '-crf',
        '20',
        '-y',
        clip,
      ],
      { stdio: 'inherit' },
    );
    if (r.status !== 0) throw new Error('ffmpeg could not make the test clip');
  }
}
// The content script reads the timing switch from the page's localStorage when it takes its GPU device, so it is set by the page itself.
const timingScript = `<script>localStorage.${timing ? "setItem('uhdr-timing', '1')" : "removeItem('uhdr-timing')"}</script>`;
const page = `<!doctype html><meta charset=utf-8>${timingScript}<style>html,body{margin:0;background:#000;overflow:hidden}</style>
<video id=v src="/clip.mp4" muted loop autoplay playsinline></video>
<script>const v=document.getElementById('v');v.style.width=(${dstWidth}/devicePixelRatio)+'px';const go=()=>v.play().catch(()=>{});v.addEventListener('canplay',go);v.addEventListener('pause',go);go();setInterval(()=>{if(v.paused)go();},1000);</script>`;
const server = http
  .createServer((req, res) => {
    if (req.url === '/' || req.url === '/index.html')
      return void res.writeHead(200, { 'content-type': 'text/html' }).end(page);
    if (req.url !== '/clip.mp4') return void res.writeHead(404).end();
    const size = fs.statSync(clip).size;
    const m = /bytes=(\d*)-(\d*)/.exec(req.headers.range || '');
    const start = m && m[1] ? Number(m[1]) : 0;
    const end = m && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
    res.writeHead(m ? 206 : 200, {
      'content-type': 'video/mp4',
      'accept-ranges': 'bytes',
      'content-length': end - start + 1,
      ...(m ? { 'content-range': `bytes ${start}-${end}/${size}` } : {}),
    });
    fs.createReadStream(clip, { start, end }).pipe(res);
  })
  .listen(HTTP_PORT, '0.0.0.0');

// One Chrome, throwaway profile, extension loaded, DevTools port open (WSL mirrored networking: localhost is shared).
const child = spawn(
  chrome,
  [
    `--user-data-dir=${profile}`,
    `--remote-debugging-port=${CDP_PORT}`,
    `--remote-allow-origins=*`,
    '--enable-unsafe-extension-debugging', // lets the DevTools protocol load the unpacked extension (--load-extension is ignored by current Chrome)
    ...(timing ? ['--enable-webgpu-developer-features'] : []),
    ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean),
    '--no-first-run',
    '--no-default-browser-check',
    '--autoplay-policy=no-user-gesture-required',
    '--start-maximized',
    'about:blank', // the clip page is opened after the extension is loaded, so the content script is injected
  ],
  { stdio: 'ignore' },
);

let closed = false;
function cleanup() {
  if (closed) return;
  closed = true;
  server.close();
  child.kill();
  stopSamplers();
  try {
    execFileSync(
      'powershell.exe',
      [
        '-NoProfile',
        '-Command',
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*uhdr-power-profile*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
      ],
      { timeout: 30000 },
    ); // powershell has been seen to hang here
  } catch (_) {
    /* best effort */
  }
}
process.on('SIGINT', () => {
  cleanup();
  process.exit(130);
});
process.on('uncaughtException', (e) => {
  cleanup();
  console.error(e);
  process.exit(1);
});

/** A DevTools connection to the browser: call(method, params, sessionId) -> result. */
async function connect() {
  let version;
  for (let i = 0; i < 60 && !version; i++) {
    await sleep(500);
    version = await fetch(`http://localhost:${CDP_PORT}/json/version`).then(
      (r) => r.json(),
      () => null,
    );
  }
  if (!version) throw new Error('Chrome did not open the DevTools port');
  const ws = new WebSocket(version.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.onopen = res;
    ws.onerror = () => rej(new Error('DevTools connection failed'));
  });
  let nextId = 1;
  const pending = new Map();
  const listeners = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.method) for (const l of listeners) l(msg);
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.error) p.reject(new Error(`${msg.error.message} (${JSON.stringify(msg.error)})`));
    else p.resolve(msg.result);
  };
  return {
    call: (method, params = {}, sessionId) =>
      new Promise((resolve, reject) => {
        const id = nextId++;
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`${method} timed out`));
        }, 45000);
        pending.set(id, {
          resolve: (v) => {
            clearTimeout(timer);
            resolve(v);
          },
          reject: (e) => {
            clearTimeout(timer);
            reject(e);
          },
        });
        ws.send(JSON.stringify({ id, method, params, sessionId }));
      }),
    onEvent: (listener) => listeners.push(listener),
    close: () => ws.close(),
  };
}

// Labels that are not a preset name: what to switch for them. `disabled` = extension off (plain <video>), `passthru` = our canvas without the HDR
// conversion, `hdr` (alias `off`) = SDR->HDR (with the adaptive stage as saved in the settings) and no upscaling.
const LABELS = {
  disabled: { enabled: false },
  passthru: { enabled: true, hdr: false, vsr: false },
  hdr: { enabled: true, hdr: true, vsr: false },
  off: { enabled: true, hdr: true, vsr: false },
};

try {
  const cdp = await connect();
  const { id: extId } = await cdp.call('Extensions.loadUnpacked', { path: extWin });
  // The extension's service worker is where chrome.storage can be reached; it appears a moment after loading.
  let worker;
  for (let i = 0; i < 40 && !worker; i++) {
    await sleep(500);
    worker = (await cdp.call('Target.getTargets')).targetInfos.find(
      (t) => t.type === 'service_worker' && t.url.startsWith(`chrome-extension://${extId}/`),
    );
  }
  if (!worker) throw new Error('the extension loaded but its service worker never started');
  const { sessionId } = await cdp.call('Target.attachToTarget', {
    targetId: worker.targetId,
    flatten: true,
  });
  const evaluate = (expression) =>
    cdp.call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId).then((r) => {
      if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
      return r.result.value;
    });
  const set = (values) =>
    evaluate(
      `chrome.storage.local.get('uhdr').then((r) => chrome.storage.local.set({ uhdr: { ...(r.uhdr || {}), ...${JSON.stringify(values)} } }))`,
    );
  // Without this, Auto power detection can keep the neural presets from running; set before the page so the GPU is picked with it too.
  await set({ powerSource: 'plugged' });
  const { targetId } = await cdp.call('Target.createTarget', {
    url: `http://localhost:${HTTP_PORT}/`,
  });
  await cdp.call('Target.activateTarget', { targetId });

  // --timing: the content script's console lines, collected per label while sampling.
  let timings = null;
  const byLabel = new Map();
  if (timing) {
    const page = await cdp.call('Target.attachToTarget', {
      targetId,
      flatten: true,
    });
    const re = /GPU ms per frame over \d+: ai (\S+) resample (\S+) final (\S+) total (\S+)/;
    cdp.onEvent((msg) => {
      if (msg.sessionId !== page.sessionId || msg.method !== 'Runtime.consoleAPICalled') return;
      const m = re.exec(msg.params.args[0]?.value ?? '');
      if (m) timings?.push(m.slice(1).map(Number)); // '-' (the stage did not run) becomes NaN
    });
    await cdp.call('Runtime.enable', {}, page.sessionId);
  }
  console.log('Chrome and the extension are up; letting the video start...');
  await sleep(6000);

  /** Warns when the overlay is not doing what the label asks for, so its numbers are not mistaken for that preset's. */
  async function checkOverlay(label) {
    if (label === 'disabled' || label.startsWith('x:')) return;
    const status = await evaluate(
      `chrome.tabs.query({ url: 'http://localhost/*' }).then(([tab]) => chrome.scripting.executeScript({ target: { tabId: tab.id }, func: () => globalThis.__uhdrStatus?.() })).then(([r]) => r.result)`,
    );
    const o = status?.overlays?.[0];
    const warn = (why) => console.log(`Warning: "${label}": ${why}`);
    if (!o) return warn(`no overlay attached (${status?.gpuError ?? status?.failures?.[0]?.reason ?? 'no status'})`);
    if (o.state !== 'running') warn(`the overlay is ${o.state}`);
    if (!LABELS[label] && label !== 'low' && o.tier === 'low')
      warn(
        `fell back to ${o.upscaler} (canvas ${o.w}x${o.h}, src ${o.srcW}x${o.srcH})${o.upscalerNote ? ` (${o.upscalerNote.text})` : ''}`,
      );
  }

  const all = [];
  const rounds = [];
  for (let round = 0; round < repeats; round++) {
    // The baseline stays first (deltas are against it); the others run in reverse on odd rounds so a slow thermal or clock drift does not favour one label.
    const order = round % 2 ? [labels[0], ...labels.slice(1).reverse()] : labels;
    const results = [];
    for (const label of order) {
      await set(
        LABELS[label] ??
          (label.startsWith('x:')
            ? { enabled: true, hdr: false, vsr: false, dbgSkip: label.slice(2) }
            : {
                enabled: true,
                hdr: true,
                vsr: true,
                preset: label,
                powerSource: 'plugged',
              }),
      );
      console.log(
        `${repeats > 1 ? `round ${round + 1}/${repeats} ` : ''}"${label}": warming up ${warmup}s, sampling ${seconds}s`,
      );
      await sleep(2000); // the content script applies the change on storage.onChanged
      await collect(warmup, gpu);
      await checkOverlay(label);
      if (timing) {
        if (!byLabel.has(label)) byLabel.set(label, []);
        timings = byLabel.get(label);
      }
      const rows = await collect(seconds, gpu);
      timings = null;
      for (const r of rows) all.push({ label, round, ...r });
      results.push(summarize(label, rows));
    }
    rounds.push(labels.map((l) => results.find((r) => r.label === l)));
  }
  const results = rounds[0];
  if (repeats > 1) printRepeatTable(rounds, dbGain);
  else printTable(results);
  if (timing) {
    const cell = (v) => String(v).padEnd(10);
    console.log(`\nMean GPU ms per frame\n${['preset', 'ai', 'resample', 'final', 'total'].map(cell).join('')}`);
    for (const label of labels) {
      const rows = byLabel.get(label) ?? [];
      const col = (i) => {
        const v = rows.map((r) => r[i]).filter(Number.isFinite);
        return v.length ? (v.reduce((x, y) => x + y, 0) / v.length).toFixed(3) : '-';
      };
      console.log([label, col(0), col(1), col(2), col(3)].map(cell).join(''));
    }
  }
  if (results.length > 1 && Math.max(...results.slice(1).map((r) => Math.abs(r.watts - results[0].watts))) < 0.2) {
    console.log(
      '\nWarning: no preset differed from the first by 0.2 W. The extension may not have applied the settings (is the video visible and playing?).',
    );
  }
  if (csvPath) writeCsv(csvPath, all);
} finally {
  cleanup();
}
process.exit(0);
