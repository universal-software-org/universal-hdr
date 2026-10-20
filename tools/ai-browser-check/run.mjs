// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Runs the extension's AI upscaler (src/content/ai.ts + the real shared WGSL) in a real Chrome and checks it:
//   - the WGSL (and, where the adapter has shader-f16, its fp16 variant) compiles in the browser (Tint) and the AI pipelines build,
//   - six output pixels per model match the golden values from `python3 scripts/ai_ref.py --write-golden` (shared/ai/golden.json) (tolerance 0.01),
//   - prints ms/frame for 1080p -> 4K.
// Usage (WSL with Windows Chrome; WebGPU needs a real GPU):  node tools/ai-browser-check/run.mjs
// Env: CHROME = path to chrome.exe (default: /mnt/c/Program Files/Google/Chrome/Application/chrome.exe).
// Uses a throwaway profile under the Windows temp dir; never touches your own Chrome profile.
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { readAiWeightsBase64, readWgsl, readWgslF16 } from '../../scripts/build-ext.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const chrome = process.env.CHROME || '/mnt/c/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 8765;

const plugin = {
  name: 'virtual',
  setup(b) {
    b.onResolve({ filter: /^virtual:(wgsl|wgsl-f16|ai-weights)$/ }, (a) => ({ path: a.path, namespace: 'v' }));
    b.onLoad({ filter: /.*/, namespace: 'v' }, (a) => ({
      contents: `export default ${JSON.stringify(a.path === 'virtual:wgsl' ? readWgsl() : a.path === 'virtual:wgsl-f16' ? readWgslF16() : readAiWeightsBase64())};`,
      loader: 'js',
    }));
  },
};

const winTemp = execFileSync('cmd.exe', ['/c', 'echo %TEMP%'], { encoding: 'utf8' }).trim();
const wslTemp = execFileSync('wslpath', ['-u', winTemp], { encoding: 'utf8' }).trim();
const dir = path.join(wslTemp, 'uhdr-ai-check');
fs.mkdirSync(dir, { recursive: true });
await build({
  entryPoints: [path.join(here, 'harness.ts')], outfile: path.join(dir, 'harness.js'),
  bundle: true, format: 'iife', target: 'chrome120', plugins: [plugin], logLevel: 'warning',
});
fs.writeFileSync(path.join(dir, 'index.html'), '<!doctype html><meta charset=utf-8><body><script src="harness.js"></script>');

const result = new Promise((resolve) => {
  const srv = http.createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => { res.end(); srv.close(); resolve(body); });
  }).listen(PORT, '0.0.0.0');
});

const profile = `${winTemp}\\uhdr-ai-check-profile`;
const child = spawn(chrome, [
  '--headless=new', '--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--no-first-run', `--user-data-dir=${profile}`,
  `file:///${winTemp.replace(/\\/g, '/')}/uhdr-ai-check/index.html`,
], { stdio: 'ignore' });
const timer = setTimeout(() => { console.error('timed out waiting for the browser'); cleanup(); process.exit(2); }, 120000);

function cleanup() {
  clearTimeout(timer);
  child.kill();
  try {
    execFileSync('powershell.exe', ['-NoProfile', '-Command',
      "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*uhdr-ai-check-profile*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"]);
  } catch (_) { /* best effort */ }
}

const text = await result;
cleanup();
console.log(text);
const err = /GOLDEN_MAX_ERR ([0-9.]+)/.exec(text);
if (/ERROR:|UNCAPTURED:|wgsl error/.test(text) || !err || Number(err[1]) > 0.01) {
  console.error('FAILED');
  process.exit(1);
}
console.log('OK');
process.exit(0);
