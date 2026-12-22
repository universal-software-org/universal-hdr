# Power use

What the extension costs in power, how to measure it, and what was tried to cut it. Numbers come from a desktop machine with a discrete GPU and an Intel laptop with an integrated GPU and an NPU (Windows Chrome under WSL). Treat them as relative costs, not absolute ones.

## Summary

- **Cost:** on the desktop GPU the SDR to HDR step costs about +4 W over a plain `<video>`, and the upscaler tiers add +1 W (Low) to +20 W (Max) on top. Full table in [What each feature costs](#what-each-feature-costs).
- **Where the SDR to HDR cost sits:** previously in two full-size `rgba16float` passes running even when VSR was off (about +0.8 W even with trivial shaders). With VSR off, the web host now uses a single-pass direct path (`fs_final_direct`, plus a 10 Hz 128×72 `fs_thumb` + `cs_hist` pass when Adaptive HDR is on) with no full-size intermediate `mid` texture, a canvas backing store capped to native video resolution (so the OS compositor handles display scaling in hardware), and a 4-tap symmetric stochastic wide de-band ring. On an Intel Arc B390 laptop (1080p30 at 2721 px, five alternated rounds), this cut HDR-only GPU power overhead by 41% (`+0.63 ± 0.06 W` to `+0.38 ± 0.02 W` `gfx`) and cut the remaining overhead above the irreducible 1-tap WebGPU HDR canvas floor (`+0.26 W` `gfx`) by 68%. The HDR tone-map math itself costs about `+0.01 W`.
- **Tone map as a 3D LUT:** shipped for the web host only. It cut the final pass by 40% in GPU time but power by only about 0.3 W. The desktop host (`shared/prelude_texture.wgsl`) still evaluates the grade directly, so a host built on the shared shaders gets no power change from it.
- **Canvas:** presenting a bare canvas cost about nothing on the second desktop setup, for every canvas format Chrome offered. Only `rgba16float` can carry HDR there.
- **NPU offload:** not worth building. On an Intel laptop the NPU used about 40% less power than the vendor runtime's GPU backend, but our own WebGPU shaders were about as efficient as the NPU on Medium and more efficient on High, before a browser NPU path adds copies and a frame of delay. Not measured: Apple's Neural Engine and older Intel parts.
- **VSR compute SIMD32 `f16`, fused final pass, and 32×8 tile sparsity:** on `shader-f16` GPUs, the neural tiers now share a source-size `rgb10a2unorm` YCbCr prepass (`fs_ycc_prepass`), drop the 33 MB `mid` texture and 12-tap EASU chroma pass (rendering directly via `fs_final_ai_r16` / `fs_final_micro` and reusing 10 Hz `fs_thumb` for Adaptive HDR), run per-layer SIMD32 `f16` compute shaders with baked literals and 32×8 static/flat tile skipping for Medium/High/Max, and run an `f16` baked-literal luma pass (`fs_micro_luma_12`) for Lite. On an Intel Arc B390 laptop (1080p30 → 2721 px, alternated rounds on `film`), this cut incremental GPU power over `hdr` by **2.2×–2.9×** across every neural tier (Lite `+1.42 → +0.65 W`, cheaper than plain EASU `+0.79 W`; Medium `+3.05 → +1.16 W`; High `+6.47 → +2.26 W`; Max `+15.27 → +5.95 W`), dropping further to `+0.45`–`+1.32 W` on static/UI `screen` footage. Full table in [VSR compute SIMD32 `f16`, fused final pass, and 32×8 tile sparsity](#vsr-compute-simd32-f16-fused-final-pass-and-328-tile-sparsity-intel-arc-b390).
- **Other ideas:** fragment `shader-f16` (0.71× slower on Xe3), fused multi-layer tiled compute (recomputes borders), Winograd F(2,3) (register spills on Xe3), and untrained int8 `dot4I8Packed` (lost `-0.075 dB` mean / `-0.26 dB` worst on High) were all rejected.

## How to measure

Run on a quiet machine, on AC power, with the display at a fixed brightness.

- **Extension runs:** `tools/power-auto/run.mjs` builds the extension, starts one Chrome with a throwaway profile, loads the extension over the DevTools protocol, plays a looping 1080p30 clip and switches settings through the extension's storage for each label (8 s warm-up, 25 to 30 s sampling). `tools/power-test.mjs` does the same by hand.
- **Labels:** `disabled` (plain `<video>`), `passthru` (canvas and the two passes, no HDR conversion), `hdr` (SDR to HDR, no upscaler), and a preset name. Measuring SDR to HDR and VSR separately keeps each change credited to the right part.
- **Power source (`--gpu`):** an `nvidia-smi` index, `intel` (Windows Energy Meter: package power, which includes the NPU; Windows must run Chrome on that GPU under Settings, Display, Graphics, chrome.exe, Power saving), or `mac` (macOS `powermetrics`, CPU + GPU + Neural Engine, needs `sudo -n`). Use `CHROME_ARGS` to pass extra Chrome switches.
- **Compare totals, not one device.** Moving work to another unit can look like a saving on the unit that lost it, and a GPU-only counter cannot see CPU or NPU work. For desktops add a wall or USB-C meter, for laptops the battery discharge rate.
- **Noise:** the baseline drifts by 1 to 2 W between sessions, so every figure is a delta against a baseline from the same run. `--repeats N` runs every label N times with the order reversed every other round, reports each delta over the first label of the same round, and says `above noise` or `within noise` (more than two standard errors, at least 3 rounds). A single run is not a result.
- **Equal quality:** `--db label=dB,...` adds W per dB from `tools/vsr-harness.mjs` gains, so an offload is compared with the path it replaces at the same quality.
- **GPU time per stage:** set `localStorage['uhdr-timing']` on the page (start Chrome with `--enable-webgpu-developer-features` for sub-millisecond stages, otherwise timestamps are rounded to 100 us). The content script logs the mean AI (prepass and network), resample (EASU, or Lite's prepass and luma network; the AI presets have none), final pass and total times every 60 measured frames (`tools/power-auto/run.mjs --timing` collects them per preset). The total is AI + resample + final only: the 10 Hz thumbnail and scene-statistics passes (`fs_thumb`, `cs_hist`, `cs_stats`) and tone-LUT rebuilds are not timed. Power should fall with GPU time; if it does not, the work moved rather than shrank.
- **Test clip:** a generated ffmpeg test pattern (`testsrc2`) shown at 2721 px wide (1080p at 1.4x). It is cheap to decode, so absolute watts differ from real footage; compare rows within one table only.

## What each feature costs

Watts over the extension being off (plain `<video>`), desktop discrete GPU, 1080p30 shown at 1.4x, four alternated rounds.

| Feature                                | Cost            | Notes                                                                                                                                                                                                                  |
| -------------------------------------- | --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Canvas on screen, cleared              | about 0 to +2 W | +2.1 W in the first run, about 0 W (within noise) on a second setup, for every canvas format Chrome offered. It depends on the machine and display, for example whether the plain video gets a hardware overlay plane. |
| Importing the video frame              | about +0 W      |                                                                                                                                                                                                                        |
| Upscale pass + final pass (`passthru`) | +3.2 W          | Two full-size `rgba16float` passes.                                                                                                                                                                                    |
| SDR to HDR (`hdr`)                     | +3.8 W          | Measured with the source clean-up pass (then on by default, since removed) and the adaptive stage; the conversion itself is about +0.4 W over `passthru`.                                                              |
| Low (plain EASU)                       | about +4.4 W    | +0.6 W over `hdr`.                                                                                                                                                                                                     |
| Lite (one pass in place of EASU)       | about +5.2 W    | +1.4 W over `hdr`. Less certain; its cost grows with the output size (2x to 4K is about twice the 1.4x cost), unlike Medium's, which is fixed by the source size.                                                      |
| Medium                                 | +8.8 W          | +5.0 W over `hdr`.                                                                                                                                                                                                     |
| High                                   | about +12.0 W   | +8.2 W over `hdr`.                                                                                                                                                                                                     |
| Max                                    | about +23.7 W   | +19.9 W over `hdr`.                                                                                                                                                                                                    |

Totals marked "about" are `hdr` plus the tier's increment over `hdr`, which was measured in separate runs (and agreed within 0.1 W for Medium), so they carry about 1 to 2 W of error. The cost does not grow smoothly with network size: a light network can stay at the GPU's idle clocks, while a heavier one pushes it to boost clocks, which is why Medium is much cheaper than High.

On the Intel laptop (integrated GPU, package power, 3 alternated rounds) `hdr` was +1.8 W, Medium +4.2 W and High +7.2 W over the extension off, so the upscaler networks alone cost about +2.4 W (Medium) and +5.4 W (High) there.

## Where the final pass spends its time

GPU time of the final pass from the per-stage timer (desktop GPU, test clip at 2721 px wide, mean of two runs of six samples). Each row removes one stage from the build with the tone-map LUT:

| Variant                                                         | Final pass |
| --------------------------------------------------------------- | ---------- |
| Tone map evaluated per pixel (before the LUT)                   | 1.09 ms    |
| Tone map from the LUT (current)                                 | 0.65 ms    |
| Without the wide-ring de-band gather (20 taps on bright pixels) | 0.43 ms    |
| Without any de-band                                             | 0.41 ms    |
| Without RCAS                                                    | 0.63 ms    |
| Without dither                                                  | 0.64 ms    |
| Without the tone map (LUT lookup and luma gain removed)         | 0.55 ms    |

Measured as power instead (`hdr` over the extension off, five alternated rounds each, sd 0.3 to 0.6 W; a separate session whose totals ran lower than the table above, so compare within this set only): current build +2.0 W, without the wide-ring gather +1.8 W, without any de-band +1.7 W, without RCAS +1.9 W, without the tone map +1.8 W. No single stage is distinguishable from noise.

In the same kind of session `passthru` was +1.9 W; with both passes reduced to one texture read it was +0.8 W, with only the final pass trivial +0.8 W and with only the upscale pass trivial +1.5 W. So the cost is the full-size passes running at all (about a 0.8 W floor), and the HDR conversion on top of `passthru` is only about +0.4 W.

Power does not follow GPU time linearly: about 2 W per ms when whole passes are removed, about 0.7 W per ms for the LUT, probably because of GPU clock states. At 30 fps the final pass is on the GPU for about 2% of the time, so trimming stages is not worth the quality cost. The structural options left are fusing the upscale and final pass (saves the intermediate texture round trip, at most about 0.4 to 0.8 W by these numbers) or doing less work per frame.

### Single-pass direct HDR and irreducible floor (Intel Arc B390)

Measured on an Intel Arc B390 laptop (Windows Edge under WSL, `tools/power-auto/run.mjs` methodology, Intel RAPL `PKG`/`PP0`/`PP1`, 1080p30 shown at 2721 px):

- **Irreducible WebGPU HDR canvas floor** (3 alternated rounds, 1920×1080 `rgba16float` `srgb-linear` extended canvas):
  - `disabled` (plain `<video>`, hardware MPO plane): `0.053 W` `gfx`, `0.000 ms`
  - Bare `rgba16float` canvas cleared at 30 fps (no video import, no shader): `0.241 W` `gfx` (`+0.188 W` `gfx`, plus ~`0.25–0.30 W` uncore/DWM)
  - 1-tap `importExternalTexture` copy (no HDR math, no de-band): `0.315 W` `gfx` (`+0.262 W` `gfx`, `0.357 ms`)
  - 1-tap HDR (dither + black floor + 65³ 3D LUT + `tone_ratio`): `0.324 W` `gfx` (`+0.271 W` `gfx`, `0.435 ms` — the HDR math itself is `+0.009 W`)
- **Before vs after** (5 alternated rounds in one browser session, `disabled` vs old 2-pass `main` at 2721×1531 vs new single-pass `direct` at 1919×1080):
  - GPU (`PP1`): `+0.63 ± 0.06 W` → **`+0.38 ± 0.02 W`** (`-0.26 ± 0.08 W`, `-41%`; `-68%` of everything above the `+0.26 W` 1-tap floor)
  - GPU pass time (`uhdr-timing`): `1.096 ms` (final pass alone, plus EASU pass + `mid` target + 30 Hz compute) → **`0.735 ms`** total
  - Quiet-round total package (`PKG`): `+1.51 W` → **`+0.59 W`** (`-0.92 W`, `-61%`, including `-0.24 W` uncore/memory from dropping the 33 MB `mid` texture and halving the swapchain). Package power across all 5 rounds had high CPU variance from Windows background tasks (`sd 5.3–5.8 W`), so `PP1` (`gfx`) and quiet-round deltas carry the signal.

### VSR compute SIMD32 `f16`, fused final pass, and 32×8 tile sparsity (Intel Arc B390)

The neural tiers (`medium`, `high`, `max`, and `lite` on `shader-f16` devices; without `shader-f16`, Lite keeps its original single pass into `mid`) now run on a shared `rgb10a2unorm` YCbCr prepass (`fs_ycc_prepass`, single hardware-filtered external-texture read per source pixel), eliminates the 33 MB `rgba16float` `mid` texture and 12-tap EASU chroma pass (reusing the 10 Hz `fs_thumb` path for Adaptive HDR), and renders straight to the canvas (`fs_final_ai_r16` / `fs_final_micro`). On `shader-f16` devices:

- **Doublers (`medium`, `high`, `max`):** per-layer `@workgroup_size(32, 8) @subgroup_size(32)` compute shaders with 34×10 shared-memory halos and baked `vec4<f16>` weight literals (`src/content/aicompute.ts`) writing 2W×2H `r16float` luma (`texture-formats-tier1`), plus tile-only 1-pixel/thread classification + 3×3 summary dilation + 3-bit 2D uniform early-out (`SKIP` bit-identical static tiles, `FLAT` ≤ 3/255 tiles to bicubic, `NET` active tiles). Unlike the earlier fragment `shader-f16` experiment (which was 0.71× slower on Xe3), compute SIMD32 `f16` with baked literals ran **2.87× faster** than the fragment baseline (`1.249 ms` vs `3.582 ms` per 16→16 layer at 1080p, against a `0.637 ms` DRAM I/O floor).
- **Lite (`micro12`):** `f16` baked-literal luma pass (`fs_micro_luma_12`) with 4 `textureGather` calls, flat-window early-out (`≤ 3/255`), and `f32` final accumulation into an output-size `r16float` target (8.3 MB vs 33 MB `mid`), finished by `fs_final_micro`.
- **Measured on Intel Arc B390** (Windows Edge under WSL, `tools/power-auto/run.mjs --gpu intel --timing`, 1080p30 → 2721×1531, alternated rounds; every neural tier `above noise` on `PP1` `gfx W` over `hdr`):

| Tier (gain @ 1.4x)  | Baseline `film` `dGfx` |   Final `film` (5 rds) |  Final `anime` (5 rds) |   Final `news` (3 rds) |  Final `sport` (3 rds) | Final `screen` (5 rds) | Reduction (`film`) |
| ------------------- | ---------------------: | ---------------------: | ---------------------: | ---------------------: | ---------------------: | ---------------------: | -----------------: |
| `low` (EASU)        |      +0.81 W (4.60 ms) |      +0.79 W (4.49 ms) |                      — |                      — |                      — |                      — |                  — |
| `lite` (+0.69 dB)   |      +1.42 W (6.72 ms) |  **+0.65 W** (4.14 ms) |  **+0.60 W** (4.15 ms) |  **+0.62 W** (3.96 ms) |  **+0.65 W** (4.13 ms) |  **+0.45 W** (3.58 ms) |           **2.2×** |
| `medium` (+0.91 dB) |     +3.05 W (10.63 ms) |  **+1.16 W** (8.58 ms) |  **+1.11 W** (8.48 ms) |  **+1.14 W** (8.29 ms) |  **+1.20 W** (8.84 ms) |  **+0.59 W** (5.39 ms) |           **2.6×** |
| `high` (+1.15 dB)   |     +6.47 W (14.52 ms) | **+2.26 W** (10.24 ms) | **+1.98 W** (10.71 ms) |  **+2.20 W** (9.73 ms) |  **+2.61 W** (9.65 ms) |  **+0.74 W** (5.79 ms) |           **2.9×** |
| `max` (+1.29 dB)    |    +15.27 W (22.52 ms) | **+5.95 W** (12.43 ms) | **+5.62 W** (12.33 ms) | **+4.96 W** (13.48 ms) | **+5.83 W** (13.81 ms) |  **+1.32 W** (7.01 ms) |           **2.6×** |

Reduction is baseline over final on the same `film` clip. `screen` gains further from skipping static tiles and sending flat ones to bicubic, but has no baseline of its own, so no factor is given for it.

- **Quality & accuracy:** real-GPU `tools/ai-browser-check` confirms golden/compute max error `≤ 0.0037` across all doublers (`≤ 0.00041` on `micro12`) on the test images (up to `0.0093` for compute against the fragment passes on random noise), bit-identical sparse vs. dense output across 20 changing frames, and 4:2:0 video RGB PSNR equal to or better than baseline (`+0.07` to `+0.15 dB` at 1.4x–2.0x, `-0.02` to `-0.03 dB` at 3.0x). Untrained int8 `dot4I8Packed` (3.90× faster per layer) was rejected because static-scale quantization lost `-0.075 dB` mean (`-0.26 dB` worst) on `c2f12`. Winograd F(2,3) spilled registers on Xe3 (`23–25 ms` per layer, 0.15×) and was rejected.

### Tone-map LUT

The tone map is the luma gain times a colour term that does not depend on the per-frame scene adaptation, so the web host tabulates the colour term in a 65^3 `rgba16float` table (about 2.2 MB per overlay), rebuilt only when saturation, strength or the HDR flag change. The desktop host still evaluates the grade directly. Error against the exact math (`tools/lut-harness.mjs`), relative to the brightest channel: mean 0.07%, p99 0.5%, p99.9 3.6%, and up to about 18% on fully saturated colours at the gamut edge. The effect on power was about -0.3 W (`hdr` +2.4 W to +2.1 W, six alternated rounds each).

## NPU and Neural Engine gate

Before building a WebNN backend, check that a dedicated unit really beats the GPU on total power with our own networks. `tools/npu-check/` runs the same weights outside the browser:

1. `export_onnx.py` rebuilds the ONNX graph of a model in `shared/ai/models.json` from its shader blob (checked against `scripts/ai_ref.py` to about 1e-7 for all three models; needs `numpy` and `onnx`).
2. `bench.py` runs it on one backend (OpenVINO `ov:CPU|GPU|NPU[:f16|f32]`, ONNX Runtime `ort:CPU|CUDA|TensorRT|DML|CoreML-ANE|CoreML-GPU|CoreML-ALL`) paced at video rate, and reports fps, latency, late frames and the PSNR of its output against the fp32 CPU output (the quality cost of fp16 or int8 units).
3. `run.mjs` runs the backends in alternated rounds against an idle baseline while sampling power, prints the same paired-delta table as the extension runs, and compares each backend with `--ref` in total power. The verdict also requires no more late frames than the reference.

```
node tools/npu-check/run.mjs --gpu intel --labels idle,ov:GPU,ov:NPU --model c2f12 --rounds 5 --python python
node tools/npu-check/run.mjs --gpu mac --labels idle,ort:CoreML-GPU,ort:CoreML-ANE --model c2f12 --rounds 5
```

Notes:

- **Sampler:** use `--gpu intel` or `--gpu mac`, not `nvidia-smi`, which shows no power at all for a CPU backend. The NPU is not reachable from WSL: run the Python side with a Windows interpreter (`--python`, `--bench`).
- **Overhead:** `--model null` runs a network with no compute and the same frame sizes, to measure the harness's own cost (frame copies, runtime, Python) so it can be subtracted.
- **Residual bicubic:** use `--bench-args --no-resize`. That op takes about 400 ms per 1080p frame on the NPU and would stay on the GPU resample in a real design.

Result on an Intel laptop (integrated GPU and NPU), OpenVINO, 1080p luma to 2x at 30 fps, package power over idle, five alternated rounds each (sd 0.1 to 0.2 W). "Network alone" is the run minus the null run (about +3.2 W on the GPU and +3.1 W on the NPU):

| Network       | Vendor-runtime GPU, network alone | NPU, network alone | Our WebGPU shaders (over `hdr`, 3 rounds) |
| ------------- | --------------------------------- | ------------------ | ----------------------------------------- |
| c1f8 (Medium) | +3.8 W                            | +2.3 W             | +2.4 W                                    |
| c2f12 (High)  | +11.4 W                           | +6.9 W             | +5.4 W                                    |

The NPU used about 40% less power than the vendor runtime's GPU backend at the same quality (PSNR against fp32 within 0.7 dB), but our own shaders are about as efficient as the NPU on Medium and more efficient on High. At High the NPU also fell just short of 30 fps (27.4 against 28.7 for the GPU). So the NPU did not beat the shaders it would replace, and that is before a browser path adds its own copies and a frame of delay.

Not measured: older Intel parts with a less efficient integrated GPU, and the Apple Neural Engine (run `--gpu mac` with `ort:CoreML-ANE`). The shader numbers have fewer rounds than the NPU numbers.

## Tried, did not help

- **Compute-shader network (fused layers):** a prototype for Medium (all four layers in one dispatch per 16x16 tile, features in workgroup memory as packed fp16, output identical to the four-pass version). It was slightly slower (1.06 ms against 0.89 ms per 1080p frame) and took minutes to compile: the network is limited by arithmetic, not memory traffic, and tiling recomputes the overlapping borders (about 1.4x the work). Power of the network alone tracks its GPU time (measured with the passes run at 30 fps outside the browser), so only less work per frame helps: a smaller network, fewer frames, or faster math.
- **fp16 network (`shader-f16`):** built and measured on an Intel integrated GPU (layer passes in half precision, weights packed two halves per word, feature maps still `rgba16float`, output within 0.001 of the reference). Package power over `hdr` with the upscaler off, three paired runs with the order alternated:

  | Tier   | fp32           | fp16           | Graphics power, fp32 to fp16 |
  | ------ | -------------- | -------------- | ---------------------------- |
  | Medium | +2.0 to +2.3 W | +1.8 to +2.4 W | 3.0 to 3.0 W                 |
  | High   | +5.7 to +5.9 W | +5.0 to +5.7 W | 6.6 to 6.0 W                 |
  | Max    | +14.2 W        | +14.3 W        | 15.1 to 15.1 W               |

  Only High moved, by about 0.5 W (about 9% of its graphics power), close to the 0.5 to 1.3 W noise of a run. It also needs a second shader module (about 130 KB more in the content script), and the Max pipelines took 7.5 s to build with fp16 against 0.9 s. Dropped. Untested on AMD and Apple GPUs, where fp16 may help more.

- **Fusing the upscale and final pass:** not built. The two passes cost about +2.6 W together in an early run, so fusing would save about 1 W at best, and only with adaptive HDR and the network off.

## Knowing whether the machine is on battery

On battery the popup's battery settings apply in place of the usual ones (`applyPower` in `src/shared/power.ts`, global, not per monitor):

- **Upscale on battery** (off by default, in the Super Resolution section): with it off, no upscaler runs on battery. With it on, the upscaler on battery is always plain EASU (Low), never a network.
- **SDR to HDR on battery** (on by default, in the HDR section): with it off, the HDR conversion is off on battery.

With HDR and the upscaler both off (by their own switches, or on battery by their battery switches) the extension leaves videos alone, as if it were disabled: a pass that changes neither would only cost power. So turning both battery switches off means "do not run on battery"; there is no separate switch for it. A stored setting from the older **Run on battery** switch, if it was off, turns both battery switches off.

A battery switch only turns its part off; it never turns on what the main switch (Enable SDR to HDR, Enable Upscale) has off. While it applies, the popup dims that section and says so.

A plug or unplug re-applies the settings on the open pages (the overlays are removed or brought back as needed), but the GPU adapter stays the one picked when the page started. The state comes from, in order:

1. The **Power** setting in the popup, when it is set to Plugged in or On battery.
2. The optional companion app, when connected ([companion.md](companion.md)).
3. `navigator.getBattery()`. Brave and Firefox remove it, so there Auto cannot tell without 1 or 2. An unknown state is treated like battery (the battery settings apply): a laptop that cannot be told from a desktop should not run the heavy networks, and a desktop user picks Plugged in. The GPU adapter request is unchanged for an unknown state (high-performance), because a low-power request would send a desktop with an integrated GPU to the weaker one.

The wire format, registration and what is stored are in [companion.md](companion.md).

## Caveats

- **High idle floor:** the desktop GPU idled at about 98 W (it stayed in its top performance state with full memory clock; the cause was not found, and it sits on a x4 PCIe link, probably an external dock). The extension's costs are measured on top of that state, and a card that idles lower may pay more when the extension first wakes it. Totals differed by 1 to 2 W between sessions (for example `hdr` +3.8 W against +2.0 W), so quote deltas from one run only. The Intel laptop numbers come from package counters.
- One or two machines, one display each, one synthetic clip. Real footage, other GPUs (especially laptops and Apple silicon) and other resolutions will differ.
- Power from `nvidia-smi` covers the whole GPU, including Chrome's own compositing and anything else running.
- Auto picks by dB per extra GPU work (`src/content/autotable.ts`): the gain of each tier over EASU at 1.4x, 2x and 3x, its cost computed from the model shape (without the removed EASU resample on doublers), and one minimum efficiency per power state (`LAMBDA`, scaled by `FAST_F16_FACTOR = 0.4` on `shader-f16` devices to match the ~2.5–3× GMAC/s-per-W gain); a plugged-in integrated GPU uses the stricter battery `LAMBDA` (and lifts the Lite cap up to High when `shader-f16` is available, while battery stays capped at Lite). `node scripts/auto-map.mjs` prints what it picks for each source size, frame rate, scale, power state and `shader-f16` capability.
