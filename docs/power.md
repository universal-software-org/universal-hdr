# GPU power use

What the extension costs in GPU power, and how to measure it. All numbers are from one desktop machine with an HDR display (Windows Chrome under WSL), so treat them as relative costs, not absolute ones.

## Method

- `tools/power-auto/run.mjs` builds the extension, starts one Chrome with a throwaway profile, loads the extension over the DevTools protocol, plays a looping 1080p30 clip and switches the settings through the extension's storage for each label. It samples `nvidia-smi` once a second (8 s warm-up, 25-30 s sampling per label).
- `tools/power-test.mjs` does the same by hand: you set each preset and press Enter.
- `--gpu intel` samples an Intel SoC instead of `nvidia-smi`: the Windows Energy Meter counters (package power with its graphics and CPU parts). Windows must run Chrome on that GPU (Settings, Display, Graphics, chrome.exe, Power saving).
- Test clip: a generated ffmpeg test pattern (`testsrc2`), shown at 2721 px wide (1080p at 1.4x). It is cheap to decode, so absolute watts differ from real footage; compare rows within one table only.
- The baseline drifts by 1 to 2 W between sessions, so every figure below is a delta against a baseline from the same run. Standard deviations were under 0.7 W except where noted.

## What each feature costs

Watts over the extension being off (plain `<video>`).

| Feature | Cost | Notes |
|---|---|---|
| Canvas on screen, cleared (float HDR canvas + Chrome compositing) | +2.1 W | The canvas replaces the video's hardware overlay plane. Unavoidable for any canvas-based design. |
| Importing the video frame | about +0 W | |
| Upscale pass + final pass | +2.6 W | Two full-size `rgba16float` passes (1.5 W and 1.7 W alone). |
| **Canvas path in total** | **+4.7 W** | |
| SDR to HDR conversion | about +1 W more (about +5.9 W in total) | Includes the default clean-up and adaptive stages. |
| Low (plain EASU) | about +6.5 W in total | +0.6 W over HDR. |
| Lite (one pass in place of EASU) | about +7.3 W in total | +1.4 W over HDR. Low's figure plus the +0.8 W Lite measured over Low in a separate Chrome run (RTX 3090, same clip at 1.4x: Low +1.3 W, Lite +2.0 W, Medium +4.5 W over off), so less certain. Its cost grows with the output size (2x to 4K is about twice the 1.4x cost), unlike Medium's, which is fixed by the source size. |
| Medium | about +10.8 W in total | +4.9 W over HDR. |
| High | about +14.1 W in total | +8.2 W over HDR. |
| Max | about +25.8 W in total | +19.9 W over HDR. |

The preset rows add each preset's gain over HDR (one run) to HDR's +5.9 W (another run), so they carry about 1 to 2 W of error. The cost does not grow smoothly with network size: a light network can stay at the GPU's idle clocks, while a heavier one pushes it to boost clocks, which is why Medium is much cheaper than High.

## Knowing whether the machine is on battery

Auto picks a lighter upscaler on battery (Lite at most). The state comes from, in order:

1. The **Power** setting in the popup, when it is set to Plugged in or On battery.
2. The optional companion app, when connected (below).
3. `navigator.getBattery()`. Brave and Firefox remove it, so there Auto cannot tell without 1 or 2. An unknown state is treated like battery (Lite at most, the battery weighting): a laptop that cannot be told from a desktop should not run the heavy networks, and a desktop user picks Plugged in. The GPU adapter request is unchanged for an unknown state (high-performance), because a low-power request would send a desktop with an integrated GPU to the weaker one.

### Companion app protocol

The extension asks for the optional `nativeMessaging` permission from the popup's Connect button and opens the host `com.universalhdr.companion`. The host sends a JSON message on connect and whenever something changes:

```json
{ "v": 1, "ac": true,
  "displays": [{ "id": "1", "name": "LG ULTRAGEAR", "primary": true, "hdr": true, "peakNits": 1000, "sdrWhiteNits": 203 }] }
```

- `ac`: true when plugged in.
- `displays`: one entry per monitor. `peakNits` is its real peak luminance and `sdrWhiteNits` the OS's SDR white level; `hdr` is whether the OS is currently showing HDR on it.
- Messages with another `v` are ignored. A host that disconnects before sending anything shows as "not installed" in the popup, and the extension retries with a growing delay (up to 5 minutes).

The app only answers extension IDs it was registered for. The sideload build (`npm run package:sideload`, which carries a fixed key) has a fixed ID, and that is the one allowed by default. A plain `npm run build` loaded unpacked gets an ID derived from its folder, a store build gets the store's ID: allow those with `uhdr-native --register <extension-id>` or the extra-ID field next to the Register button in the app. When the app refuses a connection, the popup's Companion app line shows the extension's own ID and this command.

With **Display peak preset** set to Auto, the matched monitor's `peakNits` and `sdrWhiteNits` replace the Peak and SDR white sliders (kept inside their ranges). A `sdrWhiteNits` at Windows' minimum of 80 is not trusted, because some laptops never move it off 80: the ITU reference white for the peak (about 155 nits at 702) is used instead. The monitor is matched by name, then by being primary, then by being the only one. The page's Status panel shows the power state that page actually uses and where it comes from (your setting, the companion app, the browser), because the popup's own Battery API can differ from the page's (it is missing on `http://` pages). The extension remembers the monitors from the app's last report and Auto starts from them, so a page or popup does not first show the stored values; a live report replaces them. Power is never remembered, and Disconnect forgets the monitors. If the app has never connected or the monitor is not in HDR mode, the slider values are used.

## Tried, did not help

- **Compute-shader network (fused layers):** tried as a prototype for Medium (all four layers in one dispatch per 16x16 tile, features kept in workgroup memory as packed fp16, output identical to the four-pass version). It was slightly slower (1.06 ms against 0.89 ms per 1080p frame) and took minutes to compile with FXC: the network is limited by arithmetic, not memory traffic, and tiling recomputes the overlapping borders (about 1.4x the work). Not pursued. Power of the network alone tracks its GPU time (measured with the passes run at 30 fps outside the browser), so only less work per frame helps: a smaller network, fewer frames, or faster math.
- **fp16 network (`shader-f16`):** built and measured on an Intel integrated GPU (the WGSL layer passes in half precision, weights packed two halves per word, feature maps still `rgba16float`; output within 0.001 of the reference). Package power over HDR with the upscaler off, three paired runs with the order alternated:

  | Tier | fp32 | fp16 | Graphics power, fp32 to fp16 |
  |---|---|---|---|
  | Medium | +2.0 to +2.3 W | +1.8 to +2.4 W | 3.0 to 3.0 W |
  | High | +5.7 to +5.9 W | +5.0 to +5.7 W | 6.6 to 6.0 W |
  | Max | +14.2 W | +14.3 W | 15.1 to 15.1 W |

  Only High moved, by about 0.5 W (about 9% of its graphics power), close to the 0.5 to 1.3 W noise of a run. It also needs a second shader module (about 130 KB more in the content script), and the Max pipelines took 7.5 s to build with fp16 against 0.9 s. Dropped. Untested on AMD and Apple GPUs, where fp16 may help more.

## Not done

- **Fusing the upscale and final pass:** the two passes cost +2.6 W together, so fusing would save about 1 W at best, and only with adaptive HDR and the network off.

## Caveats

- One machine, one display, one synthetic clip. Real footage, other GPUs (especially laptops and Apple silicon) and other resolutions will differ.
- Power is read from `nvidia-smi` and covers the whole GPU, including Chrome's own compositing and anything else running.
- Auto picks by dB per extra GPU work (`src/content/autotable.ts`): the gain of each tier over EASU at 1.4x, 2x and 3x, its cost computed from the model shape, and one minimum efficiency per power state (`LAMBDA`). The efficiencies are judgement calls informed by these numbers (power is roughly 28 GMAC/s per W on the RTX 3090 and 90 on the Arc), not tuned across many clips. `node scripts/auto-map.mjs` prints what it picks for each source size, frame rate, scale and power state.
