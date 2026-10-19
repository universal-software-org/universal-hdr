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
| Medium | about +10.8 W in total | +4.9 W over HDR. |
| High | about +14.1 W in total | +8.2 W over HDR. |
| Max | about +25.8 W in total | +19.9 W over HDR. |

The preset rows add each preset's gain over HDR (one run) to HDR's +5.9 W (another run), so they carry about 1 to 2 W of error. The cost does not grow smoothly with network size: a light network can stay at the GPU's idle clocks, while a heavier one pushes it to boost clocks, which is why Medium is much cheaper than High.

## Tried, did not help

- **Compute-shader network (fused layers):** tried as a prototype for Medium (all four layers in one dispatch per 16x16 tile, features kept in workgroup memory as packed fp16, output identical to the four-pass version). It was slightly slower (1.06 ms against 0.89 ms per 1080p frame) and took minutes to compile with FXC: the network is limited by arithmetic, not memory traffic, and tiling recomputes the overlapping borders (about 1.4x the work). Not pursued. Power of the network alone tracks its GPU time (measured with the passes run at 30 fps outside the browser), so only less work per frame helps: a smaller network, fewer frames, or faster math.

## Not done

- **`shader-f16`:** ordinary fp16 math runs at fp32 rate on many desktop GPUs, so there is little to gain there, and the weights blob layout would need a repack plus a second shader module. It may help on other GPUs; untested.
- **Fusing the upscale and final pass:** the two passes cost +2.6 W together, so fusing would save about 1 W at best, and only with adaptive HDR and the network off.

## Caveats

- One machine, one display, one synthetic clip. Real footage, other GPUs (especially laptops and Apple silicon) and other resolutions will differ.
- Power is read from `nvidia-smi` and covers the whole GPU, including Chrome's own compositing and anything else running.
- The Auto thresholds in `src/content/aimath.ts` are judgement calls informed by these numbers, not tuned across many clips.
