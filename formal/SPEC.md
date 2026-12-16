# What the formal checks promise

Status: **locked** (approved by the repo owner on 2026-12-15; locked files: `claim.qnt`, `overlay.qnt`, `lean/ToneCurve.lean`, this file). A failing check is reported as a finding with its counterexample. Do not edit a locked file to make a check pass. Changing a rule needs the owner's approval first, recorded in the commit message.

Each rule: the promise in one sentence, the harm if it breaks, and where it is checked. How to run the checks: [README.md](README.md), the agent workflow: `.claude/skills/verify-formal-models/SKILL.md`.

## 1. Two copies of the extension on one page (`claim.qnt`)

A store build and a sideload build can both run in one page and share only the DOM. A copy claims a video with the `data-uhdr-owner` attribute before putting an overlay on it. Code: `src/content/claim.ts`, `consider` in `scanner.ts`, `Overlay.destroy`.

| Rule                                                                                                                                                                    | Harm if broken                                                 | Checked by       |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | ---------------- |
| **R1** Of the copies that still answer, at most one draws over a given video.                                                                                           | Two canvases fight over the video: flicker, double processing. | `oneLiveDriver`  |
| **R2** A working copy that has an overlay on a video holds that video's claim.                                                                                          | The other copy takes the video while this one is drawing.      | `liveDriverOwns` |
| **R3** A copy is refused a video only while the claimant works _and_ really has an overlay on it. A claim left by a dead copy, or one that was released, blocks nobody. | A video stays without HDR until the page is reloaded.          | `noStaleBlock`   |

**Known exception (documented, not a bug):** an orphaned copy (its extension was reloaded or removed) keeps drawing until its next scan, up to `SCAN_INTERVAL_MS` = 2 s, while the copy that took over also draws. The model shows this on purpose (`noDoubleOverlay` is expected to be violated).

**Not covered:** the real ping through `data-uhdr-alive-*` attributes (the model looks the answer up), canvases of other copies (`canvasOfOther`, `restoreLeftovers`), which copy's canvas ends up on top, and a destroyed copy's `hider.restore()` clearing the opacity another copy set. The ping is exercised by `tests/claim-model.test.ts`, which drives the real `claim.ts` with three copies.

## 2. Overlay life and the shared GPU device (`overlay.qnt`)

All overlays on a page share one GPU device. It is set up once, lost when the driver resets, released after 30 s without overlays. Code: `overlay.ts` (`start`, `initGPU`, `onDeviceLost`, `destroy`, the visibility observer), `gpu.ts` (`getGPU`, `releaseGPU`), `framepump.ts`, the idle release in `index.ts`.

| Rule                                                                                                                                                                                                  | Harm if broken                                                              | Checked by                                 |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------ |
| **R4** A destroyed overlay holds no GPU resources, has no frame callback pending, and has given the video back (it is not hidden).                                                                    | A black or invisible video after the overlay is gone.                       | `cleanTeardown`                            |
| **R5** An overlay never has more than 2 submitted frames unfinished.                                                                                                                                  | A slow GPU queues frames without limit: memory growth and lag.              | `inFlightBounded`                          |
| **R6** A running overlay's resources belong to the current shared device, never to a lost or replaced one.                                                                                            | Drawing on a dead device: a frozen canvas over a hidden video.              | `onlyTheSharedDevice`, `sharedDeviceWorks` |
| **R7** An overlay without resources is waiting for a setup that is still running, so it does not wait forever.                                                                                        | A frozen overlay after device loss.                                         | `neverStuck`                               |
| **R8** An overlay that is scrolled off screen has no frame callback pending.                                                                                                                          | Work spent on a video nobody sees.                                          | `offscreenIdle`                            |
| **R9** Every GPU device a setup creates is the shared one, lost, or destroyed. None is left behind. This includes a setup that fails after the device was handed out, and one overtaken by a release. | A leaked GPU device that keeps the discrete GPU awake until the tab closes. | `noOrphanDevice`                           |
| **R10** At most one setup that can still succeed is running at a time.                                                                                                                                | Two devices created for one page.                                           | `oneCurrentSetup`                          |

**Simplifications the model makes:**
- The whole of `createGPU()` is one step, and `getGPU()` resolving plus the overlay's next lines are one step. A device lost in the few microtasks between them is not explored (the code ignores a loss for an overlay that is still starting).
- A second device loss always destroys the overlay. The code forgives one after `DEVICE_LOSS_WINDOW_MS` = 60 s.
- The frame counter is not tagged by device, and `present()`, `FramePump` internals and the direct `renderOnce()` paths are not modelled.

`tests/overlay.test.ts` (last block) drives the real `Overlay` through random event orders with one overlay and a mocked `gpu.ts`; `tests/gpu.test.ts` holds the example tests for setup, release and failure.

## 3. The highlight curve never dims (`lean/ToneCurve.lean`)

**R11** For headroom of at least 1 and a non-negative strength, a brighter input never produces a dimmer output, and 0 stays 0 (so the picture has no inversions or dips). Proved over real numbers for the `yo` formula in `tone_ratio` (`shared/shaders.wgsl`), for any non-negative exponents (the shader uses 2.8 and 12).

**Not covered:** shadow gamma, the division by `max(y, 1e-5)`, how headroom and strength arise from the settings, Oklab, gamut fitting and the 3D LUT, and GPU float rounding. `tests/shader-numbers.test.ts` pins the shader text and checks the arithmetic in f32 for all 256 gray codes.

## Changing a locked spec

- Code changed on purpose, so a model must follow it: ask the owner, update `SPEC.md` and the model together, and show the affected invariants still fail on a broken variant.
- A check fails on the current code: that is a finding. Report the counterexample in the code's terms; fix the code, or ask the owner whether the rule should change.
- Check lock state: `python3 ~/.claude/skills/spec-guardrail/scripts/check_spec.py formal/claim.qnt formal/overlay.qnt formal/lean/ToneCurve.lean --locked formal/claim.qnt --locked formal/overlay.qnt --locked formal/lean/ToneCurve.lean --locked formal/SPEC.md` (fails on uncommitted edits to them).
