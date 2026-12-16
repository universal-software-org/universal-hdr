---

name: verify-formal-models
description: Use when changing the video claim between extension copies (src/content/claim.ts, the claim/release steps of scanner.ts and overlay.ts) or the overlay and GPU device life cycle (overlay.ts, gpu.ts, framepump.ts, the GPU release in index.ts), or the highlight curve in shared/shaders.wgsl. Checks the change against the Quint models in formal/ and the Lean proof.
---

# Verify the formal models

## What is checked, in plain words

- **claim.qnt** — among copies of the extension that answer pings, at most one draws over a video, and a claim whose owner is dead or has let go never blocks a copy. Whether a copy answers is a plain lookup in the model: the real ping through `data-uhdr-alive-*` attributes (`isLive`) is exercised only by `tests/claim-model.test.ts`, which drives `claim.ts` but not `scanner.ts` or `Overlay.destroy`. An orphaned copy that has not yet shut down still draws: that is the documented `noDoubleOverlay` violation, not a bug in the model. Harm if broken: a doubled overlay, or a video stuck without HDR.
- **overlay.qnt** — for the modelled events (a GPU setup finishing or failing, device loss, destroy at any moment, scrolling off screen, frames, the GPU release): a destroyed overlay leaves the video visible and holds nothing, at most 2 frames are queued, no overlay holds a lost device, every live overlay without resources has a setup coming, and every device a setup created is either shared, lost or destroyed. Harm if broken: a black video, a leaked GPU device. Simplifications: the whole of `createGPU()` is one step; `getGPU()` resolving and the overlay's next lines are one step (so a loss in that gap is not explored); a second device loss never expires (the code forgives one after `DEVICE_LOSS_WINDOW_MS`); `inFlight` is not tagged by device; `present()`, `FramePump` internals and the direct `renderOnce()` paths are not modelled.
- **lean/ToneCurve.lean** — the inner highlight curve `yo(ys)` never gets dimmer as the input gets brighter, for headroom ≥ 1, strength ≥ 0, over real numbers. Not covered: `shadowGamma`, the `/ max(y, 1e-5)` division, how headroom and easing arise, Oklab and gamut fitting, the 3D LUT. `tests/shader-numbers.test.ts` and `tests/curve.test.ts` pin the WGSL text and check f32 arithmetic.

Both Quint models are written by hand, so they match the code only as long as someone carries changes over. The rules in `formal/SPEC.md` were approved and the specs locked by the repo owner on 2026-12-15: never edit `formal/*.qnt`, `formal/lean/ToneCurve.lean` or `formal/SPEC.md` to make a check pass; ask first (see "Changing a locked spec" in SPEC.md).

## Coverage and sync commit

Sync commit: `dd424d7` (models confirmed to describe this code).

| Model          | Code it describes                                                                                                                                                                                                                                                                                                       |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| claim.qnt      | `src/content/claim.ts` (all), `consider` in `src/content/scanner.ts`, `Overlay.destroy` in `src/content/overlay.ts`                                                                                                                                                                                                     |
| overlay.qnt    | `src/content/overlay.ts` (`start`, `initGPU`, `onDeviceLost`, `destroy`, `present`, `trackSubmitted`, the IntersectionObserver), `getGPU`/`releaseGPU`/the device.lost handler in `src/content/gpu.ts`, `src/content/framepump.ts` (as a pending flag only), the idle release in `src/content/index.ts` (`GPU_IDLE_MS`) |
| ToneCurve.lean | the `yo` line of `tone_ratio` in `shared/shaders.wgsl`, the formula in `tests/curve.test.ts`                                                                                                                                                                                                                            |

Is the covered code changed since the sync commit? `git diff dd424d7 -- <files above>`. If it is empty, nothing to do. Otherwise follow "After a change". Move the sync commit forward only after you have confirmed the models describe the code at the new commit.

## Run

    JAVA_HOME=<a Java 17+ install> scripts/verify-formal.sh     # about 40 s, needs Node and network on first run (Quint 0.35.0 via npx)

Expected output: `claim: safety holds`, `overlay: safety holds`, `claim: noDoubleOverlay violated, as expected`, exit 0. The last line is a documented window: an orphaned copy still draws until its next scan.

Lean (only if the curve changed): `cd formal/lean && lake exe cache get && lake build`. Needs elan; the first run downloads several GB.

Also run `npx vitest run tests/claim-model.test.ts tests/overlay.test.ts tests/gpu.test.ts tests/shader-numbers.test.ts`. `claim-model` (real `claim.ts`, three copies) and the last block of `overlay.test.ts` (real `Overlay`, one overlay, `gpu.ts` mocked, random event orders) check the models' rules; `gpu.test.ts` holds the example tests for `getGPU`/`releaseGPU` and a failed setup; none drive `scanner.ts`, `index.ts`'s idle release or several overlays.

## Reading a failure

Run the failing command by hand to get the trace: `npx -y @informalsystems/quint@0.35.0 verify formal/<model>.qnt --backend=tlc --invariant=safety`. Retell the trace as steps in the code's words (e.g. "copy b is orphaned; copy a scans; a's claim is refused though b no longer answers").

- If the trace is a sequence the real code can do, it is a **bug in the code**: report it with the steps. Do not weaken the invariant or the model to make it pass, and do not edit the models just to go green.
- If the trace needs a step the code cannot take (compare with the code table above), the **model is wrong**: fix the model, say why in the commit message, and show the old invariants still fail on a broken variant.

## After a change

1. Carry the change into the model (a new state, step or guard), keeping the invariants as they are unless the intended behaviour changed (then say so to the user).
2. Run the script, then those vitest files.
3. Show each invariant you touched failing on a broken variant: copy the model to a scratch dir, remove one guard (for example `release` leaving `stale` unset, or `destroy` leaving `hidden`), confirm `verify` reports a violation, discard the copy.
4. Update the sync commit above to the commit you confirmed.

Do not leave `_apalache-out/` or `tmp/` in the repo root (the script removes them).

## Not covered

Real GPU timing and driver behaviour; the popup and background messaging; the order of microtasks inside one step (the overlay model fuses `createGPU()`'s awaits and the gap between `getGPU()` resolving and `start()` finishing into single steps, so a device lost in that gap is not explored; the code ignores a loss for a starting overlay); the Firefox world teardown beyond the `destroyed` state; f32 rounding in the Lean proof (`tests/shader-numbers.test.ts` covers the arithmetic separately).
