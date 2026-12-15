---

name: verify-formal-models
description: Use when changing the video claim between extension copies (src/content/claim.ts, the claim/release steps of scanner.ts and overlay.ts) or the overlay and GPU device life cycle (overlay.ts, gpu.ts, framepump.ts, the GPU release in index.ts), or the highlight curve in shared/shaders.wgsl. Checks the change against the Quint models in formal/ and the Lean proof.
---

# Verify the formal models

## What is checked, in plain words

- **claim.qnt** — two installed copies of the extension never both draw over one video, and a dead copy's leftover claim never blocks a live one. Harm if broken: a doubled overlay, or a video stuck without HDR.
- **overlay.qnt** — for any order of device loss, teardown during start-up, scrolling off screen and the idle GPU release: a destroyed overlay leaves the video visible and holds nothing, at most 2 frames are queued, nothing draws on a lost device, no overlay is left waiting forever, and no GPU device is left that nothing will destroy. Harm if broken: a black video, a leaked GPU device.
- **lean/ToneCurve.lean** — the highlight curve never gets dimmer as the input gets brighter (over real numbers, not GPU floats).

Both Quint models are written by hand, so they match the code only as long as someone carries changes over.

## Coverage and sync commit

Sync commit: `18684c0` (models confirmed to describe this code).

| Model          | Code it describes                                                                                                                                                                                                                                                                              |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| claim.qnt      | `src/content/claim.ts` (all), `consider` in `src/content/scanner.ts`, `Overlay.destroy` in `src/content/overlay.ts`                                                                                                                                                                            |
| overlay.qnt    | `src/content/overlay.ts` (`start`, `initGPU`, `onDeviceLost`, `destroy`, `present`, `trackSubmitted`, the IntersectionObserver), `getGPU`/`releaseGPU`/the device.lost handler in `src/content/gpu.ts`, `src/content/framepump.ts`, the idle release in `src/content/index.ts` (`GPU_IDLE_MS`) |
| ToneCurve.lean | `tone_ratio` in `shared/shaders.wgsl`, the formula in `tests/curve.test.ts`                                                                                                                                                                                                                    |

Is the covered code changed since the sync commit? `git diff 18684c0 -- <files above>`. If it is empty, nothing to do. Otherwise follow "After a change". Move the sync commit forward only after you have confirmed the models describe the code at the new commit.

## Run

    JAVA_HOME=<a Java 17+ install> scripts/verify-formal.sh     # about 40 s, needs Node and network on first run (Quint 0.35.0 via npx)

Expected output: `claim: safety holds`, `overlay: safety holds`, `claim: noDoubleOverlay violated, as expected`, exit 0. The last line is a documented window: an orphaned copy still draws until its next scan.

Lean (only if the curve changed): `cd formal/lean && lake exe cache get && lake build`. Needs elan; the first run downloads several GB.

Also run `npx vitest run tests/claim-model.test.ts tests/overlay.test.ts tests/gpu.test.ts tests/shader-numbers.test.ts`: these drive the real code with random event orders and fail when the code breaks the models' rules.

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

Real GPU timing and driver behaviour; the popup and background messaging; the order of microtasks inside one step (the models treat what runs between two awaits as one step); the Firefox world teardown beyond the `destroyed` state; f32 rounding in the Lean proof (`tests/shader-numbers.test.ts` covers the arithmetic separately).
