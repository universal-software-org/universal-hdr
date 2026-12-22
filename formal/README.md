# Formal checks

Quint/TLC safety checks, SHA-256 spec-lock verification (`formal/spec.lock`), and the 11/11 mutation-break suite run in CI (`formal` job in `.github/workflows/ci.yml`). Lean 4 is run locally when changing the highlight curve.

- [SPEC.md](SPEC.md): what each check promises, in plain words (locked in `formal/spec.lock`).
- `claim.qnt`: a [Quint](https://quint.sh/) model of how two installed copies share a page's videos (`src/content/claim.ts`).
- `overlay.qnt`: a Quint model of the overlays and the GPU device they share (`overlay.ts`, `gpu.ts`): device loss, teardown during startup, the idle release.
- `lean/ToneCurve.lean`: a Lean 4 + Mathlib proof that the HDR highlight curve never dips, over real numbers (not GPU floats).

## Running them

Quint needs Node; `verify` also needs Java 17 or newer. `scripts/verify-formal.sh` runs both models in about 40 s; the `verify-formal-models` skill (`.claude/skills`) says when and how.

    npx @informalsystems/quint@0.35.0 typecheck formal/claim.qnt
    npx @informalsystems/quint@0.35.0 verify formal/claim.qnt --backend=tlc --invariant=safety   # every state, about a second
    npx @informalsystems/quint@0.35.0 verify formal/overlay.qnt --backend=tlc --invariant=safety
    npx @informalsystems/quint@0.35.0 verify formal/claim.qnt --backend=tlc --invariant=noDoubleOverlay   # expected to find a violation

Lean needs [elan](https://github.com/leanprover/elan):

    cd formal/lean && lake exe cache get && lake build   # first time: downloads several GB
