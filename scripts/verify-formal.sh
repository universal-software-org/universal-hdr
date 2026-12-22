#!/usr/bin/env bash
# Runs the complete formal verification suite for universal-hdr:
#   1. SHA-256 spec.lock + proof-bypass token check (claim.qnt, overlay.qnt, SPEC.md, lean/ToneCurve.lean)
#   2. Quint typecheck + exhaustive TLC verification (gated on '0 states left on queue.')
#   3. Expected violation check for claim.qnt:noDoubleOverlay (documented orphaned-copy window)
#   4. Automated mutation-break suite (11/11 invariants across claim.qnt and overlay.qnt)
#
# Usage:
#   bash scripts/verify-formal.sh [--skip-mutations]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SKIP_MUTATIONS=0
if [[ "${1:-}" == "--skip-mutations" ]]; then
  SKIP_MUTATIONS=1
fi

resolve_java() {
  local candidates=()
  [ -n "${JAVA_HOME:-}" ] && candidates+=("$JAVA_HOME/bin/java")
  [ -x "$HOME/.local/jdk-21/bin/java" ] && candidates+=("$HOME/.local/jdk-21/bin/java")
  command -v java >/dev/null 2>&1 && candidates+=("$(command -v java)")

  local j ver major
  for j in "${candidates[@]}"; do
    [ -x "$j" ] || continue
    ver="$("$j" -version 2>&1 | head -n 1 | sed -n 's/.*"\([0-9][0-9]*\).*/\1/p')"
    major="${ver:-0}"
    if [ "$major" -ge 17 ] 2>/dev/null; then
      export JAVA_HOME="$(cd "$(dirname "$j")/.." && pwd)"
      export PATH="$JAVA_HOME/bin:$PATH"
      return 0
    fi
  done
  echo "ERROR: Java 17+ not found: set JAVA_HOME or install JDK 21" >&2
  exit 2
}

resolve_java

Q="${QUINT_BIN:-npx -y @informalsystems/quint@0.35.0}"
trap 'rm -rf "$ROOT/_apalache-out"; rmdir "$ROOT/tmp" 2>/dev/null || true' EXIT

echo "=== [1/4] Spec lock & proof-bypass check ==="
python3 "$ROOT/scripts/check-spec-lock.py" \
  --root "$ROOT" \
  --lock-file formal/spec.lock \
  --expect formal/SPEC.md \
  --expect formal/claim.qnt \
  --expect formal/overlay.qnt \
  --expect formal/lean/ToneCurve.lean

echo "=== [2/4] Quint typecheck + exhaustive TLC verification ==="
for m in claim overlay; do
  $Q typecheck "formal/$m.qnt" >/dev/null
  set +e
  out="$($Q verify "formal/$m.qnt" --backend=tlc --invariant=safety 2>&1)"
  rc=$?
  set -e
  if [ "$rc" -ne 0 ] || ! grep -q '^\[ok\]' <<<"$out"; then
    echo "FAIL: formal/$m.qnt failed TLC safety verification (exit=$rc):" >&2
    echo "$out" | tail -n 30 >&2
    exit 1
  fi
  if ! grep -q '0 states left on queue\.' <<<"$out"; then
    echo "FAIL: formal/$m.qnt TLC search did NOT finish exhaustively (missing '0 states left on queue.'):" >&2
    echo "$out" | tail -n 25 >&2
    exit 1
  fi
  stats="$(grep 'states generated,' <<<"$out" | tail -n 1 || true)"
  echo "  OK: $m safety holds — $stats"
done

echo "=== [3/4] Expected violation check (claim:noDoubleOverlay) ==="
# Expected to be violated: if it holds, the model lost the orphaned-copy window it documents.
res="$($Q verify formal/claim.qnt --backend=tlc --invariant=noDoubleOverlay 2>&1 || true)"
if grep -q '^\[violation\]' <<<"$res"; then
  echo "  OK: claim:noDoubleOverlay violated, as expected"
elif grep -q '^\[ok\]' <<<"$res"; then
  echo "FAIL: claim:noDoubleOverlay unexpectedly holds" >&2
  exit 1
else
  echo "FAIL: claim:noDoubleOverlay check did not run:" >&2
  tail -n 10 <<<"$res" >&2
  exit 1
fi

if [ "$SKIP_MUTATIONS" -eq 0 ]; then
  echo "=== [4/4] Automated mutation-break suite ==="
  bash "$ROOT/scripts/mutate-formal.sh"
else
  echo "=== [4/4] Skipping mutation checks (--skip-mutations) ==="
fi

echo "OK: universal-hdr formal verification passed."
