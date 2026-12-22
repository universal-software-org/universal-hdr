#!/usr/bin/env bash
# Automated mutation-break verification for universal-hdr Quint models (formal/claim.qnt, formal/overlay.qnt).
# Copies each locked spec to a temp dir, injects targeted bugs (one per safety invariant),
# and verifies Quint + TLC catches EVERY mutation with [violation] (never [ok], never a crash).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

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
  echo "ERROR: Java 17+ is required for Quint TLC backend." >&2
  exit 2
}

resolve_java

Q="${QUINT_BIN:-npx -y @informalsystems/quint@0.35.0}"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR" "$ROOT/_apalache-out"; rmdir "$ROOT/tmp" 2>/dev/null || true' EXIT

PASSED=0

run_mutation() {
  local model="$1"
  local name="$2"
  local invariant="$3"
  local py_patch="$4"
  local work="$TMPDIR/${model}_${name}"
  mkdir -p "$work"
  cp "$ROOT/formal/$model.qnt" "$work/$model.qnt"

  python3 -c "
p = '$work/$model.qnt'
orig = open(p, encoding='utf-8').read()
s = orig
$py_patch
assert s != orig, 'Mutation patch did not modify file!'
open(p, 'w', encoding='utf-8').write(s)
"

  set +e
  out="$($Q verify "$work/$model.qnt" --backend=tlc --invariant="$invariant" 2>&1)"
  rc=$?
  set -e

  if grep -q '^\[violation\]' <<<"$out"; then
    echo "  PASS: [$model] mutation '$name' caught by TLC ($invariant)"
    PASSED=$((PASSED + 1))
  elif grep -q '^\[ok\]' <<<"$out"; then
    echo "  FAIL: [$model] mutation '$name' was NOT caught by TLC (vacuous invariant $invariant!)" >&2
    exit 1
  else
    echo "  FAIL: [$model] mutation '$name' errored instead of producing [violation] (exit=$rc):" >&2
    echo "$out" | tail -n 20 >&2
    exit 1
  fi
}

# --- claim.qnt mutations (3/3 safety invariants) ---
run_mutation claim break_oneLiveDriver oneLiveDriver \
  "s = s.replace('not(ownedByOther(c, v)),', 'true,', 1)"

run_mutation claim break_liveDriverOwns liveDriverOwns \
  "s = s.replace('if (owner.get(v) == c) owner.set(v, NONE) else owner', 'owner.set(v, NONE)', 1)"

run_mutation claim break_noStaleBlock noStaleBlock \
  "s = s.replace('owner\' = if (owner.get(v) == c) owner.set(v, NONE) else owner,', 'owner\' = owner,', 1)"

# --- overlay.qnt mutations (8/8 safety invariants) ---
run_mutation overlay break_cleanTeardown cleanTeardown \
  "s = s.replace('hidden\' = hidden.set(o, false),', 'hidden\' = hidden,', 1)"

run_mutation overlay break_inFlightBounded inFlightBounded \
  "s = s.replace('inFlight.get(o) < MAX_FRAMES_IN_FLIGHT,', 'true,', 1)"

run_mutation overlay break_onlyTheSharedDevice onlyTheSharedDevice \
  "s = s.replace('res\' = OVERLAYS.mapBy(o => if (hit.contains(o)) 0 else res.get(o)),', 'res\' = res,', 1)"

run_mutation overlay break_sharedDeviceWorks sharedDeviceWorks \
  "s = s.replace('val ok = works and not(stale.contains(d)) and not(lost.contains(d))', 'val ok = works and not(stale.contains(d))', 1)"

run_mutation overlay break_neverStuck neverStuck \
  "s = s.replace('waits\' = OVERLAYS.mapBy(o => if (again.contains(o)) nextId else waits.get(o)),', 'waits\' = waits,', 1)"

run_mutation overlay break_offscreenIdle offscreenIdle \
  "s = s.replace('pump\' = pump.set(o, not(visible.get(o))),', 'pump\' = pump,', 1)"

run_mutation overlay break_noOrphanDevice noOrphanDevice \
  "s = s.replace('freed\' = if (ok) freed else freed.union(Set(d)),', 'freed\' = freed,', 1)"

run_mutation overlay break_oneCurrentSetup oneCurrentSetup \
  "s = s.replace('val d = if (promise != 0) promise else made + 1', 'val d = made + 1', 1)"

echo "MUTATION SUITE PASSED ($PASSED/11 mutations caught by TLC)."
