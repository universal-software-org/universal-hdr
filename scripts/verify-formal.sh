#!/usr/bin/env bash
# Model-checks formal/claim.qnt and formal/overlay.qnt (every reachable state), then shows the expected violation of noDoubleOverlay.
# Needs Node and Java 17+ (JAVA_HOME, or java on PATH). Not part of `npm run check`.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="${JAVA_HOME:+$JAVA_HOME/bin:}$PATH"
command -v java >/dev/null || { echo "Java 17+ not found: set JAVA_HOME" >&2; exit 2; }
Q="npx -y @informalsystems/quint@0.35.0"
trap 'rm -rf _apalache-out; rmdir tmp 2>/dev/null || true' EXIT
for m in claim overlay; do
  $Q typecheck "formal/$m.qnt" >/dev/null
  if $Q verify "formal/$m.qnt" --backend=tlc --invariant=safety >/dev/null 2>&1; then echo "$m: safety holds"
  else echo "$m: SAFETY VIOLATED (run the verify command by hand for the counterexample)"; fail=1; fi
done
# This one is expected to be violated: if it is not, the model lost the orphaned-copy window it documents.
if $Q verify formal/claim.qnt --backend=tlc --invariant=noDoubleOverlay >/dev/null 2>&1; then
  echo "claim: noDoubleOverlay unexpectedly holds"; fail=1
else echo "claim: noDoubleOverlay violated, as expected"; fi
exit "${fail:-0}"
