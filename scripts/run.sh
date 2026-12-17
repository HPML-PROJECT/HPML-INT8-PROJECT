#!/usr/bin/env bash
# bash scripts/run.sh configs/<experiment>.env [extra args]      QUICK=1 for a smoke test
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 1 ] || { echo "usage: bash scripts/run.sh configs/<experiment>.env"; ls "$ROOT/configs"; exit 1; }
CFG="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
shift
set -a
source "$CFG"
set +a
cd "$ROOT/src/$STUDY"
echo "== $(basename "$CFG"): src/$STUDY/$RUN =="
read -r -a EXTRA <<< "${ARGS:-}"
exec ${LAUNCH:-bash} "$RUN" ${EXTRA[@]+"${EXTRA[@]}"} "$@"
