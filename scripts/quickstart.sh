#!/usr/bin/env bash
# headline result: V3 inside vLLM, off vs on
#   bash scripts/quickstart.sh          no GPU: rebuilds the summary table from the committed results
#   bash scripts/quickstart.sh --gpu    L4: reruns it (QUICK=1 for a ~15 min smoke test)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-}"
if [ -z "$PY" ]; then
  for c in python3 python; do
    if "$c" -c "import sys" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
if [ "${1:-}" = "--gpu" ]; then
  bash scripts/run.sh configs/v3_plugin_l4.env
else
  $PY src/vllm-v3-plugin/summarize.py
  cat src/vllm-v3-plugin/results/l4/summary.md
fi
