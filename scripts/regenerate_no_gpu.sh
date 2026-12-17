#!/usr/bin/env bash
# rebuilds every summary and plot from the committed results; no GPU needed
set -euo pipefail
cd "$(dirname "$0")/../src"
PY="${PY:-}"
if [ -z "$PY" ]; then
  for c in python3 python; do
    if "$c" -c "import sys" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export MPLBACKEND=Agg
"$PY" baseline-benchmark/plot_l2_crossover.py baseline-benchmark/results/l4_20261121
(cd baseline-benchmark && "$PY" summarize_ws1.py)
"$PY" "gpu profling - bottleneck/analysis/make_plots.py"
"$PY" "gpu profling - bottleneck/analysis/make_roofline.py"
"$PY" triton-v3/plot_results.py triton-v3/results/l4_part3/bench_results.csv
(cd vllm-evaluation && "$PY" -m vllm_eval.reporting.make_plots ../part4_results_20261122_004608/results)
(cd vllm-default-norm && "$PY" summarize_default_path.py results/l4 && "$PY" plot_default_path.py results/l4)
(cd vllm-v3-plugin && "$PY" summarize.py && "$PY" plot_gain.py results/l4)
(cd kernel-studies && "$PY" plot_studies.py)
"$PY" cross-gpu-analysis/analyze_crossgpu.py
(cd cross-gpu-tasks && "$PY" plot_ncu.py)
echo "done"
