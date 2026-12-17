#!/usr/bin/env bash
# One driver for profiling and the V1-fix and FP8 studies on whatever GPU this runs on (L4 VM, or an Insomnia node via slurm/*.sbatch).
#   bash run_gpu.sh                    # STEPS="profile v1fix fp8" by default (fp8 is skipped on GPUs without FP8)
#   STEPS="v1fix fp8" bash run_gpu.sh  # e.g. the L40S
#   QUICK=1 bash run_gpu.sh            # smoke test of everything (~10 min)
# env: STEPS, QUICK, CLOCK (MHz; locks the SM clock if sudo works, e.g. 1200 on the L4 VM), EDGE=1 (edge cases),
#      PY, SUDO_NCU=1 (run ncu with sudo -E: needed on Google Cloud, where GPU counters are root-only)
# Output: results/<gpu>_ncu/, results/<gpu>_v1fix_fp8/, results/<gpu>_edge_cases.csv, results/<gpu>_gpu_log.csv,
#         and a tarball results_<gpu>_<date>.tar.gz to hand back.
set -euo pipefail
cd "$(dirname "$0")"
STEPS="${STEPS:-profile v1fix fp8}"
PY="${PY:-python}"
QUICK="${QUICK:-0}"
EDGE="${EDGE:-1}"
mkdir -p results
TAG=$($PY -c "from common import gpu_tag; print(gpu_tag())")
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="results/${TAG}_gpu_log.csv"

echo "== environment =="
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv
$PY check_env.py --steps $STEPS

# clock: lock only if asked (the L4 VM). On Insomnia sudo is not available: the clock is left to the driver,
# and the log below records what it did (the earlier cross-GPU runs had no clock log).
PHASES="results/${TAG}_phases.txt"
phase() { echo "$(date '+%Y/%m/%d %H:%M:%S') $1" >> "$PHASES"; }   # maps the clock log to run phases
relock() {
  if [ -n "${CLOCK:-}" ]; then
    sudo nvidia-smi -lgc "${CLOCK},${CLOCK}" >/dev/null
    echo "   SM clock locked at ${CLOCK} MHz ($(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader))"
  fi
}
if [ -n "${CLOCK:-}" ]; then
  echo "== locking SM clock at ${CLOCK} MHz =="
  sudo nvidia-smi -pm 1 >/dev/null
  relock
  trap 'sudo nvidia-smi -rgc >/dev/null 2>&1 || true; kill $LOGPID 2>/dev/null || true' EXIT
else
  trap 'kill $LOGPID 2>/dev/null || true' EXIT
fi
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active \
           --format=csv -lms 500 > "$LOG" &
LOGPID=$!

# Timing studies first, profiling last: Nsight Compute changes the clocks (it is re-locked afterwards anyway).
if [[ " $STEPS " == *" v1fix "* || " $STEPS " == *" fp8 "* ]]; then
  STUDIES=""
  [[ " $STEPS " == *" v1fix "* ]] && STUDIES="$STUDIES v1fix"
  [[ " $STEPS " == *" fp8 "* ]] && STUDIES="$STUDIES fp8"
  echo "== Studies:${STUDIES}: standalone vLLM 0.34 V1 copy (fixed variants, FP8) =="
  relock
  S="${STUDIES# }"; phase "${S// /_}"
  Q=""; [ "$QUICK" = 1 ] && Q="--quick"
  $PY bench_v1fix_fp8.py --studies $STUDIES $Q || echo "bench_v1fix_fp8.py exited non-zero (a correctness check failed?) - see correctness.csv"
  DIR="results/${TAG}_v1fix_fp8"; [ "$QUICK" = 1 ] && DIR="${DIR}_quick"
  $PY summarize_tasks.py "$DIR" --out "$DIR/summary" || true
fi

if [[ " $STEPS " == *" profile "* ]]; then
  echo "== Nsight Compute profiles of V0-V3 =="
  phase profile
  if [ "${SUDO_NCU:-0}" = 1 ]; then
    # Google Cloud: counters are root-only, so ncu runs as root with this env's PATH and Python
    sudo -E env "PATH=$PATH" QUICK="$QUICK" PY="$(command -v $PY)" bash run_ncu_v0_v3.sh \
      || echo "Profiling failed (see above)."
    sudo chown -R "$(id -u):$(id -g)" results
  elif bash "../gpu profling - bottleneck/scripts/check_ncu_counters.sh"; then
    QUICK="$QUICK" PY="$PY" bash run_ncu_v0_v3.sh || echo "Profiling failed (see above)."
  else
    echo "Nsight Compute cannot read GPU counters on this node (message above): profiling skipped here."
    echo "Ask the cluster admins to enable profiling, or profile this GPU elsewhere."
  fi
  relock   # Nsight Compute's --clock-control resets the GPU clocks when it exits
fi

if [ "$EDGE" = 1 ]; then
  echo "== V3 edge cases on this GPU (saved per GPU) =="
  phase edge_cases
  $PY ../triton-v3/test_edge_cases.py --out "results/${TAG}_edge_cases.csv" \
    || echo "edge-case test reported failures - see results/${TAG}_edge_cases.csv"
fi

phase end
kill $LOGPID 2>/dev/null || true
echo "== SM clock while busy, per phase (check the timing phases ran at ${CLOCK:-the default clock}) =="
$PY clock_report.py "$LOG" "$PHASES" || true
OUT="results_${TAG}_${STAMP}.tar.gz"
tar czf "$OUT" --exclude='*/build_sm*' results
echo; echo "Done. Hand back: $(pwd)/$OUT"
