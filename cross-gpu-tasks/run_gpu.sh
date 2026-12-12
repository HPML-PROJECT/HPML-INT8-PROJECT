#!/usr/bin/env bash
# One driver for Tasks 3, 5 and 9 on whatever GPU this runs on (L4 VM, or an Insomnia node via slurm/*.sbatch).
#   bash run_gpu.sh                    # TASKS="3 5 9" by default (Task 9 is skipped on GPUs without FP8)
#   TASKS="5 9" bash run_gpu.sh        # e.g. the L40S
#   QUICK=1 bash run_gpu.sh            # smoke test of everything (~10 min)
# env: TASKS, QUICK, CLOCK (MHz; locks the SM clock if sudo works, e.g. 1200 on the L4 VM), EDGE=1 (edge cases),
#      PY, SUDO_NCU=1 (run ncu with sudo -E: needed on Google Cloud, where GPU counters are root-only)
# Output: results/<gpu>_task3/, results/<gpu>_task5_9/, results/<gpu>_edge_cases.csv, results/<gpu>_gpu_log.csv,
#         and a tarball results_<gpu>_<date>.tar.gz to hand back.
set -euo pipefail
cd "$(dirname "$0")"
TASKS="${TASKS:-3 5 9}"
PY="${PY:-python}"
QUICK="${QUICK:-0}"
EDGE="${EDGE:-1}"
mkdir -p results
TAG=$($PY -c "from common import gpu_tag; print(gpu_tag())")
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="results/${TAG}_gpu_log.csv"

echo "== environment =="
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv
$PY check_env.py --tasks $TASKS

# clock: lock only if asked (the L4 VM). On Insomnia sudo is not available: the clock is left to the driver,
# and the log below records what it did (Task 2's cross-GPU runs had no clock log).
PHASES="results/${TAG}_phases.txt"
phase() { echo "$(date '+%Y/%m/%d %H:%M:%S') $1" >> "$PHASES"; }   # maps the clock log to tasks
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

# Timing tasks first, profiling last: Nsight Compute changes the clocks (it is re-locked afterwards anyway).
if [[ " $TASKS " == *" 5 "* || " $TASKS " == *" 9 "* ]]; then
  T59=""
  [[ " $TASKS " == *" 5 "* ]] && T59="$T59 5"
  [[ " $TASKS " == *" 9 "* ]] && T59="$T59 9"
  echo "== Tasks${T59}: standalone vLLM 0.34 V1 copy (fixed variants, FP8) =="
  relock
  phase "task${T59// /_}"
  Q=""; [ "$QUICK" = 1 ] && Q="--quick"
  $PY bench_v1fix_fp8.py --tasks $T59 $Q || echo "bench_v1fix_fp8.py exited non-zero (a correctness check failed?) - see correctness.csv"
  DIR="results/${TAG}_task5_9"; [ "$QUICK" = 1 ] && DIR="${DIR}_quick"
  $PY summarize_tasks.py "$DIR" --out "$DIR/summary" || true
fi

if [[ " $TASKS " == *" 3 "* ]]; then
  echo "== Task 3: Nsight Compute profiles of V0-V3 =="
  phase task3
  if [ "${SUDO_NCU:-0}" = 1 ]; then
    # Google Cloud: counters are root-only, so ncu runs as root with this env's PATH and Python
    sudo -E env "PATH=$PATH" QUICK="$QUICK" PY="$(command -v $PY)" bash run_ncu_v0_v3.sh \
      || echo "Task 3 failed (see above)."
    sudo chown -R "$(id -u):$(id -g)" results
  elif bash "../gpu profling - bottleneck/scripts/check_ncu_counters.sh"; then
    QUICK="$QUICK" PY="$PY" bash run_ncu_v0_v3.sh || echo "Task 3 failed (see above)."
  else
    echo "Nsight Compute cannot read GPU counters on this node (message above): Task 3 skipped here."
    echo "Ask the cluster admins to enable profiling, or run Task 3 for this GPU elsewhere."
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
