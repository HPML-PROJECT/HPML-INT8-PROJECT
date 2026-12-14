#!/usr/bin/env bash
# WS7 (issue #30) + FP8 comparison (issue #31): ONE command per GPU, CUDA 12.9 stack (vLLM 0.23).
#   bash run_ws7.sh <gpu_tag>          # gpu_tag: l4 | l40s | a6000      (about 15-25 min incl. first build)
#   QUICK=1 bash run_ws7.sh l4         # smoke test only (build + 2 shapes + correctness), ~5 min
# Environment (optional):
#   VENV=/path/to/venv   python env with the cu129 stack (default: ~/.venv-HPML-4, else ./.venv)
#   LOCK_CLOCK=<MHz>     SM clock lock (needs sudo). Default: 1200 on the L4 (issue #36; below its 72 W power cap),
#                        no lock on the other GPUs (Insomnia has no sudo: default clock). LOCK_CLOCK=0 = no lock.
#                        The V1/V0 ratio depends on the clock, so do not compare a locked run with an unlocked one.
#   CUDA_HOME=/path      CUDA 12.x toolkit for nvcc. If nvcc is missing or not 12.x, /usr/local/cuda-12.* is used.
#   ALLOW_OTHER_STACK=1  run although the Python env is not torch 2.11.0+cu129 / vLLM 0.23 / Triton 3.6
# The first call compiles the standalone CUDA module (same source + flags on every GPU, sm_86+sm_89 fat binary).
# Exit code: 0 = ran and every correctness check passed, 2 = ran but some check failed, 1 = stopped early.
set -o pipefail
cd "$(dirname "$0")" || exit 1
TAG="${1:?usage: bash run_ws7.sh <gpu_tag: l4|l40s|a6000>}"

# ---- 1. Python environment --------------------------------------------------------------------------------------
VENV="${VENV:-$( [ -d "$HOME/.venv-HPML-4" ] && echo "$HOME/.venv-HPML-4" || echo .venv )}"
[ -f "$VENV/bin/activate" ] || { echo "No Python env at $VENV. Pass VENV=<path to the cu129 venv>."; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# ---- 2. Right GPU for this tag? (a job that lands on another GPU would file its numbers under the wrong name) ----
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$TAG" in
  l4)    [ "$GPU_NAME" = "NVIDIA L4" ] ;;      # exact match: "NVIDIA L40S" also contains "L4"
  l40s)  [[ "$GPU_NAME" == *L40S* ]] ;;
  a6000) [[ "$GPU_NAME" == *A6000* ]] ;;
  *)     echo "note: no GPU name check for tag '$TAG'" ;;
esac || { echo "Tag '$TAG' but this GPU is '$GPU_NAME'. Use the matching tag, or request the right GPU."; exit 1; }

echo "== environment =="
nvidia-smi --query-gpu=name,driver_version,clocks.sm,power.limit --format=csv

# ---- 3. Same software stack on every GPU (results from different stacks must not be mixed) ------------------------
python - <<'PY' || { [ "${ALLOW_OTHER_STACK:-0}" = 1 ] || { echo "Not the cross-GPU stack. Use VENV=<the cu129 env>, or ALLOW_OTHER_STACK=1 to run anyway."; exit 1; }; }
import sys, torch, vllm, triton
ok = torch.__version__ == "2.11.0+cu129" and vllm.__version__.startswith("0.23.") and triton.__version__.startswith("3.6.")
print("stack: torch", torch.__version__, "| CUDA", torch.version.cuda, "| vLLM", vllm.__version__, "| Triton", triton.__version__,
      "| GPU", torch.cuda.get_device_name(0), "->", "OK" if ok else "NOT torch 2.11.0+cu129 / vLLM 0.23 / Triton 3.6")
sys.exit(0 if ok else 1)
PY

# ---- 4. Build tools for the standalone module: ninja and a CUDA 12.x nvcc -----------------------------------------
python -c "import ninja" 2>/dev/null || command -v ninja >/dev/null || pip install -q ninja \
  || { echo "ninja is missing and 'pip install ninja' failed. Install it into $VENV."; exit 1; }
nvcc_major() { "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p' | head -1; }
NVCC="$( [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ] && echo "$CUDA_HOME/bin/nvcc" || command -v nvcc || true )"
if [ -z "$NVCC" ] || [ "$(nvcc_major "$NVCC")" != 12 ]; then
  # torch +cu129 needs a CUDA 12.x compiler; the default toolkit on a machine can be newer (e.g. 13.0 on the L4 VM)
  for d in /usr/local/cuda-12.9 /usr/local/cuda-12.*; do
    [ -x "$d/bin/nvcc" ] && { export CUDA_HOME="$d"; export PATH="$d/bin:$PATH"; NVCC="$d/bin/nvcc"; break; }
  done
fi
if [ -n "$NVCC" ] && [ "$(nvcc_major "$NVCC")" = 12 ]; then
  echo "nvcc: $NVCC ($("$NVCC" --version | tail -1))"
else
  echo "note: no CUDA 12.x nvcc found on PATH, in CUDA_HOME or in /usr/local/cuda-12.*; the build will try the pip"
  echo "      nvcc wheel in the venv. If it stops, install a toolkit (L4 VM: sudo apt-get install -y cuda-toolkit-12-9;"
  echo "      Insomnia: module avail cuda) or set CUDA_HOME."
fi

# ---- 5. SM clock: lock (L4) or leave at the driver default, and log it for the whole run --------------------------
OUT="results/${TAG}_cu129"
mkdir -p "$OUT"
if [ -z "${LOCK_CLOCK+x}" ]; then
  if [ "$TAG" = l4 ]; then LOCK_CLOCK=1200; else LOCK_CLOCK=0; fi
fi
[ "$LOCK_CLOCK" = 0 ] && LOCK_CLOCK=""
if [ -n "$LOCK_CLOCK" ]; then
  echo "== locking SM clock at $LOCK_CLOCK MHz =="
  { sudo nvidia-smi -pm 1 >/dev/null && sudo nvidia-smi -lgc "$LOCK_CLOCK","$LOCK_CLOCK" >/dev/null; } || {
    echo "Could not lock the SM clock (needs sudo). Fix that, or rerun with LOCK_CLOCK=0 to run unlocked on purpose."
    exit 1; }
  echo "   SM clock now: $(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader | head -1)"
else
  echo "== SM clock not locked (driver default) =="
fi
export WS7_CLOCK_LOCK_MHZ="$LOCK_CLOCK"   # recorded in env.json by bench_v1_fix.py
# The "why is the clock limited" column was renamed between driver versions; use whichever this driver has.
LOG_FIELDS="timestamp,clocks.sm,power.draw,temperature.gpu"
for f in clocks_event_reasons.active clocks_throttle_reasons.active; do
  nvidia-smi --query-gpu="$f" --format=csv,noheader >/dev/null 2>&1 && { LOG_FIELDS="$LOG_FIELDS,$f"; break; }
done
nvidia-smi --query-gpu="$LOG_FIELDS" --format=csv -lms 500 > "$OUT/gpu_log.csv" 2>/dev/null &
LOGPID=$!
stop_log() { kill "$LOGPID" 2>/dev/null; wait "$LOGPID" 2>/dev/null; }
# on any exit: stop the logger and give the clock back to the driver
trap 'stop_log; [ -n "${LOCK_CLOCK:-}" ] && sudo nvidia-smi -rgc >/dev/null 2>&1; true' EXIT

# ---- 6. Smoke test, then the full benchmark ------------------------------------------------------------------------
echo "== 1/3 smoke test (build + correctness on 2 shapes) =="
rm -rf "$OUT/_smoke"
python bench_v1_fix.py --smoke --gpu-tag "$TAG" --out-dir "$OUT/_smoke" || { echo "SMOKE TEST FAILED - stop here and send the log to the code owner"; exit 1; }
[ "${QUICK:-0}" = 1 ] && { echo "QUICK=1: stopping after smoke test (its output: $OUT/_smoke)."; exit 0; }
# Issue #36: clear earlier results between a smoke test and its full run, so the folder holds one run only.
rm -rf "$OUT/_smoke" "$OUT/int8" "$OUT/fp8" "$OUT/plots" "$OUT/SUMMARY.md"

echo "== 2/3 full benchmark =="
python bench_v1_fix.py --gpu-tag "$TAG" --out-dir "$OUT"
RC=$?

stop_log
echo "== SM clock during the run (gpu_log.csv, smoke test + benchmark) =="
python - "$OUT/gpu_log.csv" "$LOCK_CLOCK" <<'PY' || true
import csv, statistics, sys
mhz = []
for r in csv.reader(open(sys.argv[1])):
    try:
        mhz.append(int(r[1].split()[0]))
    except (IndexError, ValueError):
        pass
if not mhz:
    sys.exit("no clock samples in gpu_log.csv")
msg = f"{len(mhz)} samples: median {statistics.median(mhz):g} MHz, min {min(mhz)}, max {max(mhz)}"
if sys.argv[2]:
    low = sum(m < int(sys.argv[2]) for m in mhz)
    msg += f"; locked at {sys.argv[2]} MHz, below the lock in {low} samples ({100 * low / len(mhz):.0f}%)"
    if statistics.median(mhz) != int(sys.argv[2]):
        msg += "\nWARNING: the lock did not hold (median differs). Do not report these timings as locked."
else:
    msg += "; not locked (driver default; idle samples included)"
print(msg)
PY
echo "== 3/3 charts + summary =="
python plot_ws7.py "$OUT" || echo "charts not made (matplotlib missing?). Make them later on any machine: python plot_ws7.py $OUT"
tar czf "$HOME/ws7_${TAG}_cu129.tar.gz" -C results "${TAG}_cu129"
echo; echo "benchmark exit code: $RC (0 = all correctness checks passed, 2 = some failed)"
echo "Send back: $HOME/ws7_${TAG}_cu129.tar.gz   (or the folder V1fix-llm-comparison/$OUT)"
exit "$RC"
