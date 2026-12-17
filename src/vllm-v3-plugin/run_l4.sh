#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
VENV="${VENV:-$HOME/rmsnorm_int8_bench/.venv}"
CLOCK="${CLOCK:-1200}"
ONLY="${ONLY:-selftest smoke profile_off profile_on bench_off bench_on ppl_on ppl_off summary}"
[ "${PPL_OFF:-0}" = 1 ] || [ "${QUICK:-0}" = 1 ] || ONLY="${ONLY/ppl_off/}"
[ -x "$VENV/bin/python" ] || { echo "No env at $VENV. Pass VENV=<the env used for Parts 1/3/4>."; exit 1; }
source "$VENV/bin/activate"
python -c "
import torch, vllm, sys
ok = torch.__version__.startswith('2.14') and vllm.__version__.startswith('0.34')
print('stack: torch', torch.__version__, 'vLLM', vllm.__version__, '->', 'OK' if ok else 'WRONG (needs vLLM 0.34 / torch 2.14)')
sys.exit(0 if ok else 1)"
pip install -q -e . >/dev/null

if [ "${QUICK:-0}" = 1 ]; then
  Q=_quick; BENCH="--repeats 2 --warmup 1"; PPL="--max-windows 8"; PROF="--decode-steps 8 --warmup 1 --keep-trace"; SMOKE="--modes graphs"
else
  Q=""; BENCH="--repeats 5 --warmup 3"; PPL=""; PROF="--decode-steps 32 --keep-trace"; SMOKE=""
fi
ROOT="$HERE/results/l4$Q"
mkdir -p "$ROOT/off" "$ROOT/on" "$ROOT/logs" "$ROOT/.stamps"
export VLLM_DISABLE_COMPILE_CACHE=1
EVAL="$(cd ../vllm-evaluation && pwd)"

sudo nvidia-smi -pm 1 >/dev/null
sudo nvidia-smi -lgc "${CLOCK},${CLOCK}"
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active \
           --format=csv -lms 500 >> "$ROOT/gpu_log.csv" &
LOGPID=$!
trap 'kill $LOGPID 2>/dev/null || true; sudo nvidia-smi -rgc >/dev/null 2>&1 || true' EXIT

want() { [[ " $ONLY " == *" $1 "* ]]; }
step() {
  local name="$1" v3="$2" rdir="$3"; shift 3
  want "$name" || return 0
  local stamp="$ROOT/.stamps/$name"
  if [[ -f "$stamp" && "${FORCE:-0}" != 1 ]]; then echo "[skip] $name (done; FORCE=1 to redo)"; return 0; fi
  echo "[run ] $name  (HPML_V3=$v3)  $(date '+%H:%M:%S')"
  if (export HPML_V3="$v3" RESULTS_DIR="$rdir"; "$@") 2>&1 | tee "$ROOT/logs/$name.log"; then touch "$stamp"
  else echo "[FAIL] $name - see $ROOT/logs/$name.log"; exit 1; fi
}
inevl() { (cd "$EVAL" && python "$@"); }

step selftest    1 "$ROOT"     python "$HERE/selftest_op.py"
step smoke       1 "$ROOT"     python "$HERE/smoke_model.py" --out-dir "$ROOT/smoke" $SMOKE
step profile_off 0 "$ROOT/off" inevl -m vllm_eval.profile.profile_breakdown --tag w8a8 $PROF
step profile_on  1 "$ROOT/on"  inevl -m vllm_eval.profile.profile_breakdown --tag w8a8 $PROF
step bench_off   0 "$ROOT/off" inevl -m vllm_eval.bench.bench_perf --tag w8a8 $BENCH
step bench_on    1 "$ROOT/on"  inevl -m vllm_eval.bench.bench_perf --tag w8a8 $BENCH
step ppl_on      1 "$ROOT/on"  inevl -m vllm_eval.bench.eval_ppl --tag w8a8 $PPL
step ppl_off     0 "$ROOT/off" inevl -m vllm_eval.bench.eval_ppl --tag w8a8 $PPL
if want summary; then python "$HERE/summarize.py" --root "$ROOT"; fi

kill $LOGPID 2>/dev/null || true
TAR="$HERE/results_l4${Q}_$(date +%Y%m%d_%H%M%S).tar.gz"
tar czf "$TAR" --exclude='traces' -C "$HERE/results" "$(basename "$ROOT")"
echo "Done. Summary: $ROOT/summary.md   Bundle: $TAR"
