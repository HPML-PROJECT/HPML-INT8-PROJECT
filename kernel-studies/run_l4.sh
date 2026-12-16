#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/rmsnorm_int8_bench/.venv}"
CLOCK="${CLOCK:-1200}"
ONLY="${ONLY:-author energy timeline}"
[ -x "$VENV/bin/python" ] || { echo "No env at $VENV. Pass VENV=<the env used for Parts 1/3/4>."; exit 1; }
source "$VENV/bin/activate"
python -c "
import torch, vllm, sys
ok = torch.__version__.startswith('2.14') and vllm.__version__.startswith('0.34')
print('stack: torch', torch.__version__, 'vLLM', vllm.__version__, '->', 'OK' if ok else 'WRONG (needs vLLM 0.34 / torch 2.14)')
sys.exit(0 if ok else 1)"

COMMIT=$(python -c "from common import AUTHOR_COMMIT; print(AUTHOR_COMMIT)" 2>/dev/null || echo 811ecf9eb75f03d84aef469d546a315a05ea255a)
if [ ! -d int8-linear/.git ]; then git clone -q https://github.com/AshrithaG/int8-linear.git int8-linear; fi
(cd int8-linear && git fetch -q origin "$COMMIT" 2>/dev/null || true; git checkout -q "$COMMIT")
echo "author's kernel at $(cd int8-linear && git rev-parse --short HEAD)"

Q=""; SUF=""
EN_SUF=""; [ "$CLOCK" = 1200 ] || EN_SUF="_${CLOCK}mhz"
if [ "${QUICK:-0}" = 1 ]; then Q="--quick"; SUF="_quick"; fi
mkdir -p results
sudo nvidia-smi -pm 1 >/dev/null
sudo nvidia-smi -lgc "${CLOCK},${CLOCK}"
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active \
           --format=csv -lms 500 > "results/gpu_log${SUF}.csv" &
LOGPID=$!
trap 'kill $LOGPID 2>/dev/null || true; sudo nvidia-smi -rgc >/dev/null 2>&1 || true' EXIT

if [[ " $ONLY " == *" author "* ]]; then
  echo "== Author's kernel vs ours =="
  python bench_author_kernel.py $Q --out-dir "results/author_kernel${SUF}" || echo "Author-kernel benchmark exited non-zero - see above"
fi
if [[ " $ONLY " == *" energy "* ]]; then
  echo "== Energy per call =="
  python measure_energy.py $Q ${ENERGY_TOKENS:+--tokens $ENERGY_TOKENS} --out-dir "results/energy${EN_SUF}${SUF}" || echo "Energy measurement exited non-zero - see above"
fi
if [[ " $ONLY " == *" timeline "* ]]; then
  ROOT="../vllm-v3-plugin/results/l4${SUF}"
  [ -f "$ROOT/on/traces/w8a8_prefill.json" ] || ROOT="../vllm-v3-plugin/results/l4"
  MPL_PATH=""
  if ! python -c "import matplotlib" 2>/dev/null; then
    echo "matplotlib not in the env: installing it into $(pwd)/.mpl for the layer timeline only"
    pip install -q --target "$(pwd)/.mpl" matplotlib && MPL_PATH="$(pwd)/.mpl"
  fi
  if [ -f "$ROOT/on/traces/w8a8_prefill.json" ]; then
    echo "== Layer timeline (from the plugin's traces in $ROOT) =="
    PYTHONPATH="${MPL_PATH}${PYTHONPATH:+:$PYTHONPATH}" python layer_timeline.py --root "$ROOT" --out-dir "results/layer_timeline${SUF}" \
      || echo "Layer timeline failed - see above"
  else
    echo "Layer timeline skipped: no profiler traces in $ROOT (copy vllm-v3-plugin/results/l4/{off,on}/traces/ there first)."
  fi
fi
kill $LOGPID 2>/dev/null || true
TAR="results_kernel_studies${SUF}_$(date +%Y%m%d_%H%M%S).tar.gz"
tar czf "$TAR" results
echo "Done. Bundle: $(pwd)/$TAR"
