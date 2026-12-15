#!/usr/bin/env bash
# vLLM default-path benchmark on the L4 with the Part 4 setup (vLLM 0.34, torch 2.14+cu130, 1200 MHz). See README.md.
#   QUICK=1 bash run_l4.sh
#   bash run_l4.sh
# env: VENV, CLOCK
set -euo pipefail
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/rmsnorm_int8_bench/.venv}"
CLOCK="${CLOCK:-1200}"
[ -x "$VENV/bin/python" ] || { echo "No env at $VENV. Pass VENV=<the env used for Parts 1/3/4>."; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c "
import torch, vllm, sys
ok = torch.__version__.startswith('2.14') and vllm.__version__.startswith('0.34')
print('stack: torch', torch.__version__, 'vLLM', vllm.__version__, '->', 'OK' if ok else 'WRONG (needs vLLM 0.34 / torch 2.14)')
sys.exit(0 if ok else 1)"

OUT=results/l4; Q=""
if [ "${QUICK:-0}" = 1 ]; then OUT=results/l4_quick; Q="--quick"; fi
mkdir -p "$OUT"
sudo nvidia-smi -pm 1 >/dev/null
sudo nvidia-smi -lgc "${CLOCK},${CLOCK}"
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active \
           --format=csv -lms 500 > "$OUT/gpu_log.csv" &
LOGPID=$!
trap 'kill $LOGPID 2>/dev/null || true; sudo nvidia-smi -rgc >/dev/null 2>&1 || true' EXIT

python bench_default_path.py $Q --out-dir "$OUT" || echo "bench_default_path.py exited non-zero (a check failed?) - see $OUT/correctness.csv"
python summarize_default_path.py "$OUT" || true
kill $LOGPID 2>/dev/null || true
python - "$OUT/gpu_log.csv" <<'EOF'
import csv, statistics, sys
rows = [r for r in list(csv.reader(open(sys.argv[1])))[1:] if len(r) >= 5 and r[4].strip() != "0x0000000000000001"]
if rows:
    mhz = [float(r[1].split()[0]) for r in rows]
    cap = sum(1 for r in rows if int(r[4].strip(), 16) & 0x4) / len(rows)
    print(f"SM clock while busy: median {statistics.median(mhz):.0f} MHz, min {min(mhz):.0f}; power-capped {100*cap:.0f}% of samples")
EOF
tar czf "results_l4_default_path_$(date +%Y%m%d_%H%M%S).tar.gz" "$OUT"
echo "Done: $OUT/summary.md (+ the tarball above)"
