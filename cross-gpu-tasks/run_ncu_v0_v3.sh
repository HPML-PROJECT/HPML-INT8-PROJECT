#!/usr/bin/env bash
# Task 3: Nsight Compute profiles of V0, V1, V2 and V3 at three input sizes, warm and cold, on this GPU.
# Same metric list and file naming as the Part 2 (WS2) sweep, so its parser works on the reports.
#   bash run_ncu_v0_v3.sh                         # H=2048, T = 256 4096 16384, all 4 variants, cold + warm
#   QUICK=1 bash run_ncu_v0_v3.sh                 # T=4096 only, cold only (~3 min) to test counter access
# env: HIDDEN, TOKENS, VARIANTS, CACHES, OUT, PY, CLOCK_CONTROL (base|none), V3_CONFIG
# Sizes: T=256 is in V1's slow zone on every GPU; T=4096 (42 MB) is slow on L4/L40S but past the A6000's 6 MB L2;
# T=16384 (168 MB) is past every L2.
set -euo pipefail
cd "$(dirname "$0")"
HIDDEN="${HIDDEN:-2048}"
TOKENS="${TOKENS:-256 4096 16384}"
VARIANTS="${VARIANTS:-v0 v1 v2 v3}"
CACHES="${CACHES:-cold warm}"
PY="${PY:-python}"
V3_CONFIG="${V3_CONFIG:-r1w8}"
CLOCK_CONTROL="${CLOCK_CONTROL:-base}"   # base = ncu locks the GPU to its base clock: same rule on every GPU
if [ "${QUICK:-0}" = 1 ]; then TOKENS="4096"; CACHES="cold"; fi

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -c 'A-Za-z0-9\n' '_' | sed 's/_*$//')
TAG=$($PY -c "from common import gpu_tag; print(gpu_tag())")
OUT="${OUT:-results/${TAG}_task3/ncu}"
mkdir -p "$OUT"

METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,\
lts__t_bytes.sum,lts__t_sector_hit_rate.pct,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
launch__registers_per_thread,launch__block_size,launch__grid_size,\
sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,\
smsp__inst_executed.sum,smsp__inst_executed_op_global_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"

echo "== correctness of all four variants before profiling =="
for T in $TOKENS; do $PY profile_v0_v3.py --mode verify --tokens "$T" --hidden "$HIDDEN" --v3-config "$V3_CONFIG"; done

for cache in $CACHES; do
  case $cache in cold) CC=all;; warm) CC=none;; *) echo "bad cache mode $cache"; exit 1;; esac
  for v in $VARIANTS; do
    for T in $TOKENS; do
      name="${v}_${GPU}_H${HIDDEN}_T${T}_${cache}"
      echo ">>> $name (cache-control=$CC, clock-control=$CLOCK_CONTROL)"
      ncu --set full --metrics "$METRICS" \
          --cache-control "$CC" --clock-control "$CLOCK_CONTROL" \
          --nvtx --nvtx-include "target/" \
          -f -o "$OUT/$name" \
          $PY profile_v0_v3.py --variant "$v" --tokens "$T" --hidden "$HIDDEN" --v3-config "$V3_CONFIG" --iters 3
    done
  done
done
$PY parse_ncu_v0_v3.py "$OUT"
echo "Done. Reports in $OUT/, tables in $(dirname "$OUT")/"
