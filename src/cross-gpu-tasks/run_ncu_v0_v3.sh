#!/usr/bin/env bash
# Nsight Compute profiles of V0-V3, warm and cold. See README.md.
#   bash run_ncu_v0_v3.sh
#   QUICK=1 bash run_ncu_v0_v3.sh
# env: HIDDEN, TOKENS, VARIANTS, CACHES, OUT, PY, CLOCK_CONTROL (base|none), V3_CONFIG
set -euo pipefail
cd "$(dirname "$0")"
HIDDEN="${HIDDEN:-2048}"
TOKENS="${TOKENS:-256 4096 16384}"
VARIANTS="${VARIANTS:-v0 v1 v2 v3}"
CACHES="${CACHES:-cold warm}"
PY="${PY:-python}"
V3_CONFIG="${V3_CONFIG:-r1w8}"
CLOCK_CONTROL="${CLOCK_CONTROL:-base}"
if [ "${QUICK:-0}" = 1 ]; then TOKENS="4096"; CACHES="cold"; fi

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -c 'A-Za-z0-9\n' '_' | sed 's/_*$//')
TAG=$($PY -c "from common import gpu_tag; print(gpu_tag())")
OUT="${OUT:-results/${TAG}_ncu/ncu}"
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
