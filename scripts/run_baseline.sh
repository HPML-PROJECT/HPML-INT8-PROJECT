#!/usr/bin/env bash
# vLLM with its own kernels (V3 off): profile, throughput, perplexity
set -euo pipefail
cd "$(dirname "$0")/.."
PPL_OFF=1 ONLY="profile_off bench_off ppl_off" bash scripts/run.sh configs/v3_plugin_l4.env "$@"
