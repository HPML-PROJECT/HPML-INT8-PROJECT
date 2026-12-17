#!/usr/bin/env bash
# vLLM with V3 (plugin on): correctness checks, profile, throughput, perplexity, then the off/on summary
set -euo pipefail
cd "$(dirname "$0")/.."
ONLY="selftest smoke profile_on bench_on ppl_on summary" bash scripts/run.sh configs/v3_plugin_l4.env "$@"
