#!/usr/bin/env bash
# Tasks 3, 5 and 9 on the Google Cloud L4, on the SAME CUDA 12.9 stack as the A6000/L40S runs
# (vLLM 0.23.0, torch 2.11.0+cu129, Triton 3.6.0), i.e. the stack of triton-v3/results_l4.
#   cd ~/HPML-INT8-PROJECT/cross-gpu-tasks
#   QUICK=1 bash run_l4.sh      # ~10 min smoke test
#   bash run_l4.sh              # full run (~1 h)
# env: VENV  the Python env to use. Best: the env of the existing cu129 L4 run (triton-v3/results_l4), e.g.
#            VENV=/path/to/that/venv bash run_l4.sh. If VENV does not exist it is created from Nrushad's exact
#            package list (vllm-evaluation/requirements-l40s-cu129.txt), not from a bare `pip install vllm`, which can
#            swap in a different PyTorch build. Default ~/venv_cu129.
#      CLOCK (default 1200 MHz, as the midpoint L4 runs), TASKS
set -euo pipefail
cd "$(dirname "$0")"
VENV="${VENV:-$HOME/venv_cu129}"
export CLOCK="${CLOCK:-1200}" TASKS="${TASKS:-3 5 9}" SUDO_NCU=1

# 1. Python env on the cross-GPU stack (kept separate from the midpoint vLLM 0.34 env used by Tasks 1/4/6/10/11)
REQ="../vllm-evaluation/requirements-l40s-cu129.txt"
if [ ! -x "$VENV/bin/python" ]; then
  [ -f "$REQ" ] || { echo "missing $REQ (merge Nrushad's branch first) - or pass VENV=<existing cu129 env>"; exit 1; }
  echo "== creating $VENV from $REQ (torch 2.11.0+cu129, vLLM 0.23.0+cu129 wheel, Triton 3.6.0) =="
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  # +cu129 torch wheels live on the PyTorch index; the vLLM cu129 wheel is pinned by URL inside the file
  "$VENV/bin/pip" install -q -r "$REQ" --extra-index-url https://download.pytorch.org/whl/cu129
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q ninja >/dev/null 2>&1 || true
# stop now (not after an hour) if the env is not the cross-GPU stack
python -c "
import torch, vllm, triton, sys
ok = torch.__version__ == '2.11.0+cu129' and vllm.__version__.startswith('0.23.0') and triton.__version__ == '3.6.0'
print('stack:', torch.__version__, 'vLLM', vllm.__version__, 'Triton', triton.__version__, '->', 'OK' if ok else 'WRONG')
sys.exit(0 if ok else 1)" || { echo "This env is not the cross-GPU stack. Use VENV=<the env of results_l4>."; exit 1; }

# 2. CUDA 12.x compiler for the standalone kernel (torch cu129 refuses to build with nvcc 13), plus ncu
pick_cuda() { for d in /usr/local/cuda-12.9 /usr/local/cuda-12.*; do [ -x "$d/bin/nvcc" ] && { echo "$d"; return; }; done; }
CUDA12="$(pick_cuda || true)"
if [ -z "$CUDA12" ] && [[ " $TASKS " == *" 5 "* || " $TASKS " == *" 9 "* ]]; then
  echo "== installing the CUDA 12.9 toolkit (compiler only, the driver is not touched) =="
  sudo apt-get update -qq && sudo apt-get install -y -qq cuda-toolkit-12-9
  CUDA12="$(pick_cuda)"
fi
if [ -n "$CUDA12" ]; then export CUDA_HOME="$CUDA12"; export PATH="$CUDA12/bin:$PATH"; fi
for d in /usr/local/cuda*/bin; do [ -x "$d/ncu" ] && { PATH="$PATH:$d"; break; }; done

bash run_gpu.sh
