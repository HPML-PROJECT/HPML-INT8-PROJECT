#!/bin/bash
# Tasks 5 and 9 (fixed V1 copy, fused FP8) on the L40S (Insomnia), CUDA 12.9 stack (vLLM 0.23.0, torch 2.11.0+cu129), same env as Task 2's runs.
# Submit from the cross-gpu-tasks folder:   sbatch slurm/l40s.sbatch
# Before the full run, a smoke test:        QUICK=1 sbatch slurm/l40s.sbatch
#SBATCH --job-name=hpml-l40s
#SBATCH --account=edu
#SBATCH --time=01:30:00
# GPU selection: part3.sbatch (Task 2) had no GPU line; its L40S run landed on node ins059 (results_l40s/env.json).
# Pinning that node reproduces the same hardware. If ins059 is busy or the cluster needs a GPU request, replace this
# with whatever line Nrushad used to get the L40S (e.g. --gres=gpu:<type>:1). The name check below stops the job
# within seconds if it lands on another GPU.
#SBATCH --gres=gpu:l40s:1
#SBATCH --mail-type=END,FAIL
#SBATCH --output=hpml-l40s_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda/2023.09
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
source ~/.venv-HPML-4/bin/activate                                          # the env used for results_l40s
pip install -q ninja 2>/dev/null || true                                     # builds the standalone kernel

nvidia-smi
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in
  *L40S*) ;;
  *) echo "This job is not on an L40S: fix the GPU selection in slurm/l40s.sbatch"; exit 1 ;;
esac

TASKS="5 9" QUICK="${QUICK:-0}" bash run_gpu.sh
