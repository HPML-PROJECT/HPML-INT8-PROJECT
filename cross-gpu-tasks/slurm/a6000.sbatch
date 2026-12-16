#!/bin/bash
# Task 3 (profiling V0-V3 in the small-L2 case) on the A6000 (Insomnia), CUDA 12.9 stack (vLLM 0.23.0, torch 2.11.0+cu129), same env as Task 2's runs.
# Submit from the cross-gpu-tasks folder:   sbatch slurm/a6000.sbatch
# Before the full run, a smoke test:        QUICK=1 sbatch slurm/a6000.sbatch
#SBATCH --job-name=hpml-a6000
#SBATCH --account=edu
#SBATCH --time=02:00:00
# GPU selection: part3.sbatch (Task 2) had no GPU line; its A6000 run landed on node ins094 (results_a6000/env.json).
# Pinning that node reproduces the same hardware. If ins094 is busy or the cluster needs a GPU request, replace this
# with whatever line Nrushad used to get the A6000 (e.g. --gres=gpu:<type>:1). The name check below stops the job
# within seconds if it lands on another GPU.
#SBATCH --gres=gpu:A6000:1
#SBATCH --mail-type=END,FAIL
#SBATCH --output=hpml-a6000_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda/2023.09
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
source ~/.venv-HPML-4/bin/activate                                          # the env used for results_a6000
pip install -q ninja 2>/dev/null || true                                     # builds the standalone kernel

nvidia-smi
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in
  *A6000*) ;;
  *) echo "This job is not on an A6000: fix the GPU selection in slurm/a6000.sbatch"; exit 1 ;;
esac

TASKS="3" QUICK="${QUICK:-0}" bash run_gpu.sh
