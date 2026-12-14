#!/bin/bash
# Insomnia: one job per GPU. Name the GPU type on the command line, from this folder:
#   sbatch --gres=gpu:l40s:1  --export=ALL,GPU_TAG=l40s  ws7_insomnia.sbatch
#   sbatch --gres=gpu:A6000:1 --export=ALL,GPU_TAG=a6000 ws7_insomnia.sbatch
#   smoke test only: add QUICK=1, e.g. --export=ALL,GPU_TAG=l40s,QUICK=1
# The --gres lines are the ones the earlier cross-GPU jobs used (cross-gpu-tasks/slurm/ on branch cross-gpu-tasks-NJ).
# Without --gres the job gets no GPU; with the wrong one, run_ws7.sh stops within seconds (GPU name check).
#SBATCH --job-name=ws7-v1fix
#SBATCH --account=edu
#SBATCH --time=01:30:00
#SBATCH --output=ws7_%j.log

module load anaconda/2023.09
# nvcc: run_ws7.sh uses CUDA_HOME, else nvcc on PATH, else /usr/local/cuda-12.* on the node. If the node has none of
# these, load a 12.x module here (see `module avail cuda`).
cd "${SLURM_SUBMIT_DIR:-$HOME/HPML-INT8-PROJECT/V1fix-llm-comparison}" || exit 1
nvidia-smi
bash run_ws7.sh "${GPU_TAG:?set GPU_TAG, e.g. sbatch --gres=gpu:l40s:1 --export=ALL,GPU_TAG=l40s ws7_insomnia.sbatch}"
