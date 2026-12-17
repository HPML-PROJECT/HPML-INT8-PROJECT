#!/bin/bash
#SBATCH --account=edu
#SBATCH --partition=rcs1
#SBATCH --time=01:00:00
#SBATCH --output=part3_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=naj2139@columbia.edu

module load anaconda/2023.09
source ~/.venv-HPML-4/bin/activate
cd ~/HPML-INT8-PROJECT/src/triton-v3

nvidia-smi
python test_edge_cases.py
python bench_rmsnorm_int8.py --variants V0 V1 V2 V3 --residual on --dtypes bf16 \
    --hidden 2048 4096 --tokens 8 64 256 1024 2048 4096 8192 16384 --reps 100 \
    --out-dir results_$GPU
python summarize_v3.py results_$GPU
