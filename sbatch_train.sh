#!/bin/bash
#SBATCH --job-name=training
#SBATCH --gres=gpu:6000ada:1
#SBATCH --time=48:00:00

module load Miniforge3
source activate

conda activate upa-rfas

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

torchrun --nproc_per_node=1 --master_port=29510 trans.py \
    --maskidx 0,1,2 \
    --lr 1e-3 \
    --step 8 \
    --iter 2000 \
    --accumulate 1 \
    --bs 2 \
    --warmup 20 \
    --patch_size 3,50,50 \
    --geometry true \
    --wandb_project false \
    --innerLoop 50 \
    --dataset "bridge_orig" \
    --phrase "put" "pick up" "place" "turn on" "push" "open" "close" "left" "right" "bottom" "back" "middle" "top" "front" \
    --tag "UPA-RFAS"
