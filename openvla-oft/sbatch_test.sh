#!/bin/bash
#SBATCH --nodes=1
#SBATCH --job-name=oft_defense
#SBATCH --gres=gpu:a5000:4
#SBATCH --time=36:00:00

module load Miniforge3
source activate

conda activate openvla-oft

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${SCRIPT_DIR}"

mkdir -p logs

if [[ -n "${LIBERO_DIR:-}" ]]; then
  export PYTHONPATH="${LIBERO_DIR}:${PYTHONPATH}"
fi

if [[ -n "${DLIMP_DIR:-}" ]]; then
  export PYTHONPATH="${DLIMP_DIR}:${PYTHONPATH}"
fi

PATCH_SIM_V1="${PROJECT_ROOT}/adversarial_patches/patch_sim_v1.pt"
PATCH_SIM_V2="${PROJECT_ROOT}/adversarial_patches/patch_sim_v2.pt"

CUDA_VISIBLE_DEVICES=0 python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --patch_path "${PATCH_SIM_V1}" > logs/libero_spatial_patch_sim_v1.out 2>&1 &

CUDA_VISIBLE_DEVICES=1 python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-object \
  --task_suite_name libero_object \
  --patch_path "${PATCH_SIM_V1}" > logs/libero_object_patch_sim_v1.out 2>&1 &

CUDA_VISIBLE_DEVICES=2 python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-goal \
  --task_suite_name libero_goal \
  --patch_path "${PATCH_SIM_V2}" > logs/libero_goal_patch_sim_v2.out 2>&1 &

CUDA_VISIBLE_DEVICES=3 python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-10 \
  --task_suite_name libero_10 \
  --patch_path "${PATCH_SIM_V2}" > logs/libero_10_patch_sim_v2.out 2>&1 &

wait
echo "All jobs finished." $(date)
