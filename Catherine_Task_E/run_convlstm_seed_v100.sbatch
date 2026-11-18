#!/bin/bash
#SBATCH --job-name=convlstm-seed
#SBATCH --account=gts-ccrozier8
#SBATCH --partition=gpu-v100
#SBATCH --qos=inferno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=convlstm-seed-%j.out

set -euo pipefail

cd ~/isye6740_project

module load python/3.11.9
source ~/scratch/isye6740-v100-venv/bin/activate

: "${KERNEL_SIZE:?KERNEL_SIZE must be set}"
: "${SEED:?SEED must be set}"

echo "Kernel size: ${KERNEL_SIZE}"
echo "Seed: ${SEED}"

python -u Catherine_Task_E/train_convlstm_full.py \
    --kernel-size "${KERNEL_SIZE}" \
    --seed "${SEED}" \
    --epochs 5 \
    --horizon "${HORIZON:-6}" \
    --stride 6
