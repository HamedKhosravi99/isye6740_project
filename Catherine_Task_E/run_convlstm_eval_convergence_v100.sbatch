#!/bin/bash
#SBATCH --job-name=convlstm-e20-eval
#SBATCH --account=gts-ccrozier8
#SBATCH --partition=gpu-v100
#SBATCH --qos=inferno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=convlstm-eval-convergence-%j.out

set -euo pipefail

cd ~/isye6740_project

module load python/3.11.9
source ~/scratch/isye6740-v100-venv/bin/activate

: "${SEED:?SEED must be set}"

echo "Evaluating seed: ${SEED}"

python -u Catherine_Task_E/evaluate_convlstm_convergence.py \
    --seed "${SEED}" \
    --horizon "${HORIZON:-6}" \
    --stride 6 \
    --n-boot 1000
