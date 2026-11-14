#!/bin/bash
#SBATCH --job-name=catherine-v100
#SBATCH --account=gts-ccrozier8
#SBATCH --partition=gpu-v100
#SBATCH --qos=inferno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=convlstm-v100-%j.out

set -e

cd ~/isye6740_project
module load python/3.11.9
source ~/scratch/isye6740-v100-venv/bin/activate

python -u Catherine_Task_E/train_convlstm.py