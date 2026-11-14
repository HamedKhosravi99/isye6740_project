#!/bin/bash
#SBATCH --job-name=catherine-convlstm
#SBATCH --account=gts-ccrozier8
#SBATCH --partition=gpu-a100
#SBATCH --qos=inferno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=convlstm-%j.out

set -e

cd ~/isye6740_project

# Activate Python environment
module load python/3.11.9
source ~/scratch/isye6740-venv/bin/activate

# Run the training test
python -u Catherine_Task_E/train_convlstm.py