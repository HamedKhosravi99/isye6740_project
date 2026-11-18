#!/bin/bash
#SBATCH --job-name=convlstm-summary
#SBATCH --account=gts-ccrozier8
#SBATCH --partition=cpu-small
#SBATCH --qos=embers
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=convlstm-summary-%j.out

set -euo pipefail

cd ~/isye6740_project

module load python/3.11.9
source ~/scratch/isye6740-v100-venv/bin/activate

python -u Catherine_Task_E/summarize_convlstm_seeds.py \
  --horizon "${HORIZON:-6}"
