#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/isye6740_project"

mkdir -p Catherine_Task_E/logs/spatial_holdout
mkdir -p Catherine_Task_E/checkpoints/spatial_holdout

for FOLD in 0 1 2 3 4; do
  for KERNEL in 3 1; do

    RUN="convlstm_k${KERNEL}_H6_fold${FOLD}_seed42_e20"

    CHECKPOINT="Catherine_Task_E/checkpoints/spatial_holdout/${RUN}_best.pt"
    LOG="Catherine_Task_E/logs/spatial_holdout/${RUN}.log"

    echo
    echo "========================================="
    echo "Training fold=$FOLD kernel=$KERNEL"
    echo "========================================="

    if [ -f "$CHECKPOINT" ]; then
      echo "Checkpoint exists: $CHECKPOINT"
      echo "Refusing to overwrite an existing run."
      echo "Check its log before deciding whether to rerun."
      exit 1
    fi

    PYTHONPATH="$PWD" \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    ~/ml-venv/bin/python -u \
      Catherine_Task_E/train_convlstm_spatial_fold.py \
      --fold "$FOLD" \
      --kernel-size "$KERNEL" \
      --horizon 6 \
      --seed 42 \
      --epochs 20 \
      --stride 6 \
      --batch-size 4 \
      2>&1 | tee "$LOG"

  done
done

echo
echo "All five spatial folds completed."
