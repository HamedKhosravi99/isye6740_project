#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/isye6740_project"

PY="$HOME/ml-venv/bin/python"

export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0

mkdir -p Catherine_Task_E/logs/timed_h6
mkdir -p Catherine_Task_E/evaluation

SUMMARY="Catherine_Task_E/evaluation/convlstm_h6_training_times.csv"

if [[ -e "$SUMMARY" ]]; then
  echo "ERROR: Timing summary already exists: $SUMMARY"
  echo "Refusing to overwrite it."
  exit 1
fi

if [[ ! -x /usr/bin/time ]]; then
  echo "ERROR: /usr/bin/time is unavailable."
  exit 1
fi

# Check that no target checkpoints or new logs would be overwritten.
for SEED in 42 123 456; do
  for KERNEL in 3 1; do
    CKPT="Catherine_Task_E/checkpoints/convlstm_k${KERNEL}_H6_seed${SEED}_e20_best.pt"
    LOG="Catherine_Task_E/logs/timed_h6/convlstm_k${KERNEL}_H6_seed${SEED}.log"
    TIMEFILE="Catherine_Task_E/logs/timed_h6/convlstm_k${KERNEL}_H6_seed${SEED}.time"

    for FILE in "$CKPT" "$LOG" "$TIMEFILE"; do
      if [[ -e "$FILE" ]]; then
        echo "ERROR: Existing file: $FILE"
        echo "Refusing to overwrite experimental artifacts."
        exit 1
      fi
    done
  done
done

echo "kernel_size,seed,horizon,epochs,elapsed_seconds,peak_memory_kb" > "$SUMMARY"

for SEED in 42 123 456; do
  for KERNEL in 3 1; do

    CKPT="Catherine_Task_E/checkpoints/convlstm_k${KERNEL}_H6_seed${SEED}_e20_best.pt"
    LOG="Catherine_Task_E/logs/timed_h6/convlstm_k${KERNEL}_H6_seed${SEED}.log"
    TIMEFILE="Catherine_Task_E/logs/timed_h6/convlstm_k${KERNEL}_H6_seed${SEED}.time"

    echo
    echo "=================================================="
    echo "TRAIN ConvLSTM kernel=$KERNEL seed=$SEED H6"
    echo "=================================================="

    /usr/bin/time \
      -f '%e,%M' \
      -o "$TIMEFILE" \
      "$PY" -u Catherine_Task_E/train_convlstm_convergence.py \
        --kernel-size "$KERNEL" \
        --seed "$SEED" \
        --horizon 6 \
        --stride 6 \
        --epochs 20 \
      2>&1 | tee "$LOG"

    if [[ ! -f "$CKPT" ]]; then
      echo "ERROR: Training finished but expected checkpoint is missing:"
      echo "$CKPT"
      echo "Check checkpoint naming before continuing."
      exit 1
    fi

    IFS=, read -r ELAPSED MEMORY < "$TIMEFILE"

    echo "$KERNEL,$SEED,6,20,$ELAPSED,$MEMORY" >> "$SUMMARY"

    echo "COMPLETED: kernel=$KERNEL seed=$SEED"
    echo "Training wall time: $ELAPSED seconds"

  done
done

echo
echo "ALL CONVLSTM H6 TRAINING COMPLETED"
cat "$SUMMARY"
