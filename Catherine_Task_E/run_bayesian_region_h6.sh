#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/isye6740_project"

mkdir -p Catherine_Task_E/logs/bayesian_region

for PART in wet gamma; do
  for VARIANT in ind bym; do

    RUN="${PART}_region_${VARIANT}_H6_svi500"

    CHECKPOINT="Catherine_Task_E/checkpoints/${RUN}.npz"
    LOG="Catherine_Task_E/logs/bayesian_region/${RUN}.log"

    echo
    echo "=========================================="
    echo "Training: ${PART} + Region + ${VARIANT}"
    echo "=========================================="

    if [ -f "$CHECKPOINT" ]; then
      echo "Checkpoint already exists: $CHECKPOINT"
      echo "Refusing to overwrite."
      exit 1
    fi

    if [ "$PART" = "wet" ]; then
      BATCH_SIZE=64
    else
      BATCH_SIZE=2048
    fi

    PYTHONPATH="$PWD" \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false" \
    ~/bayes-venv/bin/python -u \
      Catherine_Task_E/train_bayesian_region_h6.py \
      --part "$PART" \
      --variant "$VARIANT" \
      --steps 500 \
      --draws 64 \
      --batch-size "$BATCH_SIZE" \
      --lr 0.0005 \
      2>&1 | tee "$LOG"

  done
done

echo
echo "All four Region Hierarchical Bayesian models completed."
