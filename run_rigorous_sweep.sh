#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ei_glass_seg
mkdir -p logs results_rigorous runs_rigorous

EPOCHS="${EPOCHS:-16}"
TRAIN_COUNT="${TRAIN_COUNT:-1600}"
VAL_COUNT="${VAL_COUNT:-400}"
TEST_COUNT="${TEST_COUNT:-0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-2}"
SEED="${SEED:-42}"

echo "[rigorous_sweep] start $(date '+%F %T %Z')"
echo "[rigorous_sweep] epochs=${EPOCHS} train=${TRAIN_COUNT} val=${VAL_COUNT} test=${TEST_COUNT:-full}"

for EXP in rgb rgb_unetpp rgb_p rgb_p_rgb_edge rgb_p_polar_edge full; do
  echo "[rigorous_sweep] running ${EXP} $(date '+%F %T %Z')"
  /root/miniconda3/bin/python src/train_rigorous_unet.py \
    --experiment "${EXP}" \
    --epochs "${EPOCHS}" \
    --train-count "${TRAIN_COUNT}" \
    --val-count "${VAL_COUNT}" \
    --test-count "${TEST_COUNT}" \
    --batch-size "${BATCH_SIZE}" \
    --image-size "${IMAGE_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --seed "${SEED}"
  /root/miniconda3/bin/python src/summarize_rigorous_runs.py
done

echo "[rigorous_sweep] done $(date '+%F %T %Z')"
