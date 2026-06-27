#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ei_glass_seg
mkdir -p logs runs_rigorous results_rigorous

WAIT_PID=""
if [ -f logs/rigorous_sweep.pid ]; then
  WAIT_PID="$(cat logs/rigorous_sweep.pid || true)"
fi

if [ -n "${WAIT_PID}" ]; then
  echo "[unetpp_after] waiting for rigorous sweep pid=${WAIT_PID} $(date '+%F %T %Z')"
  while kill -0 "${WAIT_PID}" >/dev/null 2>&1; do
    sleep 60
  done
fi

echo "[unetpp_after] start rgb_unetpp $(date '+%F %T %Z')"
/root/miniconda3/bin/python src/train_rigorous_unet.py \
  --experiment rgb_unetpp \
  --epochs "${EPOCHS:-20}" \
  --train-count "${TRAIN_COUNT:-1600}" \
  --val-count "${VAL_COUNT:-400}" \
  --test-count "${TEST_COUNT:-0}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --image-size "${IMAGE_SIZE:-256}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --seed "${SEED:-42}"

/root/miniconda3/bin/python src/summarize_rigorous_runs.py
echo "[unetpp_after] done $(date '+%F %T %Z')"
