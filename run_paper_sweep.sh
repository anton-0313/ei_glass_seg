#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ei_glass_seg

PY=/root/miniconda3/bin/python
COMMON="--epochs 20 --train-limit 1600 --val-limit 800 --batch-size 8 --image-size 256 --num-workers 2"

echo "paper sweep started at $(date)"
echo "common: ${COMMON}"

${PY} src/train_zip_unet.py --experiment rgb ${COMMON}
${PY} src/train_zip_unet.py --experiment rgb_p ${COMMON}
${PY} src/train_zip_unet.py --experiment rgb_p_edge ${COMMON}
${PY} src/train_zip_unet.py --experiment full ${COMMON}
${PY} src/summarize_runs.py

echo "paper sweep finished at $(date)"
