#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ei_glass_seg
mkdir -p logs

if [ -s logs/paper_sweep.pid ]; then
  old_pid="$(cat logs/paper_sweep.pid)"
  if kill -0 "${old_pid}" 2>/dev/null; then
    echo "paper sweep already running: pid=${old_pid}"
    exit 0
  fi
fi

chmod +x run_paper_sweep.sh
nohup bash run_paper_sweep.sh > logs/paper_sweep.log 2>&1 &
echo $! > logs/paper_sweep.pid
echo "paper sweep pid=$(cat logs/paper_sweep.pid)"
