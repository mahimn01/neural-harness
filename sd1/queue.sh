#!/bin/zsh
# Run SD1 generation arms one after another, with the Phase 0 disk and memory watchdog.
#
# What it does: for each spec "split|arm|seed|batch" given as an argument, runs
# sd1/run_arm.py (skipped if that arm already finished), checking free disk and memory
# once a minute. Stops everything and writes tmp/BLOCKED-DISK.txt if free disk falls
# below 8 GB (the SD1 brief's floor), or tmp/BLOCKED-MEMORY.txt if system free memory
# stays under 12% for two readings (a runaway run must not thrash the Mac).
#
# Run:     zsh sd1/queue.sh "validation|base|0|64" "validation|astra|0|64" ...
# Changes: runs/sd1/gen/* via run_arm.py; progress goes to stdout.
set -euo pipefail
cd "${0:A:h}/.."
mkdir -p tmp
FLOOR_GB=8
MEM_FLOOR_PCT=12
free_gb() { df -g / | awk 'NR==2 {print $4}'; }
free_mem_pct() { memory_pressure | awk -F': ' '/free percentage/ {print int($2)}'; }

for spec in "$@"; do
  IFS='|' read -r split arm seed batch <<< "$spec"
  if (( $(free_gb) < FLOOR_GB )); then
    echo "free disk $(free_gb) GB < ${FLOOR_GB} GB before $spec at $(date)" > tmp/BLOCKED-DISK.txt; exit 1
  fi
  echo "=== $spec start $(date) free $(free_gb)GB"
  .venv/bin/python sd1/run_arm.py --split "$split" --arm "$arm" --seed "$seed" --batch "$batch" &
  pid=$!
  low_mem=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    mem=$(free_mem_pct)
    echo "  watchdog $(date +%H:%M) disk free $(free_gb)GB, memory free ${mem}%"
    if (( $(free_gb) < FLOOR_GB )); then
      kill $pid; echo "free disk $(free_gb) GB < ${FLOOR_GB} GB during $spec at $(date)" > tmp/BLOCKED-DISK.txt; exit 1
    fi
    if (( mem < MEM_FLOOR_PCT )); then low_mem=$((low_mem + 1)); else low_mem=0; fi
    if (( low_mem >= 2 )); then
      kill $pid; echo "system free memory ${mem}% < ${MEM_FLOOR_PCT}% twice during $spec at $(date)" > tmp/BLOCKED-MEMORY.txt; exit 1
    fi
  done
  wait $pid
  echo "=== $spec end $(date)"
done
