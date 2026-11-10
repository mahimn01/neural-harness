#!/bin/zsh
# Phase 0 full run: every MATH-500 pilot arm, one after another, then the summary table.
#
# What it does: runs run_eval.py for each arm on the same seeded 100-problem subset
# (8,192-token cap, blog sampling, batch 32), then summarize.py. The last arm,
# edited_32k, repeats `edited` at the blog's 32,768-token cap (batch 16) to check this
# harness against the published 32k numbers.
# Disk safety: nothing is downloaded and each arm writes well under 10 MB, but free space
# on this Mac fluctuates, so a watchdog logs free space every minute and stops the run
# (writing tmp/BLOCKED-DISK.txt) if it falls below FLOOR_GB.
# Memory safety: the same watchdog stops the arm (tmp/BLOCKED-MEMORY.txt) if system-wide
# free memory stays under MEM_FLOOR_PCT for two readings, so a runaway run cannot thrash
# the Mac for other jobs.
# Arms already finished (runs/<tag>.meta.json exists) are skipped, so a rerun resumes.
#
# Run:     cd ~/Documents/Dev/neural-harness && zsh run_p0.sh
# Changes: writes runs/<tag>.jsonl, .text.jsonl.gz, .meta.json, runs/summary.*; logs to tmp/p0-run.log.
set -euo pipefail
cd "${0:A:h}"
mkdir -p tmp runs
FLOOR_GB=5
MEM_FLOOR_PCT=12

free_gb() { df -g / | awk 'NR==2 {print $4}'; }
free_mem_pct() { memory_pressure | awk -F': ' '/free percentage/ {print int($2)}'; }
block() { echo "free disk $(free_gb) GB < ${FLOOR_GB} GB during $1 at $(date)" > tmp/BLOCKED-DISK.txt; echo "BLOCKED: disk ($1)"; }

arms=(
  "edited|edited|"
  "base|base|"
  "adapter_s1.0|adapter@1.0|"
  "adapter_s0.5|adapter@0.5|"
  "adapter_s1.5|adapter@1.5|"
  "base_budget6k|base|--think-budget 6000"
  "base_nothink|base|--no-thinking"
  "edited_budget6k|edited|--think-budget 6000"
  "edited_32k|edited|--max-tokens 32768 --batch 16"
)

for spec in "${arms[@]}"; do
  IFS='|' read -r tag arm extra <<< "$spec"
  if [[ -f runs/$tag.meta.json ]]; then
    echo "skip $tag (done)"; continue
  fi
  if (( $(free_gb) < FLOOR_GB )); then block "$tag (before start)"; exit 1; fi
  echo "=== $tag ($arm $extra) start $(date) free $(free_gb)GB"
  .venv/bin/python run_eval.py --arm "$arm" --tag "$tag" --n 100 --batch 32 ${=extra} &
  pid=$!
  # Watchdog: one disk and memory reading per minute while the arm runs.
  low_mem=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    mem=$(free_mem_pct)
    echo "  watchdog $(date +%H:%M) disk free $(free_gb)GB, memory free ${mem}%"
    if (( $(free_gb) < FLOOR_GB )); then kill $pid; block "$tag"; exit 1; fi
    if (( mem < MEM_FLOOR_PCT )); then low_mem=$((low_mem + 1)); else low_mem=0; fi
    if (( low_mem >= 2 )); then
      kill $pid
      echo "system free memory ${mem}% < ${MEM_FLOOR_PCT}% twice during $tag at $(date)" > tmp/BLOCKED-MEMORY.txt
      echo "BLOCKED: memory ($tag)"; exit 1
    fi
  done
  wait $pid
  echo "=== $tag end $(date)"
done
.venv/bin/python summarize.py
