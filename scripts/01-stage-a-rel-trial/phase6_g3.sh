#!/bin/bash
# Phase 6 gate G3: SHARE, real / shuffled / no edges, seeds 0..2, both Stage A tasks, validation only.
# One fresh process per fit, one fit at a time. Skips fits whose record exists (resumable).
cd "$(dirname "$0")/../.."
mkdir -p runs/g3
for task in study-outcome study-adverse; do
  for mode in real shuffled none; do
    for seed in 0 1 2; do
      out=runs/g3/${task}_share_${mode}_s${seed}.json
      [ -f "$out" ] && { echo "skip $out"; continue; }
      PYTHONPATH=src .venv/bin/python -m spatial.train --task $task --model share --mode $mode --seed $seed \
        --out "$out" 2>"${out%.json}.log" | tail -1 || echo "FAILED $out"
    done
  done
done
echo G3_DONE
