#!/bin/bash
# Phase 6 feasibility: 3 epochs, seed 0, validation only, real edges, one fresh process per fit, run one after another.
cd "$(dirname "$0")/../.."
for task in study-adverse study-outcome; do
  for model in share rgcn rgat; do
    PYTHONPATH=src .venv/bin/python -m spatial.train --task $task --model $model --mode real --seed 0 --max-epochs 3 \
      --out runs/feasibility/${task}_${model}_real_s0.json 2>runs/feasibility/${task}_${model}_real_s0.log | tail -1
  done
done
for task in site-success eligibilities-adult; do   # timing only (user's request); metric values are not recorded
  PYTHONPATH=src .venv/bin/python -m spatial.train --task $task --model share --mode real --seed 0 --max-epochs 3 \
    --out runs/feasibility/${task}_share_real_s0.json 2>runs/feasibility/${task}_share_real_s0.log | tail -1
done
echo done
