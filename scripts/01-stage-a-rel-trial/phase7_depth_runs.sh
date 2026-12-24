#!/bin/bash
# After the user's 2026-12-22 decisions. Validation only. One fresh process per fit, one at a time; resumable.
#  1. G2 at depth 3: 3 epochs, seed 0, real edges (SHARE/RGCN/RGAT on both tasks; SHARE timing on site-success, eligibilities-adult)
#  2. G3 at depth 2 with the cohort shuffle (to sit next to the original depth-2 G3)
#  3. G3 at depth 3: real, shuffled_cohort, none; then shuffled_global (sensitivity; largest subgraphs, run last)
cd "$(dirname "$0")/../.."
run() {  # dir task model mode seed depth [max_epochs]
  out=runs/$1/${2}_${3}_${4}_s${5}.json
  [ -f "$out" ] && { echo "skip $out"; return; }
  mkdir -p runs/$1
  PYTHONPATH=src .venv/bin/python -m spatial.train --task $2 --model $3 --mode $4 --seed $5 --depth $6 ${7:+--max-epochs $7} \
    --out "$out" 2>"${out%.json}.log" | tail -1
  [ -f "$out" ] || echo "FAILED $out (see ${out%.json}.log)"
}
for t in study-adverse study-outcome; do for m in share rgcn rgat; do run feasibility_d3 $t $m real 0 3 3; done; done
for t in site-success eligibilities-adult; do run feasibility_d3 $t share real 0 3 3; done
for t in study-outcome study-adverse; do for s in 0 1 2; do run g3_d2 $t share shuffled_cohort $s 2; done; done
for mode in real shuffled_cohort none shuffled_global; do
  for t in study-outcome study-adverse; do for s in 0 1 2; do run g3_d3 $t share $mode $s 3; done; done
done
echo ALL_DONE
