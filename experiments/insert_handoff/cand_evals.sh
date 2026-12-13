#!/bin/bash
# usage: cand_evals.sh <tag> <ckpt> "<seeds>"  -> evals/ev_<tag>_s<seed>.json (in-env, record/test.pt)
cd ~/shelf_retrieval
for s in $3; do
  timeout 2400 python -u experiments/insert_handoff/eval_insert.py --ckpt $2 --seed $s --num_envs 256 \
    --out experiments/insert_handoff/evals/ev_$1_s$s.json > experiments/insert_handoff/evals/ev_$1_s$s.out 2>&1
  grep -h "^EVAL" experiments/insert_handoff/evals/ev_$1_s$s.out | cut -c1-200
done
