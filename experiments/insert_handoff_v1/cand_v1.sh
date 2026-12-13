#!/bin/bash
# usage: cand_v1.sh "<iters>" "<seeds>" -> evals/ev_<it>_s<seed>.json (V1 task, in-env, record/test.pt)
cd ~/shelf_retrieval
R=logs/rsl_rl/shelf_retrieval_ur5/2026-11-29_16-47-14_insert_handoff_v1b
for it in $1; do for s in $2; do
  timeout 2400 python -u experiments/insert_handoff/eval_release.py --task Isaac-ShelfRetrieval-Place-InsertFromHandoff-Large-V1 \
    --ckpt $R/model_$it.pt --seed $s --num_envs 256 --out experiments/insert_handoff_v1/evals/ev_${it}_s$s.json \
    > experiments/insert_handoff_v1/evals/ev_${it}_s$s.out 2>&1
done; done
