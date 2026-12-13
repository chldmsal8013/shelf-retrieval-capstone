#!/bin/bash
# Reorient V3 post-run (12-01): candidates = top 4 on seed 42 (v3/evals, V3 success range) + seeds 7 / 123 -> best 3-seed mean -> 1001 / 2002.
# Best: success states saved (5 seeds) -> InsertFromBridge model_5700 from those states, distribution vs the bridge-end states,
# then end to end (pipe_modes.sh): v3sw (causal switch at the V3 range), best (best-moment hand-over), plat (plateau switch).
cd ~/shelf_retrieval
export RO_OUT=$(pwd)/experiments/reorient/v3; R=experiments/reorient/v3; RUN=$(ls -d logs/rsl_rl/shelf_retrieval_ur5/*_reorient_v3 | tail -1)
TASK3=Isaac-ShelfRetrieval-Reorient-FromHandoff-Large-V3
M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt
ev() { [ -f $R/evals/ev_$1_s$2.json ] || timeout 2400 python -u experiments/reorient/eval_reorient.py --task $TASK3 --policy $RUN/model_$1.pt --seed $2 --num_envs 256 $3 --out $R/evals/ev_$1_s$2.json > $R/evals/ev_$1_s$2.out 2>&1; }
echo "[$(date '+%H:%M')] POST start, run $RUN" >> $R/post.log
CANDS=$(python3 experiments/reorient/select_ro.py top 4); echo "candidates (seed 42): $CANDS" >> $R/post.log
for k in $CANDS; do for s in 7 123; do ev $k $s; done; done
BEST=$(python3 experiments/reorient/select_ro.py best $CANDS); echo "best (3-seed mean): $BEST" >> $R/post.log
mkdir -p $R/handover
for s in 42 7 123 1001 2002; do rm -f $R/evals/ev_${BEST}_s$s.json; ev $BEST $s "--save_states $R/handover/states_${BEST}_s$s.pt"; done
python3 experiments/reorient/select_ro.py show $CANDS >> $R/post.log
python - <<PY >> $R/post.log 2>&1
import torch, glob
L = [torch.load(f, weights_only=False) for f in sorted(glob.glob("$R/handover/states_${BEST}_s*.pt"))]; L = [d for d in L if d]
n = {k for k in L[0] if torch.is_tensor(L[0][k]) and L[0][k].dim() > 0 and L[0][k].shape[0] == len(L[0]["q"])} if L else set()
torch.save({k: torch.cat([d[k] for d in L]) for k in n} | {"joint_names": L[0]["joint_names"]} if L else {}, "$R/handover/states_${BEST}_all.pt")
print("merged success states", sum(len(d["q"]) for d in L))
PY
for s in 42 7 123; do
  o=$R/handover/m5700_from_${BEST}_s$s; [ -f $o.json ] || SHELF_BRIDGE_STATES=$R/handover/states_${BEST}_all.pt timeout 2400 python -u experiments/insert_bridge/eval_release.py --ckpt $M5700 --seed $s --num_envs 256 --out $o.json > $o.out 2>&1
done
python experiments/reorient/dist_compare.py $R/handover/states_${BEST}_all.pt > $R/handover/dist_compare.md 2>&1
echo "[$(date '+%H:%M')] evals + handover done" >> $R/post.log
experiments/reorient/pipe_modes.sh $RUN/model_$BEST.pt $R/e2e "v3sw best plat"
echo "[$(date '+%H:%M')] POST DONE best model_$BEST" >> $R/post.log
