#!/bin/bash
# Reorient post-run (11-30): after monitor_ro.py exits. Candidates = top 4 on seed 42 (select_ro.py) + seeds 7 / 123, best 3-seed mean ->
# seeds 1001 / 2002. Best: success states saved (seeds 42 / 7 / 123 / 1001 / 2002) -> InsertFromBridge model_5700 from those states
# (insert_bridge/eval_release.py, SHELF_BRIDGE_STATES), distribution vs the bridge-end states (dist_compare.py), end to end on seeds
# 42 7 123 1001 2002 (model_8800 -> reorient -> model_5700, BASE3AX, 256 envs, 12 s), compared with V1 (allrl_v1) and bridge + RL
# insertion (allrl_bridge) on the same seeds.
cd ~/shelf_retrieval
R=experiments/reorient; RUN=$(ls -d logs/rsl_rl/shelf_retrieval_ur5/*_reorient_v1 | tail -1)
M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt
M8800=logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
ev() { [ -f $R/evals/ev_$1_s$2.json ] || timeout 2400 python -u $R/eval_reorient.py --policy $RUN/model_$1.pt --seed $2 --num_envs 256 $3 --out $R/evals/ev_$1_s$2.json > $R/evals/ev_$1_s$2.out 2>&1; }
echo "[$(date '+%H:%M')] POST start, run $RUN" >> $R/post.log
CANDS=$(python3 $R/select_ro.py top 4); echo "candidates (seed 42): $CANDS" >> $R/post.log
for k in $CANDS; do for s in 7 123; do ev $k $s; done; done
BEST=$(python3 $R/select_ro.py best $CANDS); echo "best (3-seed mean): $BEST" >> $R/post.log
mkdir -p $R/handover
for s in 42 7 123 1001 2002; do
  rm -f $R/evals/ev_${BEST}_s$s.json  # re-run with the states saved (deterministic policy; GPU physics may differ slightly from the monitor run)
  ev $BEST $s "--save_states $R/handover/states_${BEST}_s$s.pt"
done
python3 $R/select_ro.py show $CANDS >> $R/post.log
python - <<PY
import torch, glob
L = [torch.load(f, weights_only=False) for f in sorted(glob.glob("$R/handover/states_${BEST}_s*.pt"))]; L = [d for d in L if d]
n = {k for k in L[0] if torch.is_tensor(L[0][k]) and L[0][k].dim() > 0 and L[0][k].shape[0] == len(L[0]["q"])} if L else set()
torch.save({k: torch.cat([d[k] for d in L]) for k in n} | {"joint_names": L[0]["joint_names"]} if L else {}, "$R/handover/states_${BEST}_all.pt")
print("merged", sum(len(d["q"]) for d in L))
PY
for s in 42 7 123; do
  o=$R/handover/m5700_from_${BEST}_s$s; [ -f $o.json ] || SHELF_BRIDGE_STATES=$R/handover/states_${BEST}_all.pt timeout 2400 python -u experiments/insert_bridge/eval_release.py --ckpt $M5700 --seed $s --num_envs 256 --out $o.json > $o.out 2>&1
done
python $R/dist_compare.py $R/handover/states_${BEST}_all.pt > $R/handover/dist_compare.md 2>&1
echo "[$(date '+%H:%M')] evals + handover done" >> $R/post.log
mkdir -p $R/pipeline
pipe() {
  o=$R/pipeline/ro_s$1; [ -f $o.pt ] && return
  BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u $R/pipe_reorient.py --fk_dir scripts/pipeline \
    --seed $1 --num_envs 256 --carry $M8800 --after reorient_rl --reorient $RUN/model_$BEST.pt --insert $M5700 --out $o.pt > $o.out 2>&1
}
export -f pipe; export R RUN BEST M5700 M8800
echo "42 7 123 1001 2002" | tr ' ' '\n' | xargs -P 2 -I{} bash -c 'pipe {}'
for t in allrl_v1 allrl_bridge scripted; do for s in 42 7 123 1001 2002; do ln -sf ../../insert_handoff/pipeline/${t}_s$s.pt $R/pipeline/${t}_s$s.pt; done; done
python - <<PY >> $R/post.log 2>&1
import sys
sys.argv = ["compare.py", "allrl_v1", "allrl_bridge", "ro", "scripted", "--md", "$R/compare_e2e.md"]
src = open("experiments/insert_handoff/compare.py").read().replace('D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")', 'D = "$R/pipeline"')
exec(compile(src, "compare.py", "exec"))
PY
grep -h "^REORIENT" $R/pipeline/ro_s*.out >> $R/post.log
echo "[$(date '+%H:%M')] POST DONE best model_$BEST" >> $R/post.log
