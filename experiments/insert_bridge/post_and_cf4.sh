#!/bin/bash
# 11-30: after the InsertFromBridge run: (1) candidate selection (top 4 by seed-42 seated -> seeds 7, 123), (2) best 3-seed mean ->
# held-out seeds 1001 / 2002, (3) end-to-end on the same 5 seeds as scripted / V1 (run_pipe.sh bridge_rl), (4) compare table,
# then (5) start Place-CarryFix4-Large-V0 from model_8800 (max 5 h, monitor_cf4.py).
cd ~/shelf_retrieval
B=experiments/insert_bridge; RUN=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0
while kill -0 2758876 2>/dev/null; do sleep 20; done
echo "[$(date '+%H:%M')] monitor done" >> $B/post.log
ev() { [ -f $B/evals/ev_$1_s$2.json ] || timeout 2400 python -u $B/eval_release.py --ckpt $RUN/model_$1.pt --seed $2 --num_envs 256 --out $B/evals/ev_$1_s$2.json > $B/evals/ev_$1_s$2.out 2>&1; }
CANDS=$(python - <<'PY'
import json, glob, re
r = {int(re.search(r"ev_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("experiments/insert_bridge/evals/ev_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
echo "[$(date '+%H:%M')] candidates (top 4 seed 42): $CANDS" >> $B/post.log
for k in $CANDS; do ev $k 7 & ev $k 123; wait; done
BEST=$(python - "$CANDS" <<'PY'
import json, sys
best = None
for k in sys.argv[1].split():
    v = [json.load(open(f"experiments/insert_bridge/evals/ev_{k}_s{s}.json"))["seated"] for s in (42, 7, 123)]
    m = sum(v) / 3; print(f"cand {k}: {v} mean {m:.1f}", file=open("experiments/insert_bridge/post.log", "a"))
    if best is None or m > best[1]: best = (k, m)
print(best[0])
PY
)
echo "[$(date '+%H:%M')] best 3-seed: model_$BEST" >> $B/post.log
ev $BEST 1001 & ev $BEST 2002; wait
python -c "import json;print('held-out', [json.load(open(f'$B/evals/ev_${BEST}_s{s}.json'))['seated'] for s in (1001,2002)])" >> $B/post.log
bash experiments/insert_handoff/run_pipe.sh bridge_rl allrl_bridge "42 7 123 1001 2002" $RUN/model_$BEST.pt 3 >> $B/post.log 2>&1
(cd experiments/insert_handoff && python compare.py scripted allrl_v1 allrl_bridge --md ../insert_bridge/compare_e2e.md) >> $B/post.log 2>&1
echo "[$(date '+%H:%M')] POST DONE best model_$BEST" >> $B/post.log
# ---- CarryFix4
C=experiments/carryfix4_large
python -u scripts/rsl_rl/train.py --task Isaac-ShelfRetrieval-Place-CarryFix4-Large-V0 --num_envs 256 --seed 42 --headless \
  --resume --load_run 2026-11-28_16-59-28_carryfix3_large --checkpoint model_8800.pt --max_iterations 20000 --run_name carryfix4_large \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 > $C/train_console.log 2>&1 &
TP=$!; sleep 1
nohup python -u $C/monitor_cf4.py $TP $C/train_console.log carryfix4_large 5.0 > $C/monitor_console.log 2>&1 &
echo "cf4 train $TP monitor $! started $(date '+%m-%d %H:%M')" >> $C/pids.txt
echo "[$(date '+%H:%M')] CF4 started train $TP" >> $B/post.log
