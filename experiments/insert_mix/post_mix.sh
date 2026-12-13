#!/bin/bash
# 12-01 after the insert_mix monitor exits: selection (select_mix.py) -> 1001/2002 -> end to end, 5 seeds x 256 envs:
#   mix_v3sw = model_8800 -> Reorient V3 model_10600 (V3-range switch) -> NEW insertion (clampshift frame)
#   mix_best = same, best-moment hand-over (best_restore)
#   mix_bridge = model_8800 -> scripted bridge -> NEW insertion (clampshift frame)
# against the same chains with model_5700 (reorient/v3/e2e v3sw / best, insert_handoff/pipeline allrl_bridge).
cd ~/shelf_retrieval
X=experiments/insert_mix; MON=$1
while kill -0 $MON 2>/dev/null; do sleep 60; done
L=$X/post.log; RUN=$(ls -d logs/rsl_rl/shelf_retrieval_ur5/*_insert_mix_v2 | tail -1)
echo "[$(date +%H:%M)] POST start, run $RUN" >> $L
ev() { k=$1; s=$2; tg=$3; st=$4; o=$X/evals/ev_${tg}_${k}_s$s; [ -f $o.json ] && return
  SHELF_BRIDGE_STATES=$st timeout 2400 python -u experiments/insert_bridge/eval_release.py --task Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V2 --ckpt $RUN/model_$k.pt --seed $s --num_envs 256 --out $o.json > $o.out 2>&1; }
export -f ev; export X RUN
BR=experiments/insert_bridge/record/test.pt; RO=$X/record/ro_test.pt; export BR RO
TOP=$(python $X/select_mix.py top); echo "candidates (seed 42): $TOP" >> $L
for k in $TOP; do for s in 7 123; do for tg in ro br; do echo "$k $s $tg"; done; done; done | xargs -P 2 -L 1 bash -c 'ev $0 $1 $2 $([ $2 = ro ] && echo $RO || echo $BR)'
BEST=$(python $X/select_mix.py best $TOP 2>>$L); echo "best (3-seed ro mean, br >= 48): $BEST" >> $L
[ -z "$BEST" ] && { echo "[$(date +%H:%M)] SELECTION FAILED (missing evals?)" >> $L; exit 1; }
for s in 1001 2002; do for tg in ro br; do echo "$BEST $s $tg"; done; done | xargs -P 2 -L 1 bash -c 'ev $0 $1 $2 $([ $2 = ro ] && echo $RO || echo $BR)'
python - >> $L <<PY
import json
for tg in ("ro", "br"):
    print(tg, "model_$BEST", {s: round(json.load(open(f"$X/evals/ev_{tg}_${BEST}_s{s}.json"))["seated"], 1) for s in (42, 7, 123, 1001, 2002)})
PY
OD=$X/e2e; mkdir -p $OD; NEW=$RUN/model_$BEST.pt
export NEW OD V3=logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_04-20-42_reorient_v3/model_10600.pt M8800=logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
one() { m=$1; s=$2; o=$OD/${m}_s$s; [ -f $o.pt ] && return
  case $m in
    mix_v3sw) X2="--after reorient_rl --reorient $V3 --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5";;
    mix_best) X2="--after reorient_rl --reorient $V3 --ro_switch best_restore --ro_free_w3 --score_scales 10 20 4 0.5";;
    mix_bridge) X2="--after bridge_rl";;
  esac
  BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/reorient/pipe_reorient.py --fk_dir scripts/pipeline \
    --seed $s --num_envs 256 --carry $M8800 --insert $NEW $X2 --out $o.pt > $o.out 2>&1; }
export -f one
for m in mix_v3sw mix_best mix_bridge; do for s in 42 7 123 1001 2002; do echo "$m $s"; done; done | xargs -P 3 -L 1 bash -c 'one $0 $1'
for s in 42 7 123 1001 2002; do
  ln -sf $(realpath experiments/reorient/v3/e2e/v3sw_s$s.pt) $OD/v3sw_m5700_s$s.pt; ln -sf $(realpath experiments/reorient/v3/e2e/best_s$s.pt) $OD/best_m5700_s$s.pt
  for t in allrl_v1 allrl_bridge scripted; do ln -sf $(realpath experiments/insert_handoff/pipeline/${t}_s$s.pt) $OD/${t}_s$s.pt; done
done
python - <<PY > $OD/compare.log 2>&1
import sys
sys.argv = ["compare.py", "allrl_v1", "allrl_bridge", "mix_bridge", "v3sw_m5700", "mix_v3sw", "best_m5700", "mix_best", "scripted", "--md", "$OD/compare_e2e.md"]
src = open("experiments/insert_handoff/compare.py").read().replace('D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")', 'D = "$OD"')
exec(compile(src, "compare.py", "exec"))
PY
grep -H "^REORIENT\|^RESULT seated" $OD/*_s*.out >> $OD/compare.log
echo "[$(date +%H:%M)] POST DONE best model_$BEST" >> $L
