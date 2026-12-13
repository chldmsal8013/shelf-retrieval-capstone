#!/bin/bash
# 12-01 step 1: CarryFix4 model_9000 -> Reorient V3 model_10600 -> InsertFromBridge model_5700 (auto release), BASE3AX, 5 seeds x 256 envs,
# hand-over modes v3sw (V3 range or budget) and best (best moment); same settings as reorient/pipe_modes.sh for model_8800.
cd ~/shelf_retrieval
OD=experiments/allrl_cf4/e2e; mkdir -p $OD
export OD V3=logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_04-20-42_reorient_v3/model_10600.pt M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt CF4=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_18-19-36_carryfix4_large/model_9000.pt
one() { m=$1; s=$2; o=$OD/cf4_${m}_s$s; [ -f $o.pt ] && return
  case $m in
    best) X="--ro_switch best_restore --ro_free_w3 --score_scales 10 20 4 0.5";;
    v3sw) X="--ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5";;
  esac
  BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/reorient/pipe_reorient.py --fk_dir scripts/pipeline \
    --seed $s --num_envs 256 --carry $CF4 --after reorient_rl --reorient $V3 --insert $M5700 $X --out $o.pt > $o.out 2>&1; }
export -f one
for m in v3sw best; do for s in 42 7 123 1001 2002; do echo "$m $s"; done; done | xargs -P 3 -L 1 bash -c 'one $0 $1'
for s in 42 7 123 1001 2002; do
  ln -sf $(realpath experiments/reorient/v3/e2e/v3sw_s$s.pt) $OD/m8800_v3sw_s$s.pt; ln -sf $(realpath experiments/reorient/v3/e2e/best_s$s.pt) $OD/m8800_best_s$s.pt
  for t in allrl_bridge scripted; do ln -sf $(realpath experiments/insert_handoff/pipeline/${t}_s$s.pt) $OD/${t}_s$s.pt; done
done
python - <<PY > $OD/compare.log 2>&1
import sys
sys.argv = ["compare.py", "m8800_v3sw", "cf4_v3sw", "m8800_best", "cf4_best", "allrl_bridge", "scripted", "--md", "$OD/compare_e2e.md"]
src = open("experiments/insert_handoff/compare.py").read().replace('D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")', 'D = "$OD"')
exec(compile(src, "compare.py", "exec"))
PY
grep -H "^REORIENT\|^RESULT\|^STAGE" $OD/*_s*.out >> $OD/compare.log
echo "E2E DONE $(date +%H:%M)" >> $OD/compare.log
