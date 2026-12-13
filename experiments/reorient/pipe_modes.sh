#!/bin/bash
# 12-01 end to end (model_8800 -> reorient policy -> InsertFromBridge model_5700, auto release), 5 seeds, 256 envs, BASE3AX, with the
# hand-over modes of pipe_reorient.py:
#   best  = --ro_switch best_restore: hand over the best state of the 200-step reorient budget (oracle; the user's "best moment" number)
#   v3sw  = causal switch at the V3 range (xy 20 mm, z 0.40-0.50, tilt 12, joint box +-0.3 without wrist 3, rest on pan/lift/elbow) or budget
#   plat  = --ro_switch plateau (causal: score not improved for 20 steps)
# best-state score scales from the tolerance study: tilt 10 deg, xy 20 mm, height 4 cm, joint box 0.5 rad (wrist 3 free).
# usage: pipe_modes.sh <reorient ckpt> <out dir> "<modes>"   e.g. pipe_modes.sh logs/.../model_7350.pt experiments/reorient/e2e_v2 "best v3sw plat"
cd ~/shelf_retrieval
CK=$1; OD=$2; MODES=${3:-"best v3sw plat"}; mkdir -p $OD
export CK OD M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt M8800=logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
one() {
  m=$1; s=$2; o=$OD/${m}_s$s; [ -f $o.pt ] && return
  case $m in
    best) X="--ro_switch best_restore --ro_free_w3 --score_scales 10 20 4 0.5";;
    v3sw) X="--ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5";;
    plat) X="--ro_switch plateau --ro_free_w3 --score_scales 10 20 4 0.5";;
  esac
  BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/reorient/pipe_reorient.py --fk_dir scripts/pipeline \
    --seed $s --num_envs 256 --carry $M8800 --after reorient_rl --reorient $CK --insert $M5700 $X --out $o.pt > $o.out 2>&1
}
export -f one
for m in $MODES; do for s in 42 7 123 1001 2002; do echo "$m $s"; done; done | xargs -P 2 -L 1 bash -c 'one $0 $1'
for t in allrl_v1 allrl_bridge scripted; do for s in 42 7 123 1001 2002; do ln -sf $(realpath experiments/insert_handoff/pipeline/${t}_s$s.pt) $OD/${t}_s$s.pt; done; done
python - <<PY > $OD/compare.log 2>&1
import sys
sys.argv = ["compare.py", "allrl_v1", "allrl_bridge", *"$MODES".split(), "scripted", "--md", "$OD/compare_e2e.md"]
src = open("experiments/insert_handoff/compare.py").read().replace('D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")', 'D = "$OD"')
exec(compile(src, "compare.py", "exec"))
PY
grep -H "^REORIENT\|^RESULT seated" $OD/*_s*.out >> $OD/compare.log
echo "MODES DONE $(date +%H:%M) $CK" >> $OD/compare.log
