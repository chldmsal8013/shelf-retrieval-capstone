#!/bin/bash
# CarryFix4 post-run (11-30): after the monitor exits. Candidates = top 4 on seed 42 by 'good hand-offs' (select_cf4.py), + seeds 7 / 123,
# best 3-seed mean -> seeds 1001 / 2002; model_8800 on the same 5 seeds (same eval); end to end on seeds 42 7 123 1001 2002 (BASE3AX,
# 256 envs, 12 s) with (a) bridge + scripted insertion, (b) V1 RL insertion (model_5900); compare with the model_8800 runs
# (insert_handoff/pipeline scripted_*, allrl_v1_*).
cd ~/shelf_retrieval
C=experiments/carryfix4_large; RUN=$(ls -d logs/rsl_rl/shelf_retrieval_ur5/*_carryfix4_large | tail -1)
M8800=logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
V1=logs/rsl_rl/shelf_retrieval_ur5/2026-11-29_16-47-14_insert_handoff_v1b/model_5900.pt
ev() { [ -f $C/evals/ev_$1_s$2.json ] || timeout 2400 python -u $C/eval_cf4.py --ckpt $3 --seed $2 --num_envs 256 --out $C/evals/ev_$1_s$2.json > $C/evals/ev_$1_s$2.out 2>&1; }
echo "[$(date '+%H:%M')] POST start, run $RUN" >> $C/post.log
CANDS=$(python3 $C/select_cf4.py top 4); echo "candidates (seed 42): $CANDS" >> $C/post.log
for k in $CANDS; do for s in 7 123; do ev $k $s $RUN/model_$k.pt; done; done
BEST=$(python3 $C/select_cf4.py best $CANDS); echo "best (3-seed mean): $BEST" >> $C/post.log
for s in 1001 2002; do ev $BEST $s $RUN/model_$BEST.pt; done
for s in 42 7 123 1001 2002; do ev m8800 $s $M8800; done
python3 $C/select_cf4.py show $CANDS m8800 >> $C/post.log
echo "[$(date '+%H:%M')] evals done" >> $C/post.log
mkdir -p $C/pipeline
pipe() {  # <mode> <tag> <seed> <carry> [insert]
  o=$C/pipeline/$2_s$3; [ -f $o.pt ] && return
  BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/shelf_diag/pipeline_shelf.py --fk_dir scripts/pipeline \
    --seed $3 --num_envs 256 --carry $4 --after $1 $( [ -n "$5" ] && echo --insert $5 ) --out $o.pt > $o.out 2>&1
}
export -f pipe; export C
for s in 42 7 123 1001 2002; do echo "scripted cf4_scripted $s $RUN/model_$BEST.pt"; echo "handoff cf4_v1 $s $RUN/model_$BEST.pt $V1"; done | xargs -P 2 -L 1 bash -c 'pipe "$@"' _
# compare (the model_8800 runs live in insert_handoff/pipeline: link them next to the new ones)
for t in scripted allrl_v1; do for s in 42 7 123 1001 2002; do ln -sf ../../insert_handoff/pipeline/${t}_s$s.pt $C/pipeline/m8800_${t}_s$s.pt; done; done
python - <<PY >> $C/post.log 2>&1
import subprocess, sys
sys.argv = ["compare.py", "m8800_scripted", "cf4_scripted", "m8800_allrl_v1", "cf4_v1", "--md", "$C/compare_e2e.md"]
src = open("experiments/insert_handoff/compare.py").read().replace('D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")', 'D = "$C/pipeline"')
exec(compile(src, "compare.py", "exec"))
PY
echo "[$(date '+%H:%M')] POST DONE best model_$BEST" >> $C/post.log
