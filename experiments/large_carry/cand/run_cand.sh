#!/bin/bash
# extra-seed full-pipeline evals of large carry candidates, one at a time (args: iterations)
cd ~/shelf_retrieval
R=$(ls -d logs/rsl_rl/shelf_retrieval_ur5/*_carryfix_large | sort | tail -1)
for k in "$@"; do for s in 7 123; do
  f=experiments/large_carry/cand/eval_${k}_s${s}.out
  grep -q "^STAGE GEAR" $f 2>/dev/null && continue
  TASK=Isaac-ShelfRetrieval-Place-CarryFix-Large-V0 GEAR=keep timeout 2400 python -u /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipeline_gear.py --fk_dir /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipe_fk --seed $s --carry $R/model_$k.pt > $f 2>&1
done; done
echo CANDDONE
