#!/bin/bash
# 11-27: large carry model_5700 -> bridge -> RL insertion (Large-3Axle model_3200), 3 seeds; compare with scripted insertion 47.7/50.8/41.4 %
cd ~/shelf_retrieval
for s in 42 7 123; do
  TASK=Isaac-ShelfRetrieval-Place-CarryFix-Large-V0 GEAR=keep INS=large3ax timeout 3000 python -u /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipeline_gear.py --fk_dir /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipe_fk --seed $s --after policy \
    --carry $(pwd)/logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_21-31-57_carryfix_large/model_5700.pt \
    --insert $(pwd)/logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_00-50-51_place_large3ax_scratch/model_3200.pt > experiments/large_rl_insert/eval_5700_rl3200_s$s.out 2>&1
done
# per-env output for the diagnosis (seated vs in-hand angle at hand-off)
TASK=Isaac-ShelfRetrieval-Place-CarryFix-Large-V0 GEAR=keep INS=large3ax timeout 3000 python -u /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipeline_gear.py --fk_dir /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipe_fk --seed 42 --after policy --out experiments/large_rl_insert/per_env_s42_rl.pt \
  --carry $(pwd)/logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_21-31-57_carryfix_large/model_5700.pt \
  --insert $(pwd)/logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_00-50-51_place_large3ax_scratch/model_3200.pt > experiments/large_rl_insert/eval_5700_rl3200_s42_out.out 2>&1
TASK=Isaac-ShelfRetrieval-Place-CarryFix-Large-V0 GEAR=keep timeout 3000 python -u /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipeline_gear.py --fk_dir /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipe_fk --seed 42 --out experiments/large_rl_insert/per_env_s42_scripted.pt \
  --carry $(pwd)/logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_21-31-57_carryfix_large/model_5700.pt > experiments/large_rl_insert/eval_5700_scripted_s42_out.out 2>&1
