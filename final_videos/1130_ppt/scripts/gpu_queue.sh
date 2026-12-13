#!/bin/bash
# 11-30 PPT render queue, 2 lanes (A: grasp / insertion clips, B: cuRobo), priority A -> B -> cuRobo -> C. Each job waits for
# its lane's previous job. Logs in raw/. Lane A waits for pid $1 (s15 vertical-grasp render), lane B for pid $2 (s01 re-render).
cd ~/shelf_retrieval; R=final_videos/1130_ppt/raw; S=final_videos/1130_ppt/scripts
CF3=logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
laneA() {
  while kill -0 $1 2>/dev/null; do sleep 5; done
  echo "A s15b rerender side camera $(date +%T)"
  HIDE=ShelfRightWall MAXT=210 BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 900 python -u $S/pipe_vid.py --fk_dir scripts/pipeline --seed 42 --num_envs 256 --carry $CF3 --after scripted --video $R/s15b_rl --show 0 2 --eye 0.76 -0.95 0.42 --lookat 0.76 0.0 0.21 > $R/s15b_rl.out 2>&1
  HIDE=ShelfRightWall VG_TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 timeout 900 python -u $S/vg_vid.py --gear large --seed 42 --num_envs 256 --out $R/s15b_vg.json --video $R/s15b_vg --show 0 2 --maxt 210 --eye 0.76 -0.95 0.42 --lookat 0.76 0.0 0.21 > $R/s15b_vg.out 2>&1
  echo "A s17 scripted $(date +%T)"; timeout 1500 python -u $S/robust_vid.py --gear large --seed 42 --num_envs 64 --tilts 30 --noises --ctrls scripted --out $R/s17_scr.json --video $R/s17 --show 0 1 2 3 > $R/s17_scr.out 2>&1
  echo "A s17 rl $(date +%T)"; timeout 1500 python -u $S/robust_vid.py --gear large --seed 42 --num_envs 64 --tilts 30 --noises --ctrls rl --out $R/s17_rl.json --video $R/s17 --show 0 1 2 3 > $R/s17_rl.out 2>&1
  echo "A s17 reset bug $(date +%T)"; timeout 1500 python -u $S/robust_vid.py --gear medium --seed 42 --num_envs 64 --tilts 60 0 --noises --ctrls scripted --out $R/s17_reset.json --video $R/s17reset --show 0 1 2 3 --eye 0.22 0.52 0.40 --lookat 0.0 0.62 0.365 > $R/s17_reset.out 2>&1
  echo "A s16 pregrasp $(date +%T)"; HIDE=ShelfRightWall TRAJ=1 MAXT=260 PREGRASP_H=0.10 BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 1500 python -u $S/pipe_vid.py --fk_dir scripts/pipeline --seed 42 --num_envs 256 --carry $CF3 --after scripted --video $R/s16 --show 0 1 2 3 --eye 0.76 -0.95 0.42 --lookat 0.76 0.0 0.21 > $R/s16.out 2>&1
  echo "A s20 medium $(date +%T)"; TASK=Isaac-ShelfRetrieval-Place-CarryFix-V0 GEAR=keep timeout 1500 python -u $S/pipe_vid.py --fk_dir scripts/pipeline --seed 42 --num_envs 256 --carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_01-35-39_carryfix_medium/model_4600.pt --after scripted --video $R/s20m --show 0 1 2 3 4 5 --eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 > $R/s20m.out 2>&1
  echo "A done $(date +%T)"
}
laneB() {
  while kill -0 $1 2>/dev/null; do sleep 5; done
  echo "B c4 three paths $(date +%T)"; timeout 1500 python -u $S/curobo_vid.py --mode paths --paths 3 8 1 > $R/c4_a.out 2>&1
  echo "B c1-c3 stills $(date +%T)"; timeout 1200 python -u $S/curobo_vid.py --mode stills > $R/c_stills.out 2>&1
  echo "B c4 other paths $(date +%T)"; timeout 1500 python -u $S/curobo_vid.py --mode paths --paths 0 2 4 5 6 7 > $R/c4_b.out 2>&1
  echo "B done $(date +%T)"
}
laneA $1 > $R/queueA.log 2>&1 &
laneB $2 > $R/queueB.log 2>&1 &
wait
