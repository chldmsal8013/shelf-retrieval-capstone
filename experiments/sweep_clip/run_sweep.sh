#!/bin/bash
# Eval every checkpoint with the same settings (600 episodes, 256 envs, seed 42). Usage: run_sweep.sh <ckpt>...
cd ~/shelf_retrieval
one() {
  c=$1; name=$(basename $(dirname $c))__$(basename $c .pt); out=${OUTDIR:-experiments/sweep_ft}/$name.txt
  [ -s $out ] && exit 0
  EVAL_EPISODES=${EPS:-600} EVAL_OUT=$out python scripts/rsl_rl/eval_grasp.py --task Isaac-ShelfRetrieval-Pregrasp-V2-UR5-v0 \
    --headless --num_envs 256 --seed ${SEED:-42} --checkpoint $c env.commands.object_pose.debug_vis=False ${EXTRA:+"$EXTRA"} > /dev/null 2>&1
}
export -f one
printf "%s\n" "$@" | xargs -P ${PAR:-3} -I{} bash -c 'one {}'
