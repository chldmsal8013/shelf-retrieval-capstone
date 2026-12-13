#!/bin/bash
# 11-27: one process per (gear, seed, controller, condition). Running conditions back to back in one process carries
# state over (after the 60 deg tilt episode the next tilt-0 episode starts with the gear ~50 deg in the hand, scripted
# 99.6 -> 75.4 %; check_obs.out), so every condition starts from a freshly created env. 4 lanes (~2.8 GB GPU each).
cd ~/shelf_retrieval; D=experiments/insert_robustness
jobs() { for g in medium large small; do for s in 42 7; do for c in scripted rl; do
  for t in 0 10 20 30 45 60; do echo "$g $s $c t $t"; done; for n in 1 2 3 5; do echo "$g $s $c n $n"; done
done; done; done; }
one() { g=$1; s=$2; c=$3; k=$4; v=$5; tag=${g}_s${s}_${c}_${k}${v}
  [ -f $D/fresh/res1_$tag.json ] && return
  if [ $k = t ]; then A="--tilts $v --noises"; else A="--tilts --noises $v"; fi
  timeout 1200 python -u $D/robust_eval.py --gear $g --seed $s --ctrls $c $A --out $D/fresh/res1_$tag.json > $D/fresh/res1_$tag.out 2>&1
  echo "$(date +%T) $tag $(grep -c '^RESULT' $D/fresh/res1_$tag.out)"; }
export -f one; export D
mkdir -p $D/fresh
jobs | xargs -P ${LANES:-4} -L 1 bash -c 'one "$@"' _
echo ALL_DONE
