#!/bin/bash
# G2 (user request 12-04, item 3): the 6 adopted models (all-RL large / medium / small, hybrid large / medium / small, as adopted when
# this runs) at release rule 20 deg / 0.326, seeds 42 / 7 / 123 / 1001 / 2002, 256 envs, evaluation only (relsweep_pipe.py).
# Run by after_queue3.sh once the GPU is free (after K). Per gear the 10 runs start only if they can end before 12-06 20:00
# (left > 50 + 10 x 3 min); otherwise that gear is left as 진행 중. Results go only to the sweep section (final_extra.py), the
# final table body is not changed.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
O=$Q6/G2; mkdir -p $O; : > $O/models.txt; LEFT=()
for g in large medium small; do
  if [ -f $Q6/adopted_allrl_$g.txt ]; then read RP RI _ < $Q6/adopted_allrl_$g.txt; else RP=$(allrl_of $g); RI=$(ins_allrl_of $g); fi
  read HP HPL HI _ < $Q6/adopted_$g.txt; XV=(); [ "$HPL" = v1f ] && XV=(V2_V1FIRST=1)
  echo "$g allrl $RI $RP" >> $O/models.txt; echo "$g hyb $HI $HP $HPL" >> $O/models.txt
done
for g in large medium small; do
  read _ _ RI RP < <(grep "^$g allrl" $O/models.txt); read _ _ HI HP HPL < <(grep "^$g hyb" $O/models.txt)
  XV=(); [ "$HPL" = v1f ] && XV=(V2_V1FIRST=1)
  [ "$(left_min)" -gt 80 ] || { LEFT+=($g); log "G2 DEADLINE: $g not started"; continue; }
  log "G2 $g start (all-RL $(basename $RI), hybrid $(basename $HI) $HPL, rule 20 / 0.326)"
  for s in 42 7 123 1001 2002; do hpgR $g rlonly $s $RI $O/${g}_allrl_t20_s$s.pt REL_TILT=20 REL_ZMIN=0.326; done
  for s in 42 7 123 1001 2002; do hpgR $g hybrid $s $HI $O/${g}_hyb_t20_s$s.pt "${XV[@]}" REL_TILT=20 REL_ZMIN=0.326; done
  log "G2 $g 20 / 0.326: all-RL $(mean5 $O/${g}_allrl_t20 2>/dev/null) % (10 / 0.326: $(mean5 $RP) %), hybrid $(mean5 $O/${g}_hyb_t20 2>/dev/null) % (10 / 0.326: $(mean5 $HP) %)"
  python3 experiments/day_1206/final_extra.py > /dev/null 2>&1
done
if [ ${#LEFT[@]} -eq 0 ]; then echo "완료 ($(date '+%m-%d %H:%M'))" > $O/status.txt
else echo "진행 중: ${LEFT[*]} 시작 못 함 (마감 12-06 20:00 전에 끝낼 수 없음)" > $O/status.txt; fi
python3 experiments/day_1206/final_extra.py >> $NL 2>&1; log "STAGE G2 DONE ($(cat $O/status.txt))"
