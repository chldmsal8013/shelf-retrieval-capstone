#!/bin/bash
# K rest (user request 12-05): seeds 7 / 123 / 1001 / 2002 with the order whose seed-42 mean count (new rule) is higher (K or K2;
# K if K2 has no seed 42). Each seed only if it can end before the deadline (> 40 min left, as stage_K.sh). Report: both orders.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh; source experiments/three_gears/seq3_lib.sh
M1=$(seq3_counts $Q6/K/runs 42 large,medium,small 2>/dev/null); M2=$(seq3_counts $Q6/K2/runs 42 medium,large,small 2>/dev/null)
if [ -n "$M2" ] && python3 -c "import sys; sys.exit(0 if float('$M2') > float('$M1') else 1)"; then export ORDER="medium large small"; D=$Q6/K2/runs; W=K2
else export ORDER="large medium small"; D=$Q6/K/runs; W=K; fi
log "K rest: order $ORDER (seed 42 mean count: K $M1, K2 ${M2:-n/a})"
DONE=(42); ST="완료"
for s in 7 123 1001 2002; do
  [ "$(left_min)" -gt 40 ] || { ST="진행 중: 마감 전에 끝낼 수 없어 이후 시드 시작 안 함"; break; }
  seq3o $s 256 $D "" && DONE+=($s) || { ST="진행 중: seed $s 미완료"; break; }
done
SD=$(IFS=,; echo "${DONE[*]}")
if [ $W = K2 ]; then bash experiments/three_gears/report_all.sh "seed 42 (순서 비교용)" 42 "나머지 시드 $ST (seeds $SD)" $SD > /dev/null
else bash experiments/three_gears/report_all.sh "나머지 시드 $ST (seeds $SD)" $SD "seed 42 (순서 비교용)" 42 > /dev/null; fi
log "STAGE K_rest DONE (order $ORDER, seeds $SD, $ST)"
