#!/bin/bash
# 11-29 user rule: at ~17:35 (2 h after V1 start), held-out seated < 5 % -> stop V1 training; else continue.
# Held-out seated = mean of the last two monitor evals of run b (test.pt states, seed 42) done by then.
cd ~/shelf_retrieval/experiments/insert_handoff_v1
TP=$1
while [ $(date +%s) -lt $(date -d "17:35" +%s) ]; do sleep 30; done
V=$(sed -n '/run b/,$p' progress.log | grep "| SEATED" | tail -2 | sed -E 's/.*SEATED +([0-9.]+)%.*/\1/' | tr '\n' ' ')
M=$(echo $V | awk '{s=0;for(i=1;i<=NF;i++)s+=$i; if(NF==0)print -1; else printf "%.2f", s/NF}')
if awk "BEGIN{exit !($M < 5.0)}"; then
  echo "$(date '+%m-%d %H:%M:%S') GATE 17:35: held-out seated last two evals [$V] mean $M % < 5 % -> STOP V1 training pid $TP" | tee -a progress.log
  kill $TP
else
  echo "$(date '+%m-%d %H:%M:%S') GATE 17:35: held-out seated last two evals [$V] mean $M % >= 5 % -> continue" | tee -a progress.log
fi
