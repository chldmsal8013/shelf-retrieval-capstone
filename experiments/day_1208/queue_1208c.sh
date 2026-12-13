#!/bin/bash
# 12-08 (user: "결과 나오면 그 다음꺼 돌려줘"): after R_small (queue_1208b.sh, pid $1), the next stages by its outcome (plan given 12-08):
#   R_small adopted                                   -> FI_rlonly -> FI_hybrid
#   not adopted, Reorient hand-over rate up >= 3 %p   -> FI_rlonly -> FI_hybrid   (the insertion does not take the new states)
#   not adopted, hand-over rate not up               -> FI_hybrid -> R2_small    (Reorient retry with LR 2e-4)
# hand-over rate = share of carry hand-offs that reach the insertion switch (t_ro >= 0), 5 seeds, best R candidate vs the current chain.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1208/lib10.sh; HB=$Q7/heartbeat.log
while kill -0 $1 2>/dev/null; do sleep 60; done
ST=$(cat $Q7/R_small/status.txt 2>/dev/null); B=$(cat $Q7/R_small/best.txt 2>/dev/null)
RATE=$(python3 - <<PY 2>/dev/null
import torch, os
def r(p):
    a = b = 0
    for s in (42, 7, 123, 1001, 2002):
        f = f"{p}_s{s}.pt"
        if not os.path.exists(f): return None
        d = torch.load(f, weights_only=False); H = d["t_hand"] >= 0; a += int((H & (d["t_ro"] >= 0)).sum()); b += int(H.sum())
    return 100 * a / max(b, 1)
x, y = r("$Q7/R_small/e2e/r$B"), r("$(cut -d' ' -f1 experiments/day_1207/adopted_allrl_small.txt)")
print(f"{x:.1f} {y:.1f}" if x is not None and y is not None else "- -")
PY
)
read RN_ RC_ <<< "$RATE"
if [[ "$ST" == adopted* ]]; then PLAN="FI_rlonly FI_hybrid"; WHY="R_small adopted"
elif [ "$RN_" != "-" ] && python3 -c "import sys; sys.exit(0 if $RN_ - $RC_ >= 3 else 1)" 2>/dev/null; then PLAN="FI_rlonly FI_hybrid"; WHY="not adopted, hand-over rate $RC_ -> $RN_ % (up)"
else PLAN="FI_hybrid R2_small"; WHY="not adopted, hand-over rate $RC_ -> $RN_ % (not up)"; fi
log "QUEUE-1208c: R_small: ${ST:0:120} | $WHY -> $PLAN"
for st in $PLAN; do
  ( while true; do sleep 3600; echo "[$(date '+%m-%d %H:%M')] 살아 있음 | $st | $(tail -c 300000 $Q7/$st/train/train_console.log 2>/dev/null | grep -a -o 'Learning iteration [0-9]*' | tail -1) | e2e $(ls $Q7/$st/e2e/*_s*.pt 2>/dev/null | grep -vc hyb) | GPU $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null)" >> $HB; done ) & HBP=$!
  log "== Q8 $st start"
  case $st in FI_rlonly) bash experiments/day_1208/stage_FI.sh rlonly;; FI_hybrid) bash experiments/day_1208/stage_FI.sh hybrid;; R2_small) bash experiments/day_1208/stage_R2.sh;; esac > $Q7/stage_$st.console 2>&1
  rc=$?; log "== Q8 $st end (exit $rc)"; kill $HBP 2>/dev/null
done
log "QUEUE-1208c DONE"
