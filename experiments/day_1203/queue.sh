#!/bin/bash
# 12-03 GPU queue (user plan change 12-02 22:50: 3-gear sequential task out of scope, large neighbour fine-tune cancelled).
# One sim at a time, each training max 4 h. Order:
#  2 (rest) small chain: Reorient selection -> hand-over records -> insertion 4 h -> e2e (trained: 5 seeds 42/7/123/1001/2002)
#  then the stage scripts experiments/day_1203/stage_<k>.sh, k = 1..9, each read when it starts (written while earlier stages run);
#  a stage script that does not exist yet is waited for until stage_<k>.skip or the file appears.
source ~/shelf_retrieval/experiments/day_1202/lib_serial.sh
cd ~/shelf_retrieval; NL=experiments/day_1203/queue.log; Q=experiments/day_1203
log "QUEUE2 start (waits for the small Reorient monitor 737999)"
while kill -0 737999 2>/dev/null; do sleep 30; done
log "train reorient_small done: $(tail -1 experiments/gear_small/reorient/progress.log | cut -c1-160)"

g=small; G=Small; D=experiments/gear_small
TR=Isaac-ShelfRetrieval-Reorient-FromHandoff-$G-V3; TI=Isaac-ShelfRetrieval-Place-InsertFromBridge-$G-V0
RB=$(select_reorient $TR reorient_$g $D/reorient $(pwd)/$D/record/handoff_test.pt); RRUN=$(ls -d $LOGS/*_reorient_$g | tail -1)
if [ -n "$RB" ] && [ -f $RRUN/model_$RB.pt ]; then
  log "2 small Reorient best model_$RB"; echo "$RRUN/model_$RB.pt" > $D/reorient_best.txt
  record_switch $g $RRUN/model_$RB.pt
  log "2 small hand-over states: $(python3 -c "import torch;print(len(torch.load('$D/record/switch_train.pt',weights_only=False)['q']), 'train /', len(torch.load('$D/record/switch_test.pt',weights_only=False)['q']), 'test')")"
  train_insert $TI insert_$g 4 $D/insert $(pwd)/$D/record/switch_train.pt $(pwd)/$D/record/switch_test.pt
  IB=$(select_insert $TI insert_$g $D/insert $(pwd)/$D/record/switch_test.pt); IRUN=$(ls -d $LOGS/*_insert_$g | tail -1)
  INS=$M5700; [ -n "$IB" ] && INS=$IRUN/model_$IB.pt; echo "$INS" > $D/insert_best.txt
  log "2 small insertion best ${IB:-none (model_5700 kept)}"
  e2e $g $RRUN/model_$RB.pt $INS $D/e2e trained "42 7 123 1001 2002"
  e2e $g $RRUN/model_$RB.pt $M5700 $D/e2e reorient_only "42 7 123"
  log "2 small end to end: $(python3 -c "
import torch
for t, S in (('trained', (42, 7, 123, 1001, 2002)), ('reorient_only', (42, 7, 123))):
    v = [float(torch.load(f'$D/e2e/{t}_s{s}.pt', weights_only=False)['seated'].float().mean()) * 100 for s in S]
    print(t, [round(x, 1) for x in v], 'mean', round(sum(v) / len(v), 1), end=' | ')
")"
else
  log "2 small: no Reorient checkpoint, chain stopped"
fi
log "STAGE 2 DONE"

for k in 1 2 3 4 5 6 7 8 9; do
  while [ ! -f $Q/stage_$k.sh ] && [ ! -f $Q/stage_$k.skip ] && [ ! -f $Q/STOP ]; do sleep 60; done
  [ -f $Q/STOP ] && { log "STOP file, queue ends before stage $k"; break; }
  [ -f $Q/stage_$k.skip ] && continue
  log "== stage_$k.sh start"; bash $Q/stage_$k.sh >> $Q/stage_$k.console 2>&1; log "== stage_$k.sh exit $?"
  [ -f $Q/LAST ] && [ "$(cat $Q/LAST)" = "$k" ] && break
done
log "QUEUE2 DONE"
