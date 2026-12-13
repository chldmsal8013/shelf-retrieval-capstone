#!/bin/bash
# 12-01 night queue (user step 4). Decisions from steps 1-2 (night.log):
#  - medium / small: transfer (large Reorient V3 + model_5700) end to end >= 20 % -> short fine-tune (1 h Reorient + 1 h insertion),
#    else the large recipe (4 h each): record carry hand-offs -> Reorient (from V3) -> record its hand-overs -> InsertFromBridge
#    (from model_5700) -> 3-seed end to end. Medium first.
#  - CarryFix4 vs model_8800 all-RL >= +3 points -> large carry swap (+ short Reorient fine-tune); else skipped.
#  - then large Reorient V4 (hard-grasp placement rewards), 4 h, from V3 model_10600; 5-seed end to end (V3-range switch + best moment).
source ~/shelf_retrieval/experiments/night_1201/lib.sh
log "NIGHT start"
TRANS=$(python3 - <<'PY'
import torch
for g in ("medium", "small"):
    v = [float(torch.load(f"experiments/transfer_gears/runs/{g}_s{s}.pt", weights_only=False)["seated"].float().mean()) * 100 for s in (42, 7, 123)]
    print(g, round(sum(v) / 3, 1))
PY
)
log "transfer (3-seed mean seated %): $(echo $TRANS)"
CF4D=$(python3 - <<'PY'
import torch
m = lambda t: sum(float(torch.load(f"experiments/allrl_cf4/e2e/{t}_s{s}.pt", weights_only=False)["seated"].float().mean()) for s in (42, 7, 123, 1001, 2002)) * 20
print(round(m("cf4_v3sw") - m("m8800_v3sw"), 1))
PY
)
log "CarryFix4 - model_8800 all-RL (V3-range switch, 5 seeds): $CF4D points -> $(python3 -c "print('carry swap' if $CF4D >= 3 else 'no carry swap (< 3 points)')")"

gear_chain() { local g=$1 G=$2 H=$3 D=experiments/gear_$1
  log "== $g: $([ $H = 1 ] && echo 'short fine-tune (transfer >= 20 %)' || echo 'full recipe (transfer < 20 %)'), $H h + $H h"
  [ -f $D/record/handoff_train.pt ] || { record_handoff $g 4; log "$g hand-offs recorded: $(python3 -c "import torch;print(len(torch.load('$D/record/handoff_train.pt',weights_only=False)['q']), 'train /', len(torch.load('$D/record/handoff_test.pt',weights_only=False)['q']), 'test')")"; }
  local TR=Isaac-ShelfRetrieval-Reorient-FromHandoff-$G-V3 TI=Isaac-ShelfRetrieval-Place-InsertFromBridge-$G-V0
  train_reorient $TR reorient_$g $H $D/reorient $(pwd)/$D/record/handoff_train.pt $(pwd)/$D/record/handoff_test.pt
  local RB=$(select_reorient $TR reorient_$g $D/reorient $(pwd)/$D/record/handoff_test.pt); local RRUN=$(ls -d $LOGS/*_reorient_$g | tail -1)
  [ -z "$RB" ] && { log "$g: no Reorient checkpoint, chain stopped"; return; }
  log "$g Reorient best model_$RB"
  record_switch $g $RRUN/model_$RB.pt
  train_insert $TI insert_$g $H $D/insert $(pwd)/$D/record/switch_train.pt $(pwd)/$D/record/switch_test.pt
  local IB=$(select_insert $TI insert_$g $D/insert $(pwd)/$D/record/switch_test.pt); local IRUN=$(ls -d $LOGS/*_insert_$g | tail -1)
  local INS=$M5700; [ -n "$IB" ] && INS=$IRUN/model_$IB.pt
  log "$g insertion best ${IB:-none (model_5700 kept)}"
  e2e $g $RRUN/model_$RB.pt $INS $D/e2e trained "42 7 123"
  e2e $g $RRUN/model_$RB.pt $M5700 $D/e2e reorient_only "42 7 123"
  log "$g end to end: $(python3 -c "
import torch
for t in ('trained', 'reorient_only'):
    v = [float(torch.load(f'$D/e2e/{t}_s{s}.pt', weights_only=False)['seated'].float().mean()) * 100 for s in (42, 7, 123)]
    print(t, [round(x, 1) for x in v], 'mean', round(sum(v) / 3, 1), end=' | ')
") (transfer $(echo $TRANS | tr ' ' '\n' | grep -A1 "^$g$" | tail -1) %)"
}

for g in medium small; do
  G=$(echo ${g:0:1} | tr a-z A-Z)${g:1}
  T=$(echo $TRANS | tr ' ' '\n' | grep -A1 "^$g$" | tail -1)
  H=$(python3 -c "print(1 if $T >= 20 else 4)")
  gear_chain $g $G $H
done

if python3 -c "import sys; sys.exit(0 if $CF4D >= 3 else 1)"; then
  log "== carry swap branch: not automated (would need CarryFix4 hand-off recording + Reorient fine-tune); see doc"
fi

log "== large Reorient V4 (4 h)"
D=experiments/reorient/v4; TV4=Isaac-ShelfRetrieval-Reorient-FromHandoff-Large-V4
train_reorient $TV4 reorient_v4 4.0 $D $(pwd)/experiments/insert_handoff/record/train.pt $(pwd)/experiments/insert_handoff/record/test.pt
B4=$(select_reorient $TV4 reorient_v4 $D $(pwd)/experiments/insert_handoff/record/test.pt); R4=$(ls -d $LOGS/*_reorient_v4 | tail -1)
log "V4 best model_$B4"
e2e large $R4/model_$B4.pt $M5700 $D/e2e v4_v3sw "42 7 123 1001 2002"
e2e large $R4/model_$B4.pt $M5700 $D/e2e v4_best "42 7 123 1001 2002" --ro_switch best_restore
for s in 42 7 123 1001 2002; do ln -sf $(realpath experiments/reorient/v3/e2e/v3sw_s$s.pt) $D/e2e/v3_v3sw_s$s.pt; ln -sf $(realpath experiments/reorient/v3/e2e/best_s$s.pt) $D/e2e/v3_best_s$s.pt
  for t in allrl_bridge scripted; do ln -sf $(realpath experiments/insert_handoff/pipeline/${t}_s$s.pt) $D/e2e/${t}_s$s.pt; done; done
python - <<PY > $D/e2e/compare.log 2>&1
import sys
sys.argv = ["compare.py", "v3_v3sw", "v4_v3sw", "v3_best", "v4_best", "allrl_bridge", "scripted", "--md", "$D/e2e/compare_e2e.md"]
src = open("experiments/insert_handoff/compare.py").read().replace('D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")', 'D = "$D/e2e"')
exec(compile(src, "compare.py", "exec"))
PY
log "V4 end to end: $(grep '| all |' $D/e2e/compare_e2e.md | cut -d'|' -f2,5 | tr '\n' ' ')"
log "NIGHT DONE"
