#!/bin/bash
# 12-02 evening: cuRobo hybrid (large) execution evaluation. Order (user): night queue -> 3-layout check (experiments/seq_prep) -> this.
# 1 record the lift hand-off states (seeds 42 / 7 / 123) -> 2 offline cuRobo table on them -> 3 speed pilot (64 envs, x1.0 vs x0.5)
# -> 4 hybrid 256 envs x 3 seeds -> 5 all-RL rerun with the same metrics -> 6 analysis -> 7 video (final_videos/hybrid_large/).
cd ~/shelf_retrieval
D=experiments/curobo_hybrid; mkdir -p $D/record $D/eval $D/pilot; L=$D/run.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $L; }
LOGS=logs/rsl_rl/shelf_retrieval_ur5; M8800=$LOGS/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
M5700=$LOGS/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt; V3=$LOGS/2026-12-01_04-20-42_reorient_v3/model_10600.pt
log "waiting for the 3-layout check (experiments/seq_prep/run.log: SEQ PREP DONE)"
while ! grep -q "SEQ PREP DONE" experiments/seq_prep/run.log 2>/dev/null; do
  pgrep -f run_seq_prep.sh > /dev/null || { grep -q "NIGHT DONE" experiments/night_1201/night.log && ! pgrep -f night.sh > /dev/null && break; }
  sleep 300; done
sleep 30; log "start (GPU used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader))"
hp() {  # hp <mode> <seed> <envs> <out> [extra]
  local M=$1 S=$2 NE=$3 O=$4; shift 4
  [ -f $O ] && return
  env HYB_MODE=$M BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 5400 python -u scripts/curobo/hybrid_pipe.py --fk_dir scripts/pipeline \
    --seed $S --num_envs $NE --carry $M8800 --insert $M5700 "$@" --out $O > ${O%.pt}.out 2>&1; }
export -f hp; export M8800 M5700 V3 D
HYB="--after bridge_rl --joint_steps 0"
# 1. lift states
for s in 42 7 123; do echo $s; done | xargs -P 3 -I{} bash -c "RECORD_HANDOFF=$D/record/prebrake_s{}.pt HYB_REC=$D/record/lift_s{}.pt hp record {} 256 $D/record/lift_s{}.pipe.pt $HYB"
python experiments/insert_handoff/merge.py $D/record/lift_all.pt $D/record/lift_s42.pt $D/record/lift_s7.pt $D/record/lift_s123.pt >> $L 2>&1
log "1 lift states: $(grep -h '^RESULT handed off' $D/record/lift_s*.pipe.out | cut -c1-60 | tr '\n' ' ')"
# 2. offline cuRobo planning on the recorded states (step 3 table)
PYTHONPATH=~/curobo_pydeps timeout 3600 python -u scripts/curobo/hybrid_plan.py --states $D/record/lift_all.pt --out $D/plan_recorded > $D/plan_recorded.log 2>&1
log "2 offline planning: $(grep '\*\*all\*\*' $D/plan_recorded.md | cut -c1-80)"
# 3. speed pilot (64 envs, seed 42): path at plan speed vs half speed; keep the faster unless half speed seats >= 3 points more
for sp in 1.0 0.5; do echo $sp; done | xargs -P 2 -I{} bash -c "HYB_NO_DIAG=1 HYB_SPEED={} hp hybrid 42 64 $D/pilot/speed{}_s42.pt $HYB"
SP=$(python3 - <<PY
import torch
v = {sp: float(torch.load(f"$D/pilot/speed{sp}_s42.pt", weights_only=False)["seated"].float().mean()) * 100 for sp in ("1.0", "0.5")}
print("0.5" if v["0.5"] >= v["1.0"] + 3 else "1.0")
PY
)
log "3 speed pilot: $(for sp in 1.0 0.5; do grep -h '^RESULT seated' $D/pilot/speed${sp}_s42.out | cut -c1-70; done | tr '\n' ' ') -> speed $SP"
# 4. hybrid, 256 envs x 3 seeds (online failure reasons: diagnostic IK planners on)
for s in 42 7 123; do echo $s; done | xargs -P 3 -I{} bash -c "HYB_NO_DIAG=0 HYB_SPEED=$SP hp hybrid {} 256 $D/eval/hybrid_s{}.pt $HYB"
log "4 hybrid: $(grep -h '^RESULT seated' $D/eval/hybrid_s*.out | cut -c1-70 | tr '\n' ' ')"
# 5. all-RL with the same metrics (args as the night queue / 12-01 e2e)
for s in 42 7 123; do echo $s; done | xargs -P 3 -I{} bash -c "hp rlonly {} 256 $D/eval/rlonly_s{}.pt --after reorient_rl --reorient $V3 --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5"
log "5 all-RL: $(grep -h '^RESULT seated' $D/eval/rlonly_s*.out | cut -c1-70 | tr '\n' ' ')"
# 6. analysis
python3 scripts/curobo/analyze_hybrid.py $D > $D/compare.md 2> $D/compare.err; log "6 analysis -> $D/compare.md"
# 7. video: seed 42, 8 candidates from the seed-42 eval (4 seated, then failures after the hand-off), 4 tiles picked from the video run
V=final_videos/hybrid_large; mkdir -p $V
read CAND LAB <<< "$(python3 - <<PY
import torch
d = torch.load("$D/eval/hybrid_s42.pt", weights_only=False); se = d["seated"].bool(); H = d["t_hand"] >= 0
S = torch.nonzero(se).flatten().tolist()[:4]; F = torch.nonzero(H & ~se).flatten().tolist()[:8 - len(S[:4])]
v = [float(torch.load(f"$D/eval/hybrid_s{s}.pt", weights_only=False)["seated"].float().mean()) * 100 for s in (42, 7, 123)]
print(",".join(map(str, S + F)), f"{sum(v) / 3:.1f}%_({v[0]:.1f}/{v[1]:.1f}/{v[2]:.1f})")
PY
)"
LABEL="large 하이브리드: 집기 RL(model_8800) → cuRobo → 삽입 RL(model_5700)  |  3시드 성공률 ${LAB//_/ }  |  seed 42"
HYB_NO_DIAG=0 HYB_SPEED=$SP hp hybrid 42 256 $V/hybrid_large_seed42.pt $HYB --video $V/hybrid_large_seed42.mp4 --video_allrl --video_every 2 --show ${CAND//,/ } \
  --eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40 --label "$LABEL"
grep "^VIDEO\|^RESULT seated" $V/hybrid_large_seed42.out > $V/video.log
log "7 video: $(tail -1 $V/video.log | cut -c1-120)"
log "HYBRID EVENING DONE"
