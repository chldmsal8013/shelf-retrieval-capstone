#!/bin/bash
# 12-06 user decision: if a stage of the 12-07 queue picked its run's first checkpoint (= the start model after one update), it is recorded as
# "채택 안 함" (the state file is restored from experiments/day_1206), and the second best real training checkpoint (by the e2e 42 / 7 / 123
# mean already run) is checked on 1001 / 2002; adopted only if its 5-seed mean beats the current one. usage: fix_start.sh <tag> <gear> <hybrid|rlonly>
source ~/shelf_retrieval/experiments/day_1207/lib8.sh
tag=$1; g=$2; M=$3; O=$Q7/$tag; [ -f $O/fix_done ] && exit 0
[ -f $O/best.txt ] || { log "$tag fix-up: no best.txt (stage not finished), nothing to do"; touch $O/fix_done; exit 0; }
read _ INS0 AP0 A0 APL < $O/start.txt; K0=$(basename $INS0 .pt | sed 's/model_//'); KB=$(basename $(cat $O/best.txt) .pt | sed 's/model_//')
RUN=$(cat $O/run.txt); XV=(); [ "$APL" = v1f ] && XV=(V2_V1FIRST=1)
if [ "$KB" != "$K0" ]; then log "$tag fix-up: best model_$KB is a real training checkpoint, nothing to change"; touch $O/fix_done; exit 0; fi
log "$tag fix-up: best model_$K0 = the run's start checkpoint -> 채택 안 함; checking the second best real checkpoint"
if [ $M = hybrid ]; then cp $Q6/adopted_$g.txt $Q7/adopted_$g.txt; else if [ -f $Q6/adopted_allrl_$g.txt ]; then cp $Q6/adopted_allrl_$g.txt $Q7/adopted_allrl_$g.txt; else rm -f $Q7/adopted_allrl_$g.txt; fi; fi
K2=$(python3 - <<PY
import glob, re, torch
r = {}
for f in glob.glob("$O/e2e/ft*_s123.pt"):
    k = int(re.search(r"ft(\d+)_s123", f).group(1))
    if k == $K0: continue
    v = [100 * float(torch.load(f"$O/e2e/ft{k}_s{s}.pt", weights_only=False)["seated"].float().mean()) for s in (42, 7, 123)]
    r[k] = sum(v) / 3
print(max(r, key=r.get) if r else "")
PY
)
N="**판정 (12-06 사용자 결정):** held-out / e2e 1위 model_$K0 은 이 run의 첫 체크포인트로, 시작 모델에서 업데이트를 한 번만 한 사실상 같은 모델이라 채택하지 않음."
if [ -z "$K2" ]; then echo "not adopted: 1위가 시작 체크포인트, 실제 학습 체크포인트 후보 없음" > $O/status.txt; log "$tag fix-up: no real candidate"
else
  for s in 1001 2002; do hpg6 $g $M $s $RUN/model_$K2.pt $O/e2e/ft${K2}_s$s.pt "${XV[@]}"; done
  if [ ! -f $O/e2e/ft${K2}_s2002.pt ]; then echo "미실행: 2위 model_$K2 의 1001/2002 확인이 마감 전에 끝나지 않음 (1위는 시작 체크포인트라 채택 안 함)" > $O/status.txt; log "$tag fix-up: model_$K2 not confirmed (deadline)"
  else
    M5=$(mean5 $O/e2e/ft$K2); echo "$RUN/model_$K2.pt" > $O/best_real.txt
    python3 experiments/hybrid_gears/compare.py --title "$g $M: TiltComp insertion (model_$K2, best real checkpoint) vs current ($(basename $INS0))" \
      --row "TiltComp model_$K2=$O/e2e/ft$K2" --row "current ($(basename $INS0))=$AP0" --json $O/compare.json > $O/compare.md 2> $O/compare.err
    if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
      if [ $M = hybrid ]; then echo "$O/e2e/ft$K2 $APL $RUN/model_$K2.pt $M5" > $Q7/adopted_$g.txt; else echo "$O/e2e/ft$K2 $RUN/model_$K2.pt $M5" > $Q7/adopted_allrl_$g.txt; fi
      echo "adopted: model_$K2 (2위, 실제 학습 체크포인트) 5 seeds $M5 % > current $A0 % (1위 model_$K0 은 시작 체크포인트라 채택 안 함)" > $O/status.txt
      log "$tag fix-up ADOPTED model_$K2: 5 seeds $M5 % > $A0 %"; N="$N 2위 실제 학습 체크포인트 model_$K2 5시드 $M5 % > 기존 $A0 % 로 채택."
      V=final_videos/final_1207_v3; D=$V/raw_n16; mkdir -p $D; CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
      read HP HPL HI HM < $Q7/adopted_$g.txt; HX=(VIDEO_GRID=4); [ "$HPL" = v1f ] && HX+=(V2_V1FIRST=1); RI=$(cur_allrl_ins $g)
      rm -f $D/${g}_hybrid_s42.pt $D/${g}_hybrid_s42.mp4 $D/${g}_rlonly_s42.pt $D/${g}_rlonly_s42.mp4
      python3 experiments/day_1207/make_final_1207.py experiments/2026-12-07_final_comparison.md > /dev/null 2> $O/final.err
      hpg6 $g rlonly 42 $RI $D/${g}_rlonly_s42.pt VIDEO_GRID=4 -- --video $D/${g}_rlonly_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM --label "$g 전체 RL: 집기 → 세우기 → 삽입 (RL) | seed 42 | env 0-15"
      hpg6 $g hybrid 42 $HI $D/${g}_hybrid_s42.pt "${HX[@]}" -- --video $D/${g}_hybrid_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM --label "$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | seed 42 | env 0-15"
      RA=$(python3 -c "import json; r = json.load(open('$Q7/F/$g.json'))['all-RL']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
      RH=$(python3 -c "import json; r = json.load(open('$Q7/F/$g.json'))['hybrid']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
      [ -f $D/${g}_rlonly_s42.mp4 ] && [ -f $D/${g}_hybrid_s42.mp4 ] && python3 experiments/hybrid_gears/make_sbs_grid.py $D/${g}_rlonly_s42.mp4 $D/${g}_hybrid_s42.mp4 \
        $V/${g}_allrl_vs_hybrid.mp4 "전체 RL  $RA" "하이브리드 (RL + cuRobo + RL)  $RH" "$g gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-15)" >> $V/video.log 2>&1 \
        && log "$tag fix-up: video -> $V/${g}_allrl_vs_hybrid.mp4" || log "$tag fix-up: video not made"
    else
      echo "not adopted: 2위 model_$K2 5 seeds $M5 % <= current $A0 % (1위 model_$K0 은 시작 체크포인트라 채택 안 함)" > $O/status.txt
      log "$tag fix-up: model_$K2 not adopted (5 seeds $M5 % <= $A0 %)"; N="$N 2위 실제 학습 체크포인트 model_$K2 5시드 $M5 % ≤ 기존 $A0 % 로 채택 안 함."
      echo "$g: $tag 채택 안 함 → 이 폴더의 ${g}_allrl_vs_hybrid.mp4 는 기존 모델과 동일 (시작 체크포인트로 렌더링)" >> final_videos/final_1207_v3/NOTE.txt
    fi
  fi
fi
python3 experiments/day_1207/make_final_1207.py experiments/2026-12-07_final_comparison.md > /dev/null 2> $O/final.err
echo "$N" > $O/note.md; python3 experiments/day_1207/report_tc.py $tag $g $M > /dev/null 2> $O/report.err; touch $O/fix_done; log "$tag fix-up done"
