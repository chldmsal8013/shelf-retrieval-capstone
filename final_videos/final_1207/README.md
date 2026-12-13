# Per-gear comparison videos (capstone, 2026-12-07)

One example episode per gear in which **both methods seat the gear from the same start scene**, shown side by side:

- **left: all-RL** (carry RL → Reorient RL → insertion RL)
- **right: cuRobo + RL hybrid** (carry RL → move and upright with the cuRobo planner → insertion RL)

These are illustrations, not statistics. The success rates are in `experiments/2026-12-06_final_comparison.md` (5 seeds × 256 envs);
later improvements are in `experiments/2026-12-09_final_comparison.md` and the 2026-12-11 reports.

## Files

| file | gear | env (seed 42) | notes |
|---|---|---|---|
| `success_pair/large_success_pair.mp4` | large | 3 | with header text: method names, insertion time, arm jerk |
| `success_pair/medium_success_pair.mp4` | medium | 1 | with header text |
| `success_pair/small_success_pair.mp4` | small | 0 | with header text |
| `presentation_media_notext/03_large_success_pair.mp4` | large | 3 | same scene, no text (for slides) |
| `presentation_media_notext/04_medium_success_pair.mp4` | medium | 1 | same scene, no text |
| `presentation_media_notext/05_small_success_pair.mp4` | small | 0 | same scene, no text |

In the no-text versions the left/right labels are not drawn; left is still all-RL and right is the hybrid.

## What each video shows

| gear | insertion time (all-RL / hybrid) | point of the example |
|---|---|---|
| large | 6.14 s / 7.00 s | similar time, but the hybrid moves much more smoothly (arm jerk in the move/upright segment 5,812 vs 22 rad/s³) |
| medium | 3.20 s / 5.52 s | all-RL is faster but rougher; over 5 seeds it drops the gear far more often, which is where the largest gap between the methods comes from |
| small | 5.64 s / 5.66 s | almost the same; for small the bottleneck is how straight the gear is held, not the move |

## How they were made

- Models: the adopted models of 2026-12-03 (the deck notes "videos recorded with the 12-03 models").
- Videos with text: `experiments/day_1203/success_pair.sh` and `experiments/hybrid_gears/make_success_pair.py`. Each side plays until
  1 s after its gear seats, then holds its last frame until the other side is done.
- No-text versions: `experiments/day_1207/notext_videos.sh`. Same envs, models and cameras, re-rendered with text drawing turned off,
  and the empty header bar cropped away. All six runs seated the gear again.
