# Final comparison: all-RL vs cuRobo hybrid, per gear (2026-12-03)

256 envs × seeds 42 / 7 / 123 / 1001 / 2002 per cell, 12 s episodes, 3-axle base with that gear's axle at (0, 0.62). Hybrid = RL carry until the gear is held 5 cm off the floor (arm brake) → cuRobo path (gear attached at its actual in-hand pose, ×0.5 speed) → RL insertion with the auto release.

| gear | method | **seated, 5-seed mean** | per seed (42 / 7 / 123 / 1001 / 2002) | drop | seated by in-hand at the hand-off 0–15° / 15–30° / 30–60° / 60°+ | middle-segment jerk max p50 (rad/s³) | time to seat p50 / p90 (s) | cuRobo plan failures |
|---|---|---|---|---|---|---|---|---|
| large | all-RL | **45.0 %** | 44.1 / 51.2 / 43.4 / 41.4 / 44.9 | 12.1 % | 82.8 / 58.8 / 21.7 / 8.2 % | 7348 | 6.39 / 7.49 | – |
| large | hybrid | **55.7 %** | 55.9 / 57.0 / 56.2 / 55.9 / 53.5 | 5.6 % | 79.9 / 76.4 / 30.3 / 8.1 % | 86 | 7.12 / 7.88 | 6.6 % |
| medium | all-RL | **37.4 %** | 37.1 / 44.9 / 32.4 / 35.5 / 37.1 | 21.6 % | 77.4 / 63.1 / 59.3 / 19.5 % | 9057 | 3.52 / 5.32 | – |
| medium | hybrid | **55.8 %** | 56.6 / 59.0 / 54.7 / 53.9 / 54.7 | 6.6 % | 85.2 / 67.0 / 53.7 / 8.7 % | 215 | 5.30 / 6.38 | 6.4 % |
| small | all-RL | **29.3 %** | 30.9 / 32.8 / 27.7 / 27.3 / 27.7 | 18.5 % | 84.4 / 65.7 / 48.8 / 24.7 % | 15696 | 6.02 / 9.37 | – |
| small | hybrid | **31.2 %** | 30.5 / 35.2 / 30.9 / 30.9 / 28.9 | 15.1 % | 73.8 / 68.6 / 41.2 / 10.3 % | 247 | 5.64 / 9.66 | 11.6 % |

## Plan failures by reason (hybrid)

- **large** (82 of 1240 planned): goal collision 45 (55 %), path (trajopt) 16 (20 %), goal floor margin 14 (17 %), IK impossible 7 (9 %); by in-hand bin 3 % / 2 % / 17 % / 7 %
- **medium** (79 of 1239 planned): goal collision 39 (49 %), goal floor margin 21 (27 %), IK impossible 10 (13 %), path (trajopt) 9 (11 %); by in-hand bin 4 % / 6 % / 10 % / 6 %
- **small** (122 of 1051 planned): goal collision 64 (52 %), path (trajopt) 26 (21 %), goal floor margin 16 (13 %), IK impossible 16 (13 %); by in-hand bin 18 % / 18 % / 20 % / 1 %

## Models and result files

- **large, all-RL:** carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt → Reorient V3 logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_04-20-42_reorient_v3/model_10600.pt → insertion logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt. Results `experiments/hybrid_ft/e2e/rlonly_s*.pt` (+ `_hyb.pt`).
- **large, hybrid:** carry model_8800 (as all-RL) → cuRobo planner v2 (scripts/curobo/hybrid_plan_v2.py, HYB_GEAR=large, V2_V1FIRST=1) → insertion logs/rsl_rl/shelf_retrieval_ur5/2026-12-02_14-36-46_insert_hybrid/model_9200.pt. Results `experiments/hybrid_v2/e2e/v1f_s*.pt` (+ `_hyb.pt`).
- **medium, all-RL:** carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_01-35-39_carryfix_medium/model_4600.pt → Reorient-medium logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_16-12-20_reorient_medium/model_14100.pt → insertion logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_20-40-21_insert_medium/model_8800.pt. Results `experiments/hybrid_medium/e2e/rlonly_s*.pt` (+ `_hyb.pt`).
- **medium, hybrid:** carry model_4600 (as all-RL) → cuRobo planner v2 (HYB_GEAR=medium) → insertion logs/rsl_rl/shelf_retrieval_ur5/2026-12-03_05-27-15_insert_hybrid_medium/model_12000.pt. Results `experiments/hybrid_medium/e2e/ft12000_s*.pt` (+ `_hyb.pt`).
- **small, all-RL:** carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/model_6500.pt → Reorient-small logs/rsl_rl/shelf_retrieval_ur5/2026-12-02_19-26-42_reorient_small/model_14500.pt → insertion logs/rsl_rl/shelf_retrieval_ur5/2026-12-03_00-04-25_insert_small/model_9000.pt (0.5 s opening ramp). Results `experiments/hybrid_small/e2e/rlonly_s*.pt` (+ `_hyb.pt`).
- **small, hybrid:** carry model_6500 (as all-RL) → cuRobo planner v2 (HYB_GEAR=small) → insertion logs/rsl_rl/shelf_retrieval_ur5/2026-12-03_10-57-02_insert_hybrid_small/model_12350.pt (0.5 s opening ramp). Results `experiments/hybrid_small/e2e/ft12350_s*.pt` (+ `_hyb.pt`).

Definitions: seated = the gear root inside the seated band on its axle at any step (pipe_reorient `seated`); drop = drop termination; middle segment = cuRobo path + settle (hybrid) or the Reorient policy until the switch (all-RL), executed arm jerk = third difference of the joint positions / dt³; time to seat = first seated step × 0.02 s from the episode start; plan failures = % of hand-offs sent to cuRobo.

## Notes for reading the table (added 12-03 16:35)

- **Hybrid − all-RL, 5-seed mean:**
  - large +10.7, medium +18.4, small +1.9 points;
  - the hybrid is ahead on every seed except small seed 42 (30.5 vs 30.9).
- **Where the hybrid gains:**
  - it reaches the hand-off more often: large 97 vs 86 %, medium 97 vs 70 %, small 82 vs 57 %;
  - it drops less;
  - the middle segment is 30–60× smoother (jerk p50).
- **Cost:** it is slower (time to seat p50 +0.7 s large, +1.8 s medium), because the cuRobo path runs at ×0.5 speed.
- **In-hand bins are conditional on reaching that method's hand-off.**
  - All-RL reaches it less often, so its bins cover an easier, filtered subset.
  - That is why its 30°+ bins can look higher than the hybrid's while its overall rate is lower.
- **Small:** the insertion is the bottleneck.
  - Insertion from an upright, centred gear is about 52 %, vs 68 % for large and 75 % for medium.
  - Hand-offs at 60°+ make up 40 % of the hybrid's small hand-offs and seat 10 %.
- **Large hybrid planner:** `V2_V1FIRST=1`, chosen before its result (see 2026-12-03_hybrid_v2.md).
  - Planner v2 without it: 49.8 %. Planner v1: 52.3 %.
  - The large insertion model_9200 was fine-tuned on v1 end states; it was not re-fine-tuned for v2 ("no training" in item 1).
- **Checkpoint selection (medium / small hybrid insertion)** used seeds 42 / 7 / 123, which are part of the 5 evaluation seeds. On the two seeds not used for selection (1001 / 2002):
  - medium 53.9 / 54.7 %;
  - small 30.9 / 28.9 %.
- **Videos:** `final_videos/final_1207/<gear>_allrl_vs_hybrid.mp4` (re-rendered 12-03 18:25–19:08, `experiments/day_1203/videos_grid.sh`).
  - Seed 42, **envs 0–15** fixed in advance in index order (not chosen by outcome); all-RL left, hybrid right, 4×4 grid per half.
  - Same tile = same env, same tile labels as before (`VIDEO_GRID=4`; "nan°" shown as "–"). Large hybrid with `V2_V1FIRST=1`.
  - The frame is scaled to 3840 px wide (factor 0.748).
  - Raw videos in `raw_n16/`; the earlier 4-env side-by-side videos in `env4/`.
  - Seated among envs 0–15, all-RL / hybrid: large 4 / 4, medium 8 / 8, small 6 / 3. Sixteen envs still do not reflect the 5-seed rates (seed 42 over 256 envs: large 44.1 / 55.9 %, medium 37.1 / 56.6 %, small 30.9 / 30.5 %).
  - "Same env" means the same initial scene; the runs can diverge from the first grasp.
