# Small-gear grasp + carry: diagnosis and CarryFix fine-tune (11-27)

## Result

- **Small gear, full pipeline end to end** (grasp+carry policy → bridge → scripted insertion with the 0.5 s opening
  ramp, 256 envs, 12 s): **0.8 % → 24.5 %** (model_6500, seeds 42 / 7 / 123: 23.4 / 28.5 / 21.5 %).
  - Checkpoint: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/model_6500.pt`
  - Start = medium CarryFix model_4600 on the small gear: lifted grasp 15.6 %, reach 11.3 %, ≤ 15° at hand-off 0 %,
    seated 0.8 %, drop 11.7 %.
  - model_6500 (3 seeds): lifted grasp 64–73 %, reach 49–54 %, ≤ 15° 22–28 % of hand-offs, drop 18–22 %.
- **Stop rule** ("within 3 h, end to end not above 10 % and grasp not rising → stop and diagnose"): did not apply. End to
  end passed 10 % at iteration 5200 (~1 h in), and lifted grasp rose from 16 % to 70–80 %. The run ended at the **3 h
  limit** (iteration 6701).
- What is left: the policy still knocks the gear over before grasping (99.6 %). 38 % of hand-offs hold the gear 60–90°
  off the gripper axis, and those almost never seat (2 %); gears within 15° seat 91 %.

## 1. Diagnosis before training (medium CarryFix model_4600 on the small gear, 256 envs, seed 42)

`diag/carry_diag_small_model4600.out`, analysis `diag/diag_analysis_small.txt` (also model_4123 for comparison). Small gear: radius 10.9 mm
(medium 21, large 31), height 5–30 mm above the root, as medium.

| | model_4600 (medium CarryFix) | model_4123 (original medium carry) |
|---|---|---|
| tipped > 5° on the floor before the first grasp | 100 % | 100 % |
| first finger contact: step / body | step 9; inner finger (left 61 %, right 39 %) | step 7; inner finger (right 66 %) |
| contact point: radius / gear radius, height | **1.0 (tooth tips)**, 15 mm | 1.0, 18 mm |
| EE height above the gear root at contact | 38 mm | 37 mm |
| EE horizontal speed at contact | **1.5 m/s** | 1.3 m/s |
| finger joint at contact | 0.46 (fingers ~36 mm apart; gear 22 mm) | 0.4 |
| tipped within 10 steps of the first touch | 94 % | 94 % |
| never grasped | 66 % | 72 % |
| in-hand angle at grasp (median) / ≤ 15° at hand-off | 66° / 0 % | 78° / 0 % |

- **Where the fingers touch.** The previous report said the fingertips come down "where the medium rim would be". Measured,
  the closest finger point is on the small gear's own outer radius (r/R 1.0, tooth tips) at mid-height. The fingers
  are not lowered onto the gear: the EE sweeps sideways at ~1.5 m/s about 38 mm above the root with the fingers ~36 mm
  apart, and an inner finger clips the 22 mm gear's teeth and knocks it over. This is the same motion as with the medium and large gears;
  the small gear leaves less clearance (7 mm per side at finger 0.46).
- **Tilt at the moment of grasp.** The gear is already standing (world tilt p50 103°) when it is gripped. The in-hand angle
  at grasp is 66° (model_4600), and as with the large gear it hardly changes afterwards: lift / turn / deceleration
  each change it by ~0° (median).

### Grasp check range 0.30–0.70 (`diag/grasp_range_check.txt`, `diag/grasp_metric_check.txt`)

- Finger while the small gear is physically held: p1/10/50/90/99 = 0.24 / 0.55 / 0.60 / 0.64 / 0.67. **Upper bound 0.70
  fits** (0.1 % of held steps above it).
- **Lower bound 0.30 does not fit.** At finger 0.30–0.50 the fingers are 30–55 mm apart and touch nothing, but a small
  gear on the floor is within the 10 cm grasp-check distance. With 0.30 the grasp flag was set in 99 % of envs while 51 %
  ever lifted the gear, and 84 % of flagged steps were not physical holds. → **0.50** for the small env: it keeps 92 % of
  the physically held steps. With 0.50 the flag agrees 99.9 % with "gear lifted > 0.25 for 10 steps".
- Finger closing target: **not changed.** The gripper action (target 0.4 + 0.4·a, clip 0–0.8) closes to 0.8. The small
  gear stops the fingers at ~0.60, so the squeeze margin is ~0.2, similar to the medium gear (~0.5 → 0.8). The diagnosed
  failure is the approach, not the closing. A different mapping would also change what the resumed policy's gripper output
  means.
- Grasp metric for this report: the old pipeline "physical grasp" (root z > 0.215) counts a small gear standing on its edge
  and propped against a finger. A tipped small gear rests at root z ~0.213, and 72 % of resting gears in the diagnosis
  were tipped. I use **lifted grasp = root z > 0.25, within 5 cm of the EE, ≥ 10 steps** and list the old number next to it.

## 2. Changes (new env, fine-tune with --resume)

Env `Isaac-ShelfRetrieval-Place-CarryFix-Small-V0` (`UR5ShelfRetrievalPlaceCarryFixSmallEnvCfg`) = Place-CarryFix-V0 (the env of
model_4600: gear-axis observation, in-hand angle cost −2.5, approach-speed cost −5, model_4123 hold terms) plus:

| change | why |
|---|---|
| small centred gear USD, 4.9 g | the task |
| `grasp_finger_lo` 0.30 → 0.50 | see the grasp-range check: 0.30 flags "grasped" for fingers that touch nothing |
| `gpu_collision_stack_size` 2²⁸ | the small gear on Place-V0 overflowed the default (67 MB needed at 256 envs) |

Nothing else. The in-hand and approach-speed weights are kept from CarryFix so the run is comparable with large/medium.
Resumed from `2026-11-27_01-35-39_carryfix_medium/model_4600.pt` (already 44 inputs, no widening). 256 envs,
seed 42, action_rate −0.005, save every 25. Smoke test (5 iterations): `small_carry/smoke5.log`, 3.4 s/iteration.

Evaluation (monitor every 100 iterations, then candidates): `pipeline_gear.py` (scratchpad; copies under
`experiments/large_rl_insert/`) with `RAMP=25`. After the auto-release latch, the finger target goes linearly from 0.63 to 0
over 25 steps (0.5 s), as in the small insertion env, instead of opening at once.

## 3. Every 100 iterations (seed 42, 256 envs)

| it | lifted grasp | (z > 0.215) | reach 3 cm | ≤ 15° of hand-offs | in-hand p50 | **seated** | drop | blowup |
|---|---|---|---|---|---|---|---|---|
| 4600 (start) | 15.6 | 38.3 | 11.3 | 0.0 | 76.5 | **0.8** | 11.7 | 0.0 |
| 4700 | 32.4 | 45.7 | 0.0 | – | – | **0.0** | 14.8 | 0.0 |
| 4800 | 44.9 | 52.3 | 24.2 | 16.4 | 58.8 | **6.6** | 26.2 | 0.4 |
| 4900 | 48.4 | 53.1 | 21.5 | 6.9 | 55.6 | **5.9** | 27.0 | 0.8 |
| 5000 | 51.2 | 58.2 | 33.2 | 11.6 | 47.3 | **9.8** | 26.6 | 0.4 |
| 5100 | 49.2 | 54.3 | 30.1 | 5.1 | 69.8 | **6.2** | 32.8 | 0.0 |
| 5200 | 60.9 | 63.3 | 39.1 | 11.8 | 48.2 | **10.9** | 32.4 | 0.0 |
| 5300 | 66.8 | 72.3 | 42.2 | 14.3 | 51.1 | **10.9** | 28.9 | 0.0 |
| 5400 | 78.5 | 81.6 | 56.2 | 10.5 | 51.6 | **15.2** | 22.3 | 0.0 |
| 5500 | 66.8 | 71.5 | 48.4 | 14.1 | 53.6 | **12.5** | 33.2 | 0.0 |
| 5600 | 75.4 | 77.7 | 48.4 | 8.5 | 46.1 | **18.0** | 25.8 | 0.0 |
| 5700 | 77.0 | 78.5 | 58.6 | 21.6 | 44.5 | **25.0** | 23.8 | 0.0 |
| 5800 | 77.7 | 79.3 | 59.8 | 19.0 | 50.4 | **19.9** | 26.2 | 0.0 |
| 5900 | 76.2 | 78.1 | 32.4 | 15.3 | 51.7 | **9.0** | 23.4 | 0.0 |
| 6000 | 73.4 | 74.2 | 56.6 | 17.0 | 54.3 | **21.9** | 16.0 | 0.0 |
| 6100 | 77.0 | 77.7 | 47.3 | 16.5 | 41.6 | **23.4** | 16.4 | 0.0 |
| 6200 | 82.4 | 83.6 | 63.7 | 19.3 | 43.0 | **28.5** | 15.6 | 0.0 |
| 6300 | 78.5 | 81.6 | 19.5 | 2.0 | 67.5 | **2.0** | 18.0 | 0.0 |
| 6400 | 71.9 | 75.0 | 32.8 | 23.9 | 51.4 | **12.9** | 22.7 | 0.0 |
| 6500 | 69.5 | 74.2 | 53.9 | 22.2 | 44.0 | **23.4** | 18.0 | 0.0 |
| 6600 | 74.6 | 77.3 | 43.8 | 17.6 | 47.8 | **19.5** | 13.3 | 0.0 |
| 6700 | 73.4 | 77.7 | 57.4 | 12.3 | 48.4 | **19.9** | 18.8 | 0.0 |
| 6750 (last) | 75.4 | 77.7 | 57.4 | 19.0 | 42.4 | **20.7** | 21.1 | 0.0 |

Iterations 4700–4800 ran at up to 12.5 s/iteration (the large RL-insertion evaluation shared the GPU), otherwise ~3.5 s.
Checkpoints swing (6200 28.5 % → 6300 2.0 % → 6500 23.4 %), as in the large run.

## 4. Candidate selection (seeds 7 / 123; `cand/`)

| model | seed 42 | seed 7 | seed 123 | **mean** | drop (42 / 7 / 123) | ≤ 15° of hand-offs (7 / 123) |
|---|---|---|---|---|---|---|
| 5700 | 25.0 | 21.1 | 23.0 | 23.0 | 23.8 / 28.9 / 25.8 | 23.8 / 18.1 |
| 6000 | 21.9 | 19.9 | 19.5 | 20.4 | 16.0 / 17.6 / 16.4 | 11.4 / 10.8 |
| 6100 | 23.4 | 20.3 | 18.4 | 20.7 | 16.4 / 17.6 / 13.7 | 15.1 / 16.1 |
| 6200 | 28.5 | 17.2 | 21.5 | 22.4 | 15.6 / 19.9 / 19.1 | 15.1 / 14.2 |
| **6500** | 23.4 | 28.5 | 21.5 | **24.5** | 18.0 / 21.5 / 17.6 | 28.1 / 23.4 |

Chosen: **model_6500** (best 3-seed mean, fewer drops than 5700, highest ≤ 15° share).

## 5. What changed and what is left (model_6500 diagnosis, `diag/diag_analysis_model6500.txt`, `diag/per_env_analysis_6500.txt`)

- Grasping got much better: never grasped 66 % → 25 %, gear held at hand-off 11 → 56 %, drops among handed-off gears 1 of 144.
- The approach is the same kind of motion: tipped before the grasp 99.6 %, first touch an inner finger at the tooth tips
  (r/R 1.0, 14 mm high), EE 38 mm above the root, 1.2 m/s sideways, finger 0.5. It now comes down faster (vertical
  −0.6 m/s at the tipping step vs −0.1) and recovers the knocked-over gear instead of losing it.
- In-hand angle at grasp: median 66° → 58°, ≤ 15° share 3 → 14 %, at hand-off 0 → 22 %. Unlike the large gear (58° → 21°),
  the small gear is mostly gripped across its side.
- Seated by in-hand angle at hand-off (seed 42, 144 hand-offs):

  | in-hand at hand-off | n | seated |
  |---|---|---|
  | 0–15° | 32 | 90.6 % |
  | 15–30° | 24 | 58.3 % |
  | 30–60° | 33 | 48.5 % |
  | 60–90° | 55 | **1.8 %** (bridge ends 71 mm off the peg: turning a gear held edge-on upright is outside what the bridge reaches) |

- **Opening ramp:** same model, seed 42, without the ramp (open at once): 22.3 % vs 23.4 % with it. The same 60 gears are
  released; the ramp turns 3 "released but not seated" into seated. In the pipeline the ramp matters little, because the
  losses are earlier (hand-offs that never reach the release band).

Next levers (not done): the 60–90° group (38 % of hand-offs) is the largest loss. Options: a stronger in-hand cost for
small (the in-hand term was only −0.2 to −0.9 per episode against a total reward of 130–200), a slower and lower final
approach (the speed term again did not slow it), or a bridge / scripted re-grasp that can handle edge-on grasps.

## Judgement calls (made without asking)

- Diagnosed with model_4600 (the resume start, as asked) and also model_4123 for comparison; the two look the same.
- Grasp check lower bound 0.50 for small (data above); upper bound and gripper closing unchanged.
- Grasp success measured as "lifted > 0.25" because the old 0.215 threshold counts tipped gears; both are listed.
- Approach-speed and in-hand weights unchanged from CarryFix (comparability with large/medium), even though the speed term
  did not slow the approach for large either.
- The 3 h stop rule was judged at the end. It did not apply, so the run simply ended at 3 h. Candidates: the 5 best checkpoints
  by seed 42, chosen by 3-seed mean.
- Item 3 (large + RL insertion, `2026-11-27_large_rl_insert.md`) ran in parallel during iterations ~4650–4850 and slowed
  training there.

## Files

- Env: `config/ur5/joint_pos_env_cfg.py` (`UR5ShelfRetrievalPlaceCarryFixSmallEnvCfg`), registration in `config/ur5/__init__.py`.
- Run: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/` (model_4600 … model_6750; final **model_6500**);
  smoke run `*_carryfix_small_smoke`.
- `experiments/small_carry/`: `monitor.py`, `progress.log`, `train_console.log`, `smoke5.log`, `evals/` (incl. start
  `eval_4600base_s42.out`), `cand/` (`run_cand.sh`, `eval_K_sS.out`), `diag/` (diagnosis outputs and analyses, per-env runs
  with and without the ramp).
