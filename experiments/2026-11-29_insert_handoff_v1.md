# InsertFromHandoff-Large-V1: policy no longer controls the gripper (11-29)

## Result first

- **Final model:** `logs/rsl_rl/shelf_retrieval_ur5/2026-11-29_16-47-14_insert_handoff_v1b/model_5900.pt`.
- **End-to-end (all-RL pipeline, 5 seeds 42/7/123/1001/2002, 3-axle scene, CarryFix3 model_8800 carry):**
  - V1: **18.4 %**
  - V0 (model_5800): 14.3 %
  - scripted insertion: 58.1 %
  - V1 gains about 4 points over V0 but is still far below scripted.
- **In-env (hand-off states test.pt, 256 envs, deterministic):**

  | | 3-seed mean (42/7/123) | held-out 1001 / 2002 |
  |---|---|---|
  | V1 model_5900 | 19.5 % | 22.3 / 19.9 % |
  | V0 model_5800 | 14.6 % | 16.8 / 12.1 % |

- **Where the gain comes from:** releases that end up seated.
  - Pipeline: seated given released goes from 49.3 % (V0) to 57.8 % (V1).
  - Release rate barely changes: 31.6 % → 33.1 %. About two thirds of hand-offs still never release; the arm hovers above the axle, outside the auto-release band.
- **Side effect:** more drops while the gripper is still closed.
  - Pipeline: 35 → 55 of about 1075.
  - In-env: 16–26 vs 6–9 per 256.
- **The 17:35 gate passed** (5.85 % ≥ 5 %), and V1 stayed above 5 % at the later check (7.0 % at it 6100, peak 22.3 %). So InsertFromBridge-Large-V0 was **not started**. Its code, scripts and init checkpoint are ready; see the end of this doc.
- **No NaN and no repeated blowups.** One blowup in 256 at seed 7 for model_5900; 0 elsewhere.

## Item 1: how V0 opened the gripper, and the state at release

V0 already used the inherited `LatchedReleaseJointPositionAction` with `auto_release=True`.
- The policy's 7th output (gripper) was in the action and in the observation (last action), but the term **ignored it**.
- Release came from the same latch as the model_325 run and model_3200:
  - grace 18 steps;
  - band |xy| < 4 mm, z 0.326–0.340, tilt < 10°;
  - grace_target 0.8, open_target 0.
- So "fixing the release" could not mean removing an RL-controlled opening; there was none. What V1 changes:
  1. The dead gripper output is removed (`action_dim` = 0).
  2. A reward is added for the quality of the release state.

Grace check (V0, seeds 42/7): max finger opening during grace 0.006 rad (noise), target never below closed, 0 releases before step 18.

**State at the moment of release:**

| | release rate | seated after release | xy at release | tilt at release | release timing |
|---|---|---|---|---|---|
| scripted (pipeline) | 69.7 % | 99.3 % | 0.06 mm | 0.5° | step ~305 |
| V0 RL (pipeline) | 31.6 % | 49 % | 2.2 mm seated / 3.25 mm failed | about 7.2–7.5° | about 55 steps after hand-off |

- **V0 in-env:** gear speed at release is about 0.13 m/s and 5 rad/s. The gear is still moving when it is let go, while scripted releases it at rest.
- **About 70 % of V0 episodes never release:** they hover at z ≈ 0.355 (above the band), xy 7–12 mm, tilt about 17°.
- **Drops:** 35 of 44 happen before any release.

Files: `insert_handoff_v1/diag_v0/`.

## Comparison: all-RL V1 vs V0 vs scripted (same seeds, pipeline)

| run | seed | handed off | seated (all) | seated / handed off | in-hand 0-15 | 15-30 | 30-60 | 60- |
|---|---|---|---|---|---|---|---|---|
| **scripted** | all | 84.0 % | **58.1 %** | 69.2 % | 96.5 % (363/376) | 91.1 % (296/325) | 32.5 % (80/246) | 3.9 % (5/128) |
| **V0 allrl** | all | 83.9 % | **14.3 %** | 17.0 % | 23.8 % (89/374) | 18.1 % (60/331) | 14.1 % (34/241) | 0.0 % (0/128) |
| **V1 allrl** | all | 84.4 % | **18.4 %** | 21.8 % | 27.5 % (105/382) | 29.7 % (99/333) | 11.5 % (28/243) | 2.5 % (3/122) |
| V1 | 42 | 81.6 % | 16.8 % | 20.6 % | 23.3 % | 28.8 % | 13.8 % | 5.3 % |
| V1 | 7 | 87.1 % | 21.5 % | 24.7 % | 27.8 % | 37.9 % | 15.4 % | 0.0 % |
| V1 | 123 | 84.4 % | 19.9 % | 23.6 % | 31.5 % | 31.0 % | 14.0 % | 0.0 % |
| V1 | 1001 | 83.2 % | 15.2 % | 18.3 % | 22.2 % | 24.2 % | 11.4 % | 3.8 % |
| V1 | 2002 | 85.5 % | 18.4 % | 21.5 % | 33.8 % | 27.7 % | 2.2 % | 4.0 % |

- **V1 beats V0 on every seed** (V0 per seed: 13.3 / 16.4 / 18.0 / 10.5 / 13.3).
- **The gain is mostly in the 15–30° in-hand bin** (18 → 30 %). The 30–60° bin is flat or slightly worse.
- Full per-seed table: `insert_handoff_v1/compare_v1_v0_scripted.md`.

**Release state (pipeline, all hand-offs; percentiles are p10 / p50 / p90):**

| | released | seated / released | xy at release, seated | xy, failed | tilt, seated | drops before release | drops after release |
|---|---|---|---|---|---|---|---|
| scripted | 69.7 % | 99.3 % | 0.02 / 0.06 / 0.15 mm | 0.05 mm | 0.5° | 2 | 0 |
| V0 | 31.6 % | 49.3 % | 1.16 / 2.18 / 3.10 mm | 3.25 mm | 7.2° | 35 | 9 |
| V1 | 33.1 % | 57.8 % | 0.98 / 2.01 / 2.89 mm | 2.34 mm | 7.6° | 55 | 19 |

- **In-env, V1 model_5900 over 5 seeds:**
  - xy at release, seated: median 1.6–2.2 mm (V0: 2.4–2.5).
  - Linear speed at release: median 0.17–0.22 m/s (V0: about 0.14).
  - Grace check: max finger opening 0.007–0.009 rad, target never below closed, 0 releases before grace.
- **Reading:** V1 releases a bit closer to the axle, so more of its releases seat. But it still releases a moving, tilted gear (about 7°, about 0.2 m/s), compared with 0.5° at rest for scripted.

## In-env selection (test.pt, 256 envs, deterministic)

| model | seed 42 | seed 7 | seed 123 | 3-seed mean | 1001 | 2002 |
|---|---|---|---|---|---|---|
| **5900** | 22.3 | 19.1 | 17.2 | **19.5** | **22.3** | **19.9** |
| 6300 | 18.0 | 16.4 | 22.7 | 19.0 | 20.7 | 15.2 |
| 6200 | 18.8 | 19.1 | 17.2 | 18.4 | | |
| 6600 | 19.5 | 16.8 | 16.4 | 17.6 | | |
| 8000 (last) | 17.6 | 19.1 | 16.0 | 17.6 | | |
| 6000 | 16.4 | 18.4 | 16.0 | 16.9 | | |
| V0 5800 (ref.) | 13.3 | 16.4 | 14.1 | 14.6 | 16.8 | 12.1 |

- Candidates were the top 6 by the seed-42 monitor value.
- Choice: highest 3-seed mean, checked on 1001/2002.
- Differences among the top 5 (17.6–19.5 %) are within the about ±3-point noise between seeds; any of them would do. model_5900 is also best on held-out.

## Progress every 100 iterations (run b; seed 42, test.pt; seated per in-hand bin)

| it | seated | released | seated / released | release step p50 | drops before / after release | 0-15 | 15-30 | 30-60 | 60- |
|---|---|---|---|---|---|---|---|---|---|
| 4800 (init) | 3.1 | 5.5 | 57.1 | 56.0 | 6 / 3 | 3.5 | 1.8 | 5.5 | 0.0 |
| 4900 | 1.2 | 3.1 | 25.0 | 50.0 | 3 / 2 | 0.0 | 1.8 | 2.7 | 0.0 |
| 5000 | 4.7 | 6.2 | 50.0 | 64.5 | 11 / 0 | 7.0 | 10.5 | 0.0 | 0.0 |
| 5100 | 3.1 | 6.2 | 25.0 | 55.5 | 8 / 2 | 0.0 | 12.3 | 1.4 | 0.0 |
| 5200 | 1.2 | 5.9 | 20.0 | 97.0 | 4 / 2 | 0.0 | 1.8 | 2.7 | 0.0 |
| 5300 | 10.5 | 18.0 | 52.2 | 56.5 | 5 / 5 | 15.1 | 15.8 | 6.8 | 0.0 |
| 5400 | 6.2 | 16.8 | 34.9 | 68.0 | 8 / 4 | 8.1 | 10.5 | 4.1 | 0.0 |
| 5500 | 8.2 | 17.6 | 31.1 | 61.0 | 12 / 4 | 12.8 | 10.5 | 5.5 | 0.0 |
| 5600 | 10.5 | 27.3 | 35.7 | 58.0 | 10 / 8 | 14.0 | 12.3 | 11.0 | 0.0 |
| 5700 | 10.9 | 21.9 | 39.3 | 53.0 | 9 / 4 | 19.8 | 14.0 | 4.1 | 0.0 |
| 5800 | 12.5 | 27.0 | 42.0 | 61.0 | 7 / 3 | 15.1 | 28.1 | 4.1 | 0.0 |
| **5900** | **22.3** | 34.8 | 58.4 | 54.0 | 20 / 4 | 27.9 | 29.8 | 17.8 | 7.5 |
| 6000 | 16.4 | 27.3 | 52.9 | 61.0 | 18 / 4 | 17.4 | 14.0 | 19.2 | 12.5 |
| 6100 | 7.0 | 12.1 | 54.8 | 64.0 | 23 / 2 | 9.3 | 0.0 | 8.2 | 10.0 |
| 6200 | 18.8 | 29.3 | 61.3 | 57.0 | 18 / 4 | 30.2 | 17.5 | 8.2 | 15.0 |
| 6300 | 18.0 | 25.4 | 60.0 | 65.0 | 23 / 3 | 25.6 | 14.0 | 15.1 | 12.5 |
| 6400 | 14.8 | 27.3 | 47.1 | 61.5 | 22 / 3 | 24.4 | 10.5 | 9.6 | 10.0 |
| 6500 | 8.2 | 18.4 | 36.2 | 60.0 | 23 / 5 | 9.3 | 7.0 | 6.8 | 10.0 |
| 6600 | 19.5 | 25.4 | 67.7 | 62.0 | 16 / 3 | 23.3 | 22.8 | 12.3 | 20.0 |
| 6700 | 12.5 | 19.5 | 50.0 | 64.5 | 14 / 2 | 16.3 | 14.0 | 12.3 | 2.5 |
| 6800 | 15.6 | 23.4 | 51.7 | 62.0 | 12 / 8 | 22.1 | 17.5 | 9.6 | 10.0 |
| 6900 | 16.0 | 22.3 | 57.9 | 64.0 | 18 / 4 | 22.1 | 10.5 | 11.0 | 20.0 |
| 7000 | 15.2 | 23.8 | 50.8 | 59.0 | 18 / 4 | 27.9 | 5.3 | 9.6 | 12.5 |
| 7100 | 14.8 | 23.0 | 50.8 | 59.0 | 11 / 10 | 20.9 | 12.3 | 9.6 | 15.0 |
| 7200 | 12.1 | 21.5 | 47.3 | 63.0 | 14 / 4 | 11.6 | 10.5 | 13.7 | 12.5 |
| 7300 | 7.0 | 10.9 | 50.0 | 61.5 | 16 / 0 | 8.1 | 5.3 | 5.5 | 10.0 |
| 7400 | 10.9 | 19.1 | 51.0 | 60.0 | 17 / 4 | 16.3 | 5.3 | 9.6 | 10.0 |
| 7500 | 11.3 | 18.8 | 45.8 | 59.0 | 16 / 2 | 18.6 | 3.5 | 11.0 | 7.5 |
| 7600 | 12.5 | 17.2 | 52.3 | 61.0 | 13 / 2 | 16.3 | 14.0 | 6.8 | 12.5 |
| 7700 | 12.1 | 20.3 | 50.0 | 60.0 | 20 / 5 | 16.3 | 7.0 | 9.6 | 15.0 |
| 7800 | 9.8 | 18.8 | 43.8 | 58.0 | 20 / 1 | 14.0 | 7.0 | 9.6 | 5.0 |
| 7900 | 12.1 | 21.9 | 41.1 | 57.0 | 17 / 4 | 14.0 | 12.3 | 12.3 | 7.5 |
| 8000 | 17.6 | 25.4 | 58.5 | 58.0 | 18 / 5 | 24.4 | 19.3 | 12.3 | 10.0 |

- About 1100 iterations to recover from the init (V0 attempt-2 4800 with the gripper column removed).
- Peak at 5900–6600, then a plateau around 10–17 % with no further gain.
- Drops before release go from about 5–10 to about 15–23 from it 5900 on.
- Training stopped at the 4.7 h wall-clock limit (21:32), at it 8000.

## What was done

1. **`AutoReleaseGripperAction`** (`mdp/actions.py`, new class, a subclass of `LatchedReleaseJointPositionAction`):
   - `action_dim` = 0, so the policy outputs 6 arm values and observes 45 values (V0: 7 / 46).
   - Latch values are copied from V0 (= 3-axle large / model_325).
   - On the latch step it records `_just_latched` and the release state (xy, tilt, lin / ang speed).
2. **`place_release_quality`** (`mdp/rewards.py`): a one-shot reward on the latch step, weight 1000:
   `(1 − xy/4 mm)+ · (1 − tilt/10°)+ · exp(−speed/0.1 m/s)`
3. **`UR5ShelfRetrievalPlaceInsertFromHandoffLargeV1EnvCfg`** (subclass of the V0 cfg), registered as `Isaac-ShelfRetrieval-Place-InsertFromHandoff-Large-V1`:
   - same start states, gear-pose observation, relative action, upright reward and refresh_contacts as V0;
   - `gripper_raw` reward removed (the policy no longer outputs a gripper value);
   - `release_quality` added;
   - `release_on_axle` kept (see run a).
4. **Init** (`insert_handoff_v1/init_v1.py`): V0 attempt-2 model_4800 with input column 40 (last gripper action) and output row 6 dropped. All other weights are unchanged.
5. **Training:** PPO, lr 1e-3, entropy_coef 0.001, 256 envs, action_rate −0.005, 4.7 h limit. Every 100 iterations, `monitor_v1.py` ran the in-env eval with release diagnostics (`insert_handoff/eval_release.py --task ...-V1`).
6. **Pipeline:**
   - `shelf_diag/pipeline_shelf.py` now reads the output size from the checkpoint and uses the V1 observation layout when there are 6 outputs. This is off by default, so the old runs are unchanged.
   - Command: `run_pipe.sh handoff allrl_v1 "42 7 123 1001 2002" model_5900.pt 3`.

## Judgement calls

- **"Remove the release from the policy" = remove the dead output.** V0 already ignored the gripper output, so the only change to the release mechanism was removing it from the action and observation.
- **Same release thresholds as 3-axle large / model_325,** as asked; they were not tuned.
- **release_quality reward added.** Removing the output alone would change nothing, because the output was already ignored. The V0 diagnosis showed that failed releases are 3 mm off, 7° tilted and still moving, so the reward targets exactly those three. Weight 1000 makes it comparable in scale to `release_on_axle`.
- **Run a (release_on_axle removed) was stopped by hand** at it ~5650, after about 75 minutes at 2–5 % seated. Released was only 4–10 %, against 12–19 % for V0 attempt 3 at the same stage.
  - Cause: the one-shot quality reward alone was too sparse to keep the policy entering the band.
  - Fix: restored release_on_axle and restarted as run b with the same init and the time budget reset (4.7 h, so the whole V1 effort was about 6 h).
  - Archived in `insert_handoff_v1/run_a/`.
- **Init from attempt 2's model_4800, entropy 0.001,** as requested. Attempt 2 collapsed at 0.005 because std grew; 0.001 gave no std growth here.
- **17:35 gate:** mean of the last two held-out evals = (1.2 + 10.5) / 2 = 5.85 % ≥ 5 % → continue. At the later check (it 6100: 7.0 %, recent mean about 15 %) it was again ≥ 5 % → continue; bridge not started.
- **Selection:** top 6 by seed 42, then 3-seed mean, then held-out check, the same protocol as V0.
- **Noise:** GPU PhysX is not deterministic, so seed-to-seed spread is about ±3 points in-env and about ±5 points between pipeline runs. The V1 vs V0 gap (+4 points end-to-end, +5 in-env, and better on every seed) is larger than one run's noise, but not by a wide margin.

## Why V1 is still far from scripted, and next options

- **Release rate is the bottleneck.** 2/3 of hand-offs never release, against 30 % for scripted. The policy hovers about 15 mm too high with about 17° tilt, outside the band. The release-quality reward only helps the episodes that do release.
- **The release state is still worse than scripted's.** Releases happen about 55 steps after hand-off, with the gear moving and tilted about 7°, compared with ~305 steps, at rest, 0.5° for scripted. The policy trades precision for speed.
- **More closed-gripper drops:** the arm moves faster near the axle, which shakes the gear out of a closed gripper.
- **Options:**
  1. **InsertFromBridge** (prepared): start RL from the scripted bridge end state, where the gear is already above the axle and nearly at rest. The remaining job is then only the last few mm, where model_3200 is strong.
  2. **Hybrid:** use the scripted bridge plus scripted insertion for in-hand 30°+ (the RL gain is only in 0–30°).
  3. **Speed limit** near the axle: a penalty on gear speed inside the band before release.

## InsertFromBridge-Large-V0 (prepared, not run)

- **Env:** `Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V0`, registered in `config/ur5/__init__.py` with its cfg in `joint_pos_env_cfg.py`.
- **Scripts** (all in `experiments/insert_bridge/`):
  - `init_bridge.py` → `logs/.../2026-11-29_17-00-00_bridge_init/model_3200.pt` (already created);
  - `record_bridge.sh`, `merge_bridge.py`, `eval_release.py`, `monitor_bridge.py`.
- **Order:** record (seeds 5001–5016) → merge (train 5001–5014 / test 5015–5016) → smoke test → train 4 h with entropy 0.001.

## Files

- **Env and code:** `mdp/actions.py` (AutoReleaseGripperAction), `mdp/rewards.py` (place_release_quality), `config/ur5/joint_pos_env_cfg.py` and `__init__.py` (V1 and Bridge cfgs), `shelf_diag/pipeline_shelf.py` (6-output policy support, RECORD_BRIDGE, `--after bridge_rl`).
- **`insert_handoff_v1/`:**
  - `init_v1.py`, `monitor_v1.py`, `cand_v1.sh`, `gate_1735.sh`;
  - `progress.log` (run a and run b);
  - `evals/` (all in-env json: seed-42 monitor, candidates on 7/123, held-out 1001/2002);
  - `diag_v0/`, `run_a/`, `compare_v1_v0_scripted.md`.
- **Pipeline outputs:** `insert_handoff/pipeline/allrl_v1_s{42,7,123,1001,2002}.{pt,out}`.
- **Checkpoints:**
  - init: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-29_06-30-00_handoff_v1_init/model_4800.pt`
  - run b: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-29_16-47-14_insert_handoff_v1b/` (final: model_5900)
- Nothing was committed.
