# InsertFromHandoff-Large: RL insertion from the CarryFix3 hand-off (11-28 ~ 11-29)

## Result first

- **All-RL end to end (CarryFix3 model_8800 → InsertFromHandoff model_5800), 256 envs × 5 seeds: 14.3 % seated.**
  The scripted pipeline (model_8800 + bridge + scripted insertion), on the same seeds and the same 3-axle scene, gets **58.1 %**.
  RL insertion does worse in every in-hand tilt bin. The gap is smallest at 30–60° (14 % vs 33 %).
- Selected checkpoint: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-29_03-07-07_insert_handoff3/model_5800.pt`.
  - In-env (held-out hand-off states, test.pt): 13.3 / 16.4 / 14.1 % on seeds 42 / 7 / 123 (mean 14.6 %).
  - Seeds not used for selection: 16.8 / 12.1 % on 1001 / 2002 (mean 14.5 %).
  - The in-env score (≈14.5 %) and the pipeline score (14.3 %) agree. So the remaining gap is the policy itself, not a mismatch between the training env and the real hand-off.
- Training: 3 attempts, about 5.9 h of training in total (within the 6 h limit). No NaN, and blowups stayed at 0–0.4 %.
  - Attempt 1 never learned to turn the gear.
  - Attempt 2 learned it (best 7.8 % seated at iteration 4800), but the action std then grew without bound and seated fell back to 0 %.
  - Attempt 3 resumed attempt 2's model_4800 with entropy_coef 0 and reached 13 %. It kept fluctuating between 5 and 13 % until the time limit.
- Main failure mode: the RL policy releases early and often in the wrong place. Only ~31 % of hand-offs release (scripted: ~70 %), about 55 steps after hand-off (scripted ~305). Gears rarely seat after a release (seated / released ≈ 50 %).

## Comparison: all-RL vs scripted (same seeds, 256 envs, BASE3AX scene, CF3 model_8800 carry)

Per-bin values are seated / hand-offs in that bin. "In-hand" is the angle between the gear axis and the gripper axis at hand-off.

| run | seed | handed off | seated (all) | seated / handed off | in-hand 0-15 | in-hand 15-30 | in-hand 30-60 | in-hand 60+ |
|---|---|---|---|---|---|---|---|---|
| scripted | 42 | 84.0% | 55.9% | 66.5% | 93.3% (70/75) | 93.3% (56/60) | 30.9% (17/55) | 0.0% (0/25) |
| scripted | 7 | 85.2% | 65.2% | 76.6% | 100.0% (88/88) | 90.2% (55/61) | 47.9% (23/48) | 4.8% (1/21) |
| scripted | 123 | 81.6% | 54.3% | 66.5% | 95.7% (67/70) | 90.9% (60/66) | 24.4% (11/45) | 3.6% (1/28) |
| scripted | 1001 | 83.2% | 57.8% | 69.5% | 98.7% (76/77) | 86.7% (52/60) | 36.7% (18/49) | 7.4% (2/27) |
| scripted | 2002 | 85.9% | 57.4% | 66.8% | 93.9% (62/66) | 93.6% (73/78) | 22.4% (11/49) | 3.7% (1/27) |
| **scripted** | all | 84.0% | **58.1%** | 69.2% | 96.5% (363/376) | 91.1% (296/325) | 32.5% (80/246) | 3.9% (5/128) |
| allrl | 42 | 81.6% | 13.3% | 16.3% | 20.5% (15/73) | 19.7% (12/61) | 13.5% (7/52) | 0.0% (0/23) |
| allrl | 7 | 87.5% | 16.4% | 18.8% | 28.1% (25/89) | 15.8% (9/57) | 14.5% (8/55) | 0.0% (0/23) |
| allrl | 123 | 81.2% | 18.0% | 22.1% | 35.2% (25/71) | 19.4% (13/67) | 18.2% (8/44) | 0.0% (0/26) |
| allrl | 1001 | 82.8% | 10.5% | 12.7% | 15.6% (12/77) | 13.6% (9/66) | 14.6% (6/41) | 0.0% (0/28) |
| allrl | 2002 | 86.3% | 13.3% | 15.4% | 18.8% (12/64) | 21.2% (17/80) | 10.2% (5/49) | 0.0% (0/28) |
| **allrl** | all | 83.9% | **14.3%** | 17.0% | 23.8% (89/374) | 18.1% (60/331) | 14.1% (34/241) | 0.0% (0/128) |

Other pipeline numbers (from the RESULT lines in pipeline/*.out):

| | released (of handed off) | steps hand-off → release (p50) | drops among handed off (5 seeds) |
|---|---|---|---|
| scripted | 66.8–77.1 % | 305–310 | 2 |
| allrl | 28.3–33.2 % | 55–57 | 44 |

Hand-off rates match (84 %), as expected, since the carry policy and seeds are the same. Seed 42 vs 7, for example, shows that the GPU physics differs run to run.

## In-env selection and held-out check (model_5800 etc., hand-off states test.pt, 256 envs, deterministic)

| checkpoint | seed 42 | seed 7 | seed 123 | 3-seed mean |
|---|---|---|---|---|
| attempt 2 model_4600 | 2.3 | 2.3 | 2.7 | 2.4 |
| attempt 2 model_4800 | 7.8 (2.0 on re-eval) | 5.5 | 5.9 | 6.4 (4.5) |
| attempt 3 model_5400 | 12.9 | 13.3 | 11.7 | 12.6 |
| attempt 3 model_5700 | 11.3 | 10.5 | 5.9 | 9.2 |
| **attempt 3 model_5800** | **13.3** | **16.4** | **14.1** | **14.6** |
| attempt 3 model_5900 | 12.5 | 12.1 | 15.2 | 13.3 |

model_5800 on seeds not used for selection:

| seed | seated | <=15 | 15-30 | 30-60 | 60+ | released | drop |
|---|---|---|---|---|---|---|---|
| 1001 | 16.8 | 18.9 | 23.2 | 13.8 | 2.9 | 34.4 | 3.1 |
| 2002 | 12.1 | 15.7 | 15.7 | 9.8 | 2.2 | 25.0 | 3.5 |

Noise: GPU physics is non-deterministic. The same model_4800 gave 7.8 % and 2.0 % on seed 42 in two evals. Treat differences of a few points between checkpoints as noise.

## Progress every 100 iterations (in-env seed 42, test.pt, per start-state in-hand bin)

See [insert_handoff/progress_table.md](insert_handoff/progress_table.md) for every row; raw lines are in insert_handoff/progress.log and attempt1/progress.log. Summary:

| attempt | iterations | seated % (seed 42) | notes |
|---|---|---|---|
| 1 | 3300–3500 | 0 / 0 / 0 | upright reward ≈ 0; stopped after 300 iterations |
| 2 | 3300–4700 | 0 → 1.6 (4100) → 2.3 (4600) | first seats, mostly in the 30–60° bin |
| 2 | 4800 | **7.8** (<=15 11.6, 15-30 3.5, 30-60 11.0, 60+ 0) | best of attempt 2 |
| 2 | 4900–5400 | 2.7 → 0 → 0 | action std 0.47 → 0.62, collapse; stopped by hand |
| 3 | 4900–5300 | 7.8, 7.0, 9.4, 4.7, 10.2 | resumed from model_4800, entropy 0; std 0.45 → 0.39 |
| 3 | 5400–5900 | 12.9, 6.6, 5.5, 11.3, **13.3**, 12.5 | |
| 3 | 6000–6350 | 9.0, 8.6, 5.5, 8.2, 4.7 | std 0.32; wall-clock limit at 6351 |

## What was done

1. **Hand-off recording** (record.sh, seeds 3001–3016, 4 lanes; `RECORD_HANDOFF` option in pipeline_shelf.py).
   - CarryFix3 model_8800 large carry, 256 envs per seed.
   - A state is recorded when the env grasp check passes and the gear is within 3 cm (xy) of the peg (0, 0.62).
   - Fields: 12 joint angles (arm and fingers), joint velocities, gear pose, quaternion and velocity, EE pose, in-hand angle, world tilt, xy offset to the peg.
   - 3,409 states total. Gear world tilt p10/50/90 57 / 103 / 120°; in-hand angle 6.9 / 21.6 / 73.9°.
   - Split by seed, so test states come from carry rollouts not seen in training:
     - train.pt = seeds 3001–3014: 2,982 states (bins 1062 / 809 / 689 / 422);
     - test.pt = seeds 3015–3016: 427 states (bins 154 / 114 / 99 / 60).
2. **New env `Isaac-ShelfRetrieval-Place-InsertFromHandoff-Large-V0`.** It is a new class added to joint_pos_env_cfg.py; existing envs are unchanged.
   - **Reset** `reset_held_from_states`: a random recorded state per env (all 12 joints + gear pose), with `refresh_contacts=True` (the reset-fix option). No bridge script: RL acts from step 0.
   - **Observations:** the 43 low-start observations plus the CarryFix gear axis (3) = 46.
   - **Action:** `EpisodeStartRelativeJointPositionAction`, target = joint pose at episode start + scale × action, with per-joint scale pan 0.25, lift 0.25, elbow 0.4, wrist 1 1.0, wrist 2 0.8, wrist 3 1.0 rad.
   - **Scene and rules:** the 3-axle base, moved so the large axle sits at the carry target (0, 0.62); auto release (grace 18, xy < 4 mm, z 0.326–0.340, tilt < 10°); episode 12 s / 600 steps; all LowStart-Large rewards.
   - **Added reward:** `gear_upright` (progress reward on 1 − tilt/180), weight 300.
3. **Initialisation from model_3200** (init_ckpt.py).
   - The first layer is widened 43 → 46 with zero weights for the new inputs, in actor and critic, with Adam moments widened too.
   - The arm output rows of the last actor layer, their bias and std are rescaled by 0.1/scale. With the new per-joint scale, a given network output then moves the joints by the same amount as before. Adam moments are scaled to match.
   - Attempt 2 onward: the arm std is set to 0.1 rad (pan, lift, elbow) and 0.3 rad (wrists).
4. **Monitor** (monitor.py): every 100 iterations, an in-env eval (seed 42, test.pt). It stops on NaN/inf, on training blowup > 2 % over the last 100 iterations, or at the wall-clock limit.
5. **Pipeline eval** (run_pipe.sh, compare.py).
   - `--after handoff` hands the carry policy's state straight to the insertion policy, with the same observation layout and the same auto-release rule. `--after scripted` is the baseline.
   - Both use `BASE3AX=1` (the same scene as training), 256 envs, and seeds 42, 7, 123, 1001, 2002.

## Judgement calls

- **Action design: start-relative with a larger per-joint scale, not a bigger scale around the fixed pose.** Offline IK on 600 hand-off states (need_dq.py) estimated the joint moves needed to seat the gear.
  - Measured from the episode start: max-joint |dq| median 1.4–1.8 rad per in-hand bin, p95 up to 3.3 rad.
  - Measured from the fixed offset: median 1.7–2.8 rad, p95 2.9–5.0 rad.
  - Per joint (p95, from start): pan 0.52, lift 0.47, elbow 0.75, wrist 1 2.06, wrist 2 1.57, wrist 3 1.89.
  - The start-relative frame needs smaller and more uniform moves, and action = 0 means "hold the hand-off pose", which is a safe default. The scale was set per joint near these p95 values: large on the wrists, small on the shoulder and elbow so exploration noise does not swing the arm.
- **Base moved, axle not moved.** The carry policy brings the gear to (0, 0.62), so the 3-axle base is shifted (x +0.0353) to put the large axle there. Targets and release rules then stay those of LowStart-Large.
- **Zero joint velocities at reset.** The recorded velocities are small at hand-off. Writing them back with fresh contacts risked blowups, so all resets start at rest. The pipeline run shows this had no measurable cost (in-env 14.5 % ≈ pipeline 14.3 %).
- **Upright reward (weight 300).** The inherited progress rewards are multiplied by (1 − tilt/60°)², which is zero for most hand-offs: world tilt median 103°. So the policy got no signal to turn the gear. The reward was added at 30 in attempt 1, but it was then worth 0.33 per episode against ≈ 14 for just holding. Raised to 300 for attempt 2.
- **Attempt 1 stopped after 300 iterations.** No upright progress at all. Wrist 1 exploration was 0.054 rad, because the rescaled std was too small. Fixed with the std reset above.
- **Attempt 2 stopped by hand at iteration ~5420, attempt 3 resumed from model_4800 with entropy_coef 0.** The std rose steadily (0.30 → 0.62) under the shared PPO config's entropy_coef 0.005, and seated went from 7.8 % to 0 %. This was not a NaN or blowup stop, but continuing would have used the remaining budget on a collapsing run. The entropy setting is a command-line override (`agent.algorithm.entropy_coef=0.0`); the shared PPO config is unchanged.
- **Time budget.** 6 h total counted across attempts: attempt 1 ≈ 0.5 h, attempt 2 ≈ 3.1 h, attempt 3 2.35 h.
- **Candidates.** Picked the top 4 by seed-42 eval from attempt 3, ranked them by the 3-seed mean, and confirmed on 1001 / 2002. Attempt 2's model_4800 was checked too.
- **Time in the pipeline episode.** The episode is 600 steps including the carry (hand-off at step ~77). So in the pipeline the insertion policy has ≈ 520 steps, against 600 in training; the scripted insertion has the same limit. The RL policy releases at ~55 steps after hand-off, so the shorter episode is not what limits it.

## Why RL insertion is weaker, and what to try next

- The scripted bridge turns the gear upright by IK in 60 steps, so the scripted insertion always starts from a near-vertical gear. It then reaches 91–97 % for in-hand angles below 30°.
- The RL policy has to learn the turn, the alignment and the release from a sparse signal in 3,000 iterations. It learned to turn and to release, but not reliably to align before releasing. It releases at 55 steps; xy < 4 mm triggers release, then seating fails or the gear drops (44 drops among hand-offs vs 2 scripted).
- Seated fluctuated between 5 and 13 % for the last 1,000 iterations. More time alone may not close a 4× gap.
- Options:
  - (a) Hybrid: scripted IK turn, then RL for alignment and insertion. This is the old bridge + model_3200 setup, now with gear-axis inputs.
  - (b) Shape the release: penalise latch with tilt > 5° or xy > 2 mm, or raise the grace period.
  - (c) Curriculum: start from small in-hand angles and widen.
  - (d) Longer training with a std floor and no entropy bonus.

## Files

- Code (new, existing envs unchanged):
  - mdp/events.py `reset_held_from_states`;
  - mdp/actions.py `EpisodeStartRelativeJointPositionAction(Cfg)`;
  - mdp/rewards.py `place_gear_upright_progress`;
  - joint_pos_env_cfg.py `UR5ShelfRetrievalPlaceInsertFromHandoffLargeEnvCfg` + HANDOFF_* constants;
  - `__init__.py` registration.
- pipeline_shelf.py options (off by default): `RECORD_HANDOFF`, `BASE3AX`, `--after handoff`.
- experiments/insert_handoff/:
  - record.sh, merge.py, record/ (train.pt, test.pt, per-seed recordings and scripted results);
  - need_dq.py, init_ckpt.py;
  - eval_insert.py, monitor.py, cand_evals.sh;
  - run_pipe.sh, compare.py, compare_allrl_vs_scripted.md;
  - pipeline/ (scripted_s*, allrl_s* .pt/.out);
  - evals/ (attempt 3 and candidate evals), attempt1/, attempt2/ (logs, evals);
  - progress.log, progress_table.md, pids.txt.
- Checkpoints:
  - init: logs/.../2026-11-28_00-00-00_handoff_init, 2026-11-29_00-00-00_handoff_init2;
  - runs: 2026-11-28_23-30-11_insert_handoff (attempt 1), 2026-11-29_00-01-11_insert_handoff2 (attempt 2), 2026-11-29_03-07-07_insert_handoff3 (attempt 3, model_5800 selected).

Nothing committed.
