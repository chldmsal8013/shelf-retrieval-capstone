# CarryFix2-Large: large gear grasp fine-tune with wall / approach / ceiling shaping (11-28)

Files: `carryfix2_large/`
- `monitor.py`: eval every 100 iterations, plus the stop rules.
- `progress.log`: one line per eval.
- `run_seeds.sh`: seeds 7 and 123 for the candidates.
- `summarize.py` → `summary.md`: every eval, plus 3-seed means.
- `evals/`: `.pt` and `.out` for each eval.
- `train_console.log`.

Run: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_10-09-59_carryfix2_large/`. Final model: **`model_8200.pt`**.

## Result

**model_8200 seats 51.7 % end to end (mean of 3 seeds),** compared with:
- 46.6 % for the scripted pipeline (carry model_5700 + scripted insertion, `2026-11-27_large_rl_insert.md`);
- 44.8 % for model_5700 re-evaluated in this setup.

The gain is modest, and the wall-push target was mostly not met.

| 3-seed mean (42 / 7 / 123) | model_5700 (start) | **model_8200 (final)** | model_6400 | model_8300 | model_8100 |
|---|---|---|---|---|---|
| grasp | 95.3 | 94.8 | 93.2 | 92.1 | 94.1 |
| lifted grasp | 93.4 | 93.2 | 90.9 | 89.7 | 92.2 |
| hand-off | 72.0 | 71.5 | 65.1 | 63.8 | 66.3 |
| hand-off ≤ 15° (of hand-offs) | 45.7 | 40.0 | 38.8 | 27.7 | 31.2 |
| reach (held within 3 cm of the axle) | 71.5 | 70.6 | 64.1 | 62.1 | 65.5 |
| **seated end to end** | **44.8** | **51.7** | 46.9 | 46.5 | 41.0 |
| drop | 15.8 | 13.5 | 18.0 | 16.1 | 14.2 |
| blowup | 0.0 | 0.1 | 0.0 | 1.2 | 0.4 |
| wall push (% of lifted grasps) | 80.8 | 77.1 | **56.8** | 71.6 | 82.2 |
| in-hand angle at grasp, p50 (°) | 28.4 | **21.6** | 26.5 | 20.6 | 21.9 |
| in-hand angle at grasp ≤ 15° | 36.8 | 29.5 | 29.9 | 24.5 | 29.7 |

Per seed, model_8200 vs model_5700:
- 53.5 / 50.8 / 50.8 % against 42.6 / 45.7 / 46.1 %.
- Seed 42 was used to pick the candidates, so it is biased upward. **On seeds 7 and 123 alone: 50.8 vs 45.9 %.**

**Uncertainty.** That difference is about 5 points on 512 episodes. The standard error is about 3 points, so the gain is likely but not certain. The same checkpoint and seed also varies by about 1.5 points between runs (model_5700 at seed 42 gave 44.1 % in the shelf diagnosis and 42.6 % here).

What changed and what did not:
- **Wall push barely moved** (81 → 77 %).
  - model_6400 did cut it to 57 %, but without a seated gain (46.9 %).
  - Later checkpoints went back to 70–87 %.
- **The in-hand angle at the grasp improved** (median 28° → 22°).
- **The ≤ 15° hand-off share fell** (46 → 40 %), yet more of the gears were seated. More hand-offs now land at 15–30°, which the scripted insertion still handles, and fewer at the large angles.
- **Drop fell** a little (15.8 → 13.5 %).
- **Ceiling lip contact was already rare** (training term about 0.001 per episode) and stayed so.

## Seed-42 progress (every 100 iterations)

The seed-42 seated number swings widely between checkpoints (2–54 %) while grasp stays at 85–97 %. The variation is in the carry / hand-off (hand-off 9–73 %), not in the grasp. One seed per checkpoint is therefore a noisy guide, which is why the 3-seed check was needed.

| it | grasp | hand-off | ≤15° of hand-offs | seated | drop | wall push | grasp tilt p50 |
|---|---|---|---|---|---|---|---|
| 5700 (start) | 95.3 | 68.0 | 43.1 | 42.6 | 18.0 | 83.2 | 32.1 |
| 5800 | 96.9 | 64.8 | 25.9 | 25.0 | 14.5 | 96.7 | 35.5 |
| 5900 | 90.2 | 59.8 | 49.7 | 39.8 | 20.3 | 74.6 | 29.0 |
| 6000 | 92.2 | 19.5 | 8.0 | 8.6 | 19.1 | 84.1 | 33.1 |
| 6100 | 94.1 | 23.4 | 20.0 | 10.9 | 16.8 | 74.6 | 26.8 |
| 6200 | 89.8 | 12.9 | 3.0 | 1.6 | 21.1 | 84.6 | 31.9 |
| 6300 | 87.5 | 8.6 | 4.5 | 1.6 | 23.0 | 65.0 | 24.0 |
| 6400 | 91.0 | 66.4 | 34.7 | 46.1 | 17.2 | 60.4 | 26.5 |
| 6500 | 93.4 | 38.7 | 30.3 | 20.3 | 19.5 | 72.7 | 25.7 |
| 6600 | 94.9 | 38.3 | 15.3 | 16.0 | 19.5 | 73.3 | 27.5 |
| 6700 | 92.6 | 39.5 | 38.6 | 25.4 | 19.5 | 52.3 | 20.2 |
| 6800 | 89.5 | 54.7 | 27.1 | 33.6 | 21.1 | 81.6 | 37.3 |
| 6900 | 92.2 | 50.8 | 26.9 | 32.8 | 19.1 | 74.9 | 30.6 |
| 7000 | 84.8 | 38.7 | 40.4 | 28.9 | 22.7 | 72.9 | 25.1 |
| 7100 | 93.4 | 47.3 | 45.5 | 33.6 | 15.2 | 52.8 | 20.0 |
| 7200 | 89.8 | 32.4 | 26.5 | 19.9 | 18.8 | 59.8 | 20.6 |
| 7300 | 94.5 | 53.5 | 30.7 | 32.8 | 17.2 | 73.3 | 33.9 |
| 7400 | 92.6 | 63.3 | 36.4 | 41.8 | 18.0 | 53.7 | 19.1 |
| 7500 | 92.6 | 44.9 | 58.3 | 30.9 | 21.1 | 70.6 | 18.5 |
| 7600 | 93.0 | 48.4 | 47.6 | 35.5 | 16.0 | 70.2 | 17.9 |
| 7700 | 94.5 | 24.2 | 29.0 | 13.7 | 14.5 | 86.5 | 22.9 |
| 7800 | 95.7 | 11.3 | 6.9 | 3.1 | 14.1 | 76.2 | 20.4 |
| 7900 | 94.5 | 22.7 | 29.3 | 11.3 | 19.1 | 87.6 | 29.0 |
| 8000 | 93.0 | 29.7 | 26.3 | 13.7 | 15.2 | 81.6 | 20.5 |
| 8100 | 94.1 | 69.5 | 33.7 | 43.4 | 12.5 | 82.3 | 21.4 |
| **8200** | 96.5 | 70.7 | 43.1 | **53.5** | 14.8 | 76.9 | 20.3 |
| 8300 | 91.8 | 63.7 | 31.9 | 45.7 | 16.4 | 73.6 | 20.3 |
| 8400 | 93.0 | 72.7 | 26.3 | 40.6 | 19.1 | 87.3 | 33.2 |
| 8450 (last save) | 90.6 | 62.5 | 19.4 | 39.8 | 19.9 | 79.3 | 28.1 |

**Stop:** the 4 h wall-clock limit, at iteration 8401 (2,700 iterations).
- No NaN or inf.
- The training blowup rate peaked at 1.95 % on single iterations and averaged 0.1–0.6 % per 300 iterations, under the 2 % stop rule.
- Training mean reward rose 216 → 260, and the policy action std rose 0.94 → 1.08.

## Environment: `Isaac-ShelfRetrieval-Place-CarryFix2-Large-V0`

This is `Place-CarryFix-Large-V0` plus three reward terms. The observation (44) and action spaces are unchanged, so model_5700 loads as is. Existing envs are untouched.

| term | function (`mdp/rewards.py`) | weight | what it measures |
|---|---|---|---|
| `gear_wall` | `place_gear_wall_contact` | −2.0 | 0..1: how far the gear disc (r = 31 mm) reaches into the last 5 mm before a shelf-1 side wall (y = ±0.405) or the back wall (x = 0.95) |
| `vertical_approach` | `place_vertical_approach` | +1.0 | \|cos\| of the gripper axis vs vertical, while the gripper is within 8 cm above a floor gear that isn't held |
| `ceiling_lip` | `place_ceiling_lip_contact` | −3.0 | 0..1: how high the wrist / knuckles / inner fingers or the gear come into the 6 cm under the shelf-1 ceiling at the front lip |

The wall-push and grasp-tilt metrics are computed from the shelf-contact monitor in `shelf_diag/pipeline_shelf.py`:
- **Wall push:** the gear touched a shelf-1 side or back wall before the lifted grasp started, as a share of lifted grasps.
- **Grasp tilt:** the gear's in-hand angle at the start of the lifted grasp.

**Reset fix not used.** The `refresh_contacts` option from the reset check (`2026-11-28_reset_check.md`) was **not** turned on. That check found the carry-over only in envs that start with the gear held. CarryFix envs start with the gripper open and the gear on the floor 11–14 cm away, and showed 0 affected starts. Turning it on would also have no effect here: it hooks `reset_held_at_pose`, which this env doesn't use.

## Why the wall push did not drop

- **The shaping terms are small next to the existing reward.** Per episode the training log shows the wall cost at −0.15 to −0.21 and the approach bonus at about 0.05, against a mean reward of about 230.
  - The policy can lose a wall push's cost by a few steps of better carry reward.
  - PPO's normalised advantages give the term little weight.
- **Pushing the gear against a wall is probably a useful grasp strategy for this policy.** The wall steadies the gear while the fingers close. A small cost moves it a little (6400: 57 %) but doesn't stay.
- **Next options** (not run):
  - raise the wall weight about 10× (−20), or make it a termination with a penalty;
  - or add a pre-grasp scripted / IK top-down approach, since the shelf diagnosis showed a vertical IK grasp holds 256 of 256 gears at 0.4–2°.

## Choices I made

- **Weights:** wall −2, vertical +1, lip −3. Chosen so that no single term outweighs the grasp-hold reward (3 per step). In hindsight the wall term is too weak (see above).
- **Monitor eval:** the full pipeline (carry policy → bridge → scripted insertion) with the shelf-contact monitor, seed 42, every 100 iterations. Seeds 7 and 123 only for the candidates: the 4 best seed-42 checkpoints (8200, 8300, 6400, 8100) plus model_5700 for a same-setup baseline.
- **Final pick:** the highest 3-seed mean seated. model_6400 has the lowest wall push but 5 points less seated, so I did not pick it.
- **The 46.6 % reference** is from the earlier scripted-pipeline evaluation of model_5700. In this setup the same model gives 44.8 %, so the shelf monitor doesn't change the outcome much.
- **Checkpoints:** saved every 50 iterations; only multiples of 100, plus the last save, were evaluated.
- **GPU:** the cuRobo planning check ran alongside training (under 2 GB, a few minutes). The seed evals ran 3 at a time after training stopped.
