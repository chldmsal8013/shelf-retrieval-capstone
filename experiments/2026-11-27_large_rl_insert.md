# Large full pipeline with RL insertion (model_3200) instead of scripted insertion (11-27)

## Result

Large carry model_5700 → bridge (unchanged) → **RL insertion** Large-3Axle model_3200, 256 envs, 12 s:

| seed | handed off | ≤ 15° at hand-off | seated, RL insertion | seated, scripted insertion (`2026-11-27_large_carry.md`) |
|---|---|---|---|---|
| 42 | 69.5 % | 50.0 % | **5.1 %** (rerun with per-env output: 6.6 %) | 47.7 % (rerun today: 51.2 %) |
| 7 | 73.8 % | 48.7 % | **5.9 %** | 50.8 % |
| 123 | 71.1 % | 45.1 % | **3.9 %** | 41.4 % |
| mean | | | **5.0 %** | **46.6 %** |

**RL insertion is ~9× worse here. Keep the scripted insertion for the large pipeline.** Both columns share the grasp,
carry and hand-off; they differ only after the bridge.

## Why (seed 42, per env, `per_env_analysis.txt`)

| in-hand angle at bridge end | n | RL: seated / released / end tilt p50 | scripted: seated / end tilt p50 |
|---|---|---|---|
| 0–5° | 42 / 32 | 2.4 % / 2.4 % / 20° (end z 0.356) | 96.9 % / 0.0° |
| 5–10° | 30 / 38 | 30.0 % / 3.3 % / 13° | 97.4 % / 0.0° |
| 10–15° | 21 / 18 | 19.0 % / 9.5 % / 24° | 88.9 % / 0.0° |
| 15–30° | 20 / 26 | 5.0 % / 0 % / 49° | 88.5 % / 0.0° |
| 30–90° | 71 / 67 | 2.8 % / 2.8 % / 35° | 35.8 % / 0.3° |

- At the end of the bridge the gear is vertical (tilt p50 0.5°) and within ~4 mm of the peg, the same state the scripted
  insertion seats 97 % from. model_3200 then **tilts the gear** (end tilt 13–49°) and stays above the release band. The auto
  release needs tilt < 10°, so only 6 of 184 hand-offs were released. Most of the "seated" cases are gears pushed onto the
  axle while still held.
- Even the flattest group (0–5°) fails, so the in-hand angle is not the cause. The cause is the frame shift. model_3200 was
  trained over the large axle of the 3-axle base (x −55.5 mm), from its own start poses with a flat, centred grasp. The
  pipeline peg is at x 0, and the bridge ends with the gripper tilted by the in-hand angle. Re-expressing the policy's joint
  frame by the bridge offset dq takes it outside the states it was trained on. The same happened to medium model_325 behind
  the reorienting bridge on 11-25 (notes section 94: the 0–15° group dropped from 22 to 6 seated).
- Adapter used (pipeline `INS=large3ax`): joint_pos re-referenced to the large-3-axle default pose + dq; arm target =
  large-3-axle arm offset + dq + 0.1 × raw; gear-position and target-position observations shifted by −55.5 mm in x (the
  training axle); peg-offset observation relative to the pipeline peg; release = low-start auto rule (grace 18, xy < 4 mm,
  z 0.326–0.340, tilt < 10°, open at once as in the large env).

What would make RL insertion usable (not done): fine-tune model_3200 from bridge-end states (pipeline-style starts:
gripper tilted by the in-hand angle, peg at x 0), or train the insertion with the in-hand angle in its start distribution.
At 46.6 % the scripted insertion seats 72 % of hand-offs. The remaining loss is mostly hand-offs with an in-hand angle above 30°,
which RL insertion would also have to handle.

## Files

`experiments/large_rl_insert/`: `run.sh` (all runs), `pipeline_gear.py` (copy used; `INS=large3ax` adapter, `--after policy`),
`eval_5700_rl3200_s{42,7,123}.out`, per-env runs `eval_5700_{rl3200,scripted}_s42_out.out` + `per_env_s42_{rl,scripted}.pt`,
`per_env_analysis.txt`. GPU was shared with the small-gear training during these runs (results vary ±3 points between runs
of the same seed, e.g. scripted seed 42: 47.7 % → 51.2 %).
