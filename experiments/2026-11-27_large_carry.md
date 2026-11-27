# Large-gear grasp + carry: diagnosis and RL fine-tune (11-26 → 11-27)

## Result

- **Large gear, full pipeline end to end** (grasp+carry policy → scripted bridge → scripted insertion, 256 envs):
  **1.6 % → 46.6 %** (model_5700, seeds 42 / 7 / 123: 47.7 / 50.8 / 41.4 %). The medium reference is 21.9 / 22.7 %.
  - Checkpoint: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_21-31-57_carryfix_large/model_5700.pt`
  - In-hand angle ≤ 15° at hand-off: 3 % → 48–51 % of hand-offs; reach (held within 3 cm of the peg): 23 % → 65–74 %;
    drops 34 % → 14–18 %.
- **Medium with the same fixes** (item 6): **21.9 % → 35.5 %** (model_4600 of `2026-11-27_01-35-39_carryfix_medium`, seeds 42 / 7 / 123:
  36.3 / 37.9 / 32.4 %). Here the gain is delivery (reach 50 → 64–67 %), not flatter grasps (≤ 15° share 20 → 14–16 %).
- Large stop reason: the **4 h limit** (iteration 6603). The user's stop rule (end to end < ~20 % and the ≤ 15° share not
  rising) never applied: end to end passed 20 % at iteration 4300 (~20 min in). Medium: 2 h budget (my choice).
- New envs only; nothing committed.

## 1. Where the fingers hit the gear (model_4123, 256 envs, seed 42)

Per step: gear / EE pose, finger joint, and the finger mesh point closest to the gear (`experiments/large_carry/diag/carry_diag.py`,
analysis `carry_diag_an.py`, output `diag_analysis.txt`). Close-up videos: `final_videos/large_carry_diag/grasp_closeup_{medium,large}_model4123_seed42.mp4`.

| | medium | large |
|---|---|---|
| gear tipped > 5° on the floor before the first grasp | 95.3 % | 96.5 % |
| first finger contact: step / body | step 6; inner finger (right 73 %, left 27 %) | step 5; inner finger (right 66 %, left 32 %) |
| contact point: radius / gear radius, height above root | 1.0 (rim), 17 mm | 0.9 (rim), 19 mm (gear spans 5–30 mm) |
| EE height above the gear root at contact | 38 mm | 40 mm |
| EE horizontal / vertical speed | 1.3 / ~0 m/s | 1.1 / ~0 m/s |
| finger joint (opening) | 0.4 (half closed) | 0.4 |
| tipped within 10 steps of the first touch | 84 % | 93 % |

The policy sweeps the EE sideways at ~1.2 m/s about 4 cm above the gear with half-closed fingers; an inner finger hits the
gear rim at mid-height and stands it up. This is the medium policy's grasp strategy too (the "91 % tipped" in the previous
report used a 45° threshold; at 5° it is ~96 % for both gears). The medium gear ends up held at ~40° on average, the large one
at ~80°.

## 2. When the in-hand angle grows (model_4123)

In-hand angle = gear axis vs gripper approach axis (0 = flat). Median at events (envs that reach them):

| event | medium | large |
|---|---|---|
| grasp (start of the first hold) | 34° | 58° |
| lift done (gear z > 0.35) | 37° | 75° |
| exit shelf 1 (x < 0.5) | 43° | 81° |
| turned (azimuth > 60°) | 40° | 83° |
| hand-off (≤ 3 cm) | 37° | 87° |

Changes per segment (median, share with |change| > 10°): grasp → lift: medium +0° (33 %), **large +9° (64 %)**; lift →
exit: +0° (29 % / 36 %); turn: 0° (2 % / 10 %); deceleration (last 30 steps before hand-off, EE 1.6–2.2 → 0.2–0.4 m/s):
0°. **The angle is set at the grasp and the lift; turning and deceleration do not change it.**

## 3. Changes (new envs, fine-tune with --resume)

Envs: `Isaac-ShelfRetrieval-Place-CarryFix-V0` (medium) and `Isaac-ShelfRetrieval-Place-CarryFix-Large-V0` (large),
classes `UR5ShelfRetrievalPlaceCarryFix(Large)EnvCfg`. Base = exactly model_4123's training env (Place-CarryTilt-V0 with
SHELF_CARRY_HOLD=orig, SHELF_CARRY_TILT=none, written out; all reward params checked equal against its env.yaml).

| change | in? | why |
|---|---|---|
| gear-orientation observation (gear z axis in the robot frame, 3 values, last) | **yes** | the policy had no orientation input at all; it cannot see that the gear tipped or how it sits in the hand |
| in-hand angle cost over the whole carry: −2.5 × angle/90 per step while held and lifted | **yes** | the target quantity. Additive and position-independent (not a factor on the near-peg terms like the 11-25 "inhand60" run, which created a hover trap). −2.5: an 80° grasp costs −2.2/step, less than grasp_hold +3 inside shelf 1, so holding stays positive |
| pre-grasp approach shaping: −5 × (EE horizontal speed − 0.3 m/s) within 6 cm of a gear still on the floor and not held | **yes** | the diagnosed mechanism (1.2 m/s sweep into the rim) |
| tip penalty or termination before the grasp | **no** | tipping precedes ~96 % of all grasps, including the medium grasps that end flat enough; a termination would end almost every episode, a penalty would punish the only grasp strategy rather than its outcome |
| grasp check finger lower bound 0.25 (large env only) | yes | as the other large envs; the large gear is held at 0.27–0.60 |

- Checkpoint: model_4123's first layer widened 41 → 44 inputs (actor and critic, zero weights for the new inputs, Adam
  moments widened with zeros; same actions, max diff 5e-7) → `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_00-00-00_carryfix_init/model_4123.pt`
  (`experiments/large_carry/diag/widen_ckpt.py`). The starting checkpoint gives the same pipeline result as before on the new
  envs (medium 21.9 %, large 1.6 %).
- Training: `train.py --task <CarryFix(-Large)-V0> --num_envs 256 --seed 42 --resume --load_run 2026-11-26_00-00-00_carryfix_init
  --checkpoint model_4123.pt env.rewards.action_rate.weight=-0.005 agent.save_interval=25` (= model_4123's settings), nohup.
- Code: `mdp/observations.py` (`object_axis_in_robot_root_frame`), `mdp/rewards.py` (`place_inhand_angle_held`,
  `place_approach_speed`), `config/ur5/joint_pos_env_cfg.py` (two classes at the end), `config/ur5/__init__.py` (two ids).
  Existing envs unchanged (only new functions / classes).

## 4. Large run, every 100 iterations (full pipeline, seed 42, 256 envs)

| it | grasp | reach ≤ 3 cm | ≤ 15° of hand-offs | in-hand p50 | **seated end to end** | drop |
|---|---|---|---|---|---|---|
| 4123 (start) | 85.5 | 23.4 | 3.4 | 87° | **1.6** | 34.0 |
| 4200 | 84.0 | 35.5 | 6.9 | 87° | 5.9 | 35.2 |
| 4300 | 85.5 | 43.0 | 33.3 | 32° | 23.8 | 21.1 |
| 4400 | 83.6 | 28.5 | 19.5 | 32° | 16.8 | 32.8 |
| 4500 | 81.6 | 57.0 | 46.1 | 19° | 36.3 | 23.8 |
| 4600 | 81.2 | 57.4 | 58.5 | 9° | 41.0 | 24.6 |
| 4700 | 79.3 | 50.8 | 55.6 | 13° | 37.1 | 27.0 |
| 4800 | 76.6 | 60.5 | 33.5 | 32° | 32.8 | 25.0 |
| 4900 | 93.4 | 66.8 | 32.8 | 28° | 37.9 | 16.8 |
| 5000 | 91.0 | 55.1 | 15.5 | 46° | 18.8 | 19.1 |
| 5100 | 93.0 | 64.8 | 26.2 | 36° | 30.5 | 14.8 |
| 5200 | 88.3 | 52.3 | 21.9 | 42° | 25.0 | 20.7 |
| 5300 | 93.0 | 64.5 | 32.0 | 27° | 38.7 | 13.7 |
| 5400 | 89.8 | 67.2 | 40.2 | 24° | **50.0** | 12.9 |
| 5500 | 92.6 | 64.5 | 30.7 | 29° | 43.0 | 16.4 |
| 5600 | 91.0 | 58.6 | 39.5 | 23° | 32.0 | 18.0 |
| 5700 | 94.1 | 69.9 | 50.8 | 14° | **47.7** | 17.6 |
| 5800 | 89.5 | 46.1 | 37.8 | 32° | 29.7 | 21.1 |
| 5900 | 94.5 | 72.7 | 36.0 | 23° | 43.8 | 16.0 |
| 6000 | 92.2 | 47.3 | 27.6 | 39° | 23.8 | 15.6 |
| 6100 | 94.5 | 37.9 | 39.8 | 25° | 21.9 | 16.8 |
| 6200 | 92.2 | 23.4 | 8.2 | 47° | 7.0 | 23.0 |
| 6300 | 92.2 | 37.5 | 15.3 | 44° | 10.2 | 14.5 |
| 6400 | 91.4 | 53.1 | 47.1 | 18° | 33.6 | 21.9 |
| 6500 | 93.4 | 64.5 | 42.4 | 23° | 35.9 | 16.4 |
| 6600 | 89.8 | 45.3 | 34.5 | 39° | 23.0 | 16.0 |
| 6650 (last) | 93.0 | 60.2 | 42.9 | 23° | 36.3 | 16.4 |

Eval blowups 0–1.2 %; training blowup never near the 2 % stop. Strong checkpoint-to-checkpoint swings (7–50 %), as in the
earlier runs.

Candidate selection (seeds 42 / 7 / 123, seated end to end): 4500 36.3 / 41.4 / 39.5 (39.1) · 4600 41.0 / 45.3 / 43.0 (43.1) ·
4700 37.1 / 44.5 / 48.0 (43.2) · 4900 37.9 / 39.5 / 43.8 (40.4) · 5300 38.7 / 36.7 / 37.5 (37.6) · 5400 50.0 / 42.6 / 44.9 (45.8) ·
**5700 47.7 / 50.8 / 41.4 (46.6)** → model_5700 (also the highest ≤ 15° share among the top two: 45–51 % vs 34–40 %).

What changed in the grasp (same diagnosis on model_5700, `diag/diag_analysis_model5700.txt`): tipped before the grasp 96.5 → 82.8 %;
the EE comes in lower (33 vs 40 mm above the gear root) with the fingers wide open (0.2 vs 0.4), so the first contact is lower
on the gear (12 vs 19 mm, the tooth ring); in-hand angle at the grasp 58° → 21° (median), at hand-off 87° → 17°. The angle
still forms at grasp/lift and stays flat through the turn and the deceleration. **The approach-speed term did not slow the
approach** (horizontal speed at the first touch 1.1 → 1.9 m/s); the gain came from the lower, wider approach, which the
in-hand cost and the new orientation input drive. The speed term could be dropped in a follow-up.

Video: `final_videos/large_carry_diag/pipeline_large_carryfix_model5700_bridge_scriptedInsert_seed42.mp4` (4 envs, 12 s, same
camera as the 11-26 pipeline videos): 1/4 seated end to end, 1 more handed off, 2 dropped. A 4-env clip on seed 7 had 0/4
and was not kept.

## 5. Medium with the same fixes (2 h, iterations 4123 → 5407)

Seated end to end per 100 it (seed 42): start 21.9 · 4200 32.4 · 4300 36.7 · 4400 25.4 · 4500 30.9 · **4600 36.3** · 4700 33.2 ·
4800 8.2 · 4900 32.0 · 5000 31.2 · 5100 30.1 · 5200 26.6 · 5300 34.8 · 5400 31.6 · 5475 34.4. Reach 50 → 55–67 %; ≤ 15° share
20.5 → 13–31 % (no clear rise). 3 seeds: 4300 36.7 / 27.7 / 30.9 (31.8) · **4600 36.3 / 37.9 / 32.4 (35.5)**.
So the same changes also lift medium (21.9 → ~35 %), mainly through more deliveries.

## Judgement calls (made without asking)

- Included: orientation observation, in-hand cost, approach-speed cost; not included: tip penalty / termination (why: table above).
- Cost weights picked so that holding a badly angled gear never becomes net negative inside shelf 1 (avoid "do not grasp").
- Large grasp check lower bound 0.25 (as the other large envs).
- Evaluation = the existing pipeline logic (scratchpad `pipeline_gear.py`, a test copy of `scripts/pipeline/full_pipeline.py`
  with the task selectable) so every number is the end-to-end rate the user asked about; the copy is in `experiments/large_carry/diag/`.
- The medium run was started next to the large run first, but it doubled the large iteration time (4 → 8 s), so I stopped it after
  ~20 iterations (run folder renamed `*_carryfix_medium_aborted`) and ran it after the large run with a 2 h budget.
- Final large model chosen by the 3-seed mean among the 7 best seed-42 checkpoints.

## Files

- `experiments/large_carry/`: `monitor.py`, `progress.log`, `train_console.log`, `smoke10.log`, `evals/`, `cand/`, `diag/`
  (diagnosis scripts and outputs, `widen_ckpt.py`, `cfg_check_carryfix.py`, `pipeline_gear.py`), `pids.txt`.
- `experiments/medium_carry/`: same layout (monitor = the large one with arguments).
- `final_videos/large_carry_diag/`: grasp close-ups (medium, large, model_4123) and the model_5700 full-pipeline clip.
- .log / .out files are not for commit. Nothing committed.
