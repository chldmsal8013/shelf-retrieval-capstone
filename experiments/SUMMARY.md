# Shelf retrieval (UR5 + Robotiq 2F-85, gear grasp): experiment timeline

Task: `Isaac-ShelfRetrieval-Pregrasp-V2-UR5-v0` (rsl_rl PPO). Runs live in `logs/rsl_rl/shelf_retrieval_ur5/`.

**Stage 1 (gear on the shelf floor) final result: `2026-11-09_21-01-38_ft_smooth_ema05/model_3725.pt` (task `Isaac-ShelfRetrieval-Pregrasp-V2-Smooth-UR5-v0`): 10-step sustained grasp 91.6% pooled (91.1 / 91.9, 2057 episodes), up from 87.9% (model_3625), with smoother arm motion.** It is model_3625 fine-tuned 300 iterations with an EMA low-pass filter on the arm joint targets (alpha 0.5) and an action-acceleration penalty (-0.005); see the smoothness section below.
Previous final (before the smoothness fine-tune): `2026-11-01_19-59-17_ft_thick_blowguard_actrate5e-3/model_3625.pt`: 87.9%, 0 physics blow-ups in 512 episodes.
Video (model_3625): `/tmp/grasp_FINAL_model3625_87.9pct.mp4` (copy of that run's `videos/play/rl-video-step-0.mp4`).

How the last two gains differ:

| Step | Policy | Environment | Sustained |
|---|---|---|---|
| **72.1% → 83.5%** | **same policy (model_3249), no retraining** | **shelf walls/floor 2 cm → 8 cm** | environment fix only |
| **83.5% → 87.9%** | **fine-tuned 3249 → 3625 (retraining)** | thick walls + robot_blowup termination | includes retraining |
| **87.9% → 91.6%** | **fine-tuned 3625 → 3725 (retraining)** | + EMA filter on arm targets (alpha 0.5) + action-acceleration penalty | includes retraining |

The thin-wall numbers (≤ 72.1%) and the thick-wall numbers (≥ 83.5%) come from different environments.
Under the final code (with robot_blowup), model_3249 measures 83.1%, so the fine-tune gain is +4.8pp (z 4.4).

## Stage 1 smoothness fine-tune (11-10, professor feedback "smoother motion")

Record: `2026-11-04_place_reward_draft.txt` section 34. Code: `mdp/actions.py` (`EMAJointPositionAction`: arm joint target = 0.5 · new + 0.5 · previous, about 20 ms lag, first step of each episode unfiltered) and `rewards.action_accel_l2` (|a_t − 2a_{t−1} + a_{t−2}|², arm dims). The base tasks are unchanged; the filter and penalty live only in the Smooth task.

- Filter at eval time only on model_3625 (no retraining): smoother, but sustained grasp fell 87.9% → 82.2%.
- Fine-tune with the filter in the loop: run `2026-11-09_21-01-38_ft_smooth_ema05`, 300 iterations from model_3625, 256 envs, action_rate −0.005. Training log: 0 blow-ups, no NaN/inf. Seed 42 sweep 84.6–91.7%; best **model_3725 91.6% pooled** (momentary 98.6%). Blow-up envs were not counted separately in the eval of model_3725.

| Metric (arm joints, dt 0.02) | model_3625 (no filter) | model_3725 |
|---|---|---|
| joint acceleration rms while holding | 48 rad/s² | 35 |
| velocity reversals while holding, per joint | 4.4 /s | 2.6 |
| oscillating share of joint velocity while holding | 0.59 | 0.46 |
| EE jerk rms while holding | 1192 m/s³ | 954 |
| joint acceleration rms / reversals while reaching | 105 rad/s² / 12.8 /s | 89 / 10.0 |

Reaching for the gear is still jittery (~10 reversals per second per joint).

## How to read the numbers

- **Sustained grasp** = the lifting reward fired for at least 10 consecutive steps in an episode (`scripts/rsl_rl/eval_grasp.py`).
  From 10-29 on, "fired" means the reward v2.1 grasp check. **Momentary** = the lifted grasp condition held for at least one step.
- Numbers before 10-29 used older eval definitions and an older shelf, so they are **not directly comparable** with later ones.
- From 10-30 on, every number comes from the same protocol: 256 envs, 600 episodes with seed 42 (about ±2pp),
  then 1200 episodes with seed 7 for the top checkpoints. "Pooled" = both seeds combined, 1800 episodes (about ±1pp).
- **Blow-up** = a physics explosion in an env (arm joint speed > 50 rad/s; joint values diverge).
  Training-side signal: share of PPO iterations with value loss > 1e3.

## Timeline

| # | Date | Change | Key result | Divergence / stability | Record |
|---|---|---|---|---|---|
| 0 | 09-27 | Reward v1 (Isaac Lab Lift: lifted + goal tracking) | lifting = 0 after 3000 iter | – | commit 661945e |
| 1 | 09-29 | **Reward v2**: lifting only while the gear is held, plus hold and lift-progress terms | Pregrasp lifting 11.97/15, first clear Pregrasp > Home | – | commit 04cdd59 |
| 2 | 10-07 | v2 + small pose randomization (x±1cm, y±2cm, yaw±10°) | 87% sustained (old eval) | – | commit b5cea5f |
| 3 | 10-08 | Wide pose range (x±3cm, y±10cm, yaw±15°) | 30.5% sustained, 35% momentary: failures are mostly in the approach | – | commit ffd2d7f |
| 4 | 10-28 | Shelf widened (height 0.40→0.65, width 0.55→0.83) | – | – | commit e3d66d4 |
| 5 | 10-29 | v2 analysis on model_999 (`2026-10-29_14-48-04`) | 95% momentary vs 69% sustained. v2 paid 34.5% of the lift reward on knocks/bounces | – | `2026-10-29_grasp_check_design.txt`, `eval_cand_model999*.txt` |
| 6 | 10-29 | **Reward v2.1**: grasp must persist (leaky 10-step streak), dist 0.10, no finger-speed check | Same model_999 under v2.1 eval: reward fired 78.5%, sustained 58.0%; reward paid on knocks 34.5% → 3.2% | – | `2026-10-29_grasp_check_design.txt`, `eval_v21_model999.txt`, commit aa86af3 |
| 7 | 10-29 | Hand chatter investigation | Main cause = arm action jitter from the policy (not convexHull contact). damping 0.2→1.0 halves finger chatter, no loss of grasp | – | `2026-10-29_gripper_jitter_investigation.txt` |
| 8 | 10-29 | **Gripper damping 0.2→1.0** + v2.1, 2000 iter from scratch (`2026-10-29_20-51-50`) | model_1999: 57.2% sustained | value-loss spikes 3% of iterations; 0/64 blow-ups | `2026-10-30_checkpoint_sweep.txt` |
| 9 | 10-29 | Action jitter analysis | Action_rate penalty was ~1/1800 of reward. Joint targets jumped ~1 rad per step | – | `2026-10-29_action_jitter_analysis.txt` (sec. 1-6) |
| 10 | 10-30 | First action_rate fine-tunes (-1e-2, -5e-3) | Failed: run by mistake with 4096 envs → PhysX contact buffer overflow, dropping 48-70% | 1e-2 run diverged (value loss 1e24) | `2026-10-29_action_jitter_analysis.txt` (sec. 7) |
| 11 | 10-30 | **action_rate -1e-4 → -5e-3**, 150 iter, 256 envs (`..._ft_actrate5e-3_n256`) | model_2148: ~60.5% pooled (62.3 / 59.6). Hold-phase action jitter 6.4 → 2.3 | spikes 25% | `2026-10-30_checkpoint_sweep.txt`, `sweep_ft/` |
| 12 | 10-30 | 1500 more iter (`..._ft_more_training`; action_rate reverted to -1e-4 by mistake) | **model_2850: 69.8% pooled** (69.7 / 69.9). "Later is worse" was eval noise; real drop only after ~3300 (3647: 62.3%) | spikes 42%, rising over time; 4/256 blow-ups at 2850; finger target sent below 0 | `2026-10-30_checkpoint_sweep.txt`, `sweep_ft/` |
| 13 | 10-31 | **Clip finger target to [0, 0.8]**, 400 iter from 2850, action_rate -5e-3 (`..._ft_clip_actrate5e-3`) | **model_3249: 72.1% pooled** (70.4 / 73.0). Clip alone drops 2850 to ~61% (weaker grip); fine-tune recovers | **0/512 blow-ups**, spikes 19%, finger below -0.05: 0.126% → 0.005% | `2026-10-31_gripper_clip_finetune.txt`, `sweep_clip/`, commit 65359a7 |
| 14 | 10-31 | Option B: clip [0, 3.0], same recipe (`..._ft_clip3_actrate5e-3`) | model_3249: 73.4% pooled (73.5 / 73.3), +1.3pp = within noise | 2/512 blow-ups, spikes 33%, finger below -0.05: ~0.085% → **rejected** | `2026-10-31_gripper_clip_finetune.txt` (Option B), `sweep_clip3/`, commit c23792a |
| 15 | 11-01 | Gap analysis of model_3249 (momentary 91% vs sustained 72%) | Gap = real slips during the fast carry to the +y wall, and the gear **tunneling through the 2 cm walls** (drop terminations 20%). pose_range and reset pose are fine | – | `2026-11-01_gap_analysis_model3249.txt`, `pose_range_3249/` |
| 16 | 11-01 | **Shelf floor/side/back walls 2 cm → 8 cm** (inner faces unchanged). **Same policy model_3249, no retraining** | **72.1% → 83.5%** pooled (82.7 / 83.9); drop terminations 20% → 7% | new jam: fingers wedged in the back corner, 1/256 blow-ups | `2026-11-01_thick_walls_finetune.txt` (sec. 1), `thick_walls/baseline/` |
| 17 | 11-01 | Fine-tune 3249 → 3649 on thick walls, no guard (`..._ft_thick_actrate5e-3`) | Crashed at 3332 (value loss inf → NaN); best checkpoint 3300 85.3%, not a clear win | **diverged**: corner jams blew up the physics during training | `2026-11-01_thick_walls_finetune.txt` (sec. 2-4), `thick_walls/sweep*/` |
| 18 | 11-01 | **robot_blowup termination** (arm > 50 rad/s or NaN/inf → reset) + joint_vel penalty 0 on that step; fine-tune 3249 → 3648 (`..._ft_thick_blowguard_actrate5e-3`) | **model_3625: 87.9% pooled** (88.2 / 87.8), vs 83.1% for model_3249 under the same code (+4.8pp). **Includes retraining** | no divergence, spikes 0.3%; 0/512 blow-ups at 3625 | `2026-11-01_thick_walls_finetune.txt` (retry section), `thick_walls/sweep_guard*/`, `thick_walls/blowcheck/`, commit ea5baa7 |

## Final comparison, thin walls (2 cm; same protocol, pooled seeds 42 + 7)

| Checkpoint | Gripper clip | Lifted | Momentary | Sustained (10 steps) | Blow-up envs |
|---|---|---|---|---|---|
| `2026-10-29_20-51-50/model_1999` (before fine-tune) | none | 86.0* | 84.7* | 57.2* | 0/64 |
| `..._ft_actrate5e-3_n256/model_2148` | none | ~85 | ~83.5 | ~60.5 | 0/64 |
| `..._ft_more_training/model_2850` | none | ~94.5 | ~93.7 | ~69.8 | 4/256 |
| **`..._ft_clip_actrate5e-3/model_3249`** | **[0, 0.8]** | ~92.8 | ~91.5 | **~72.1** | **0/512** |
| `..._ft_clip3_actrate5e-3/model_3249` | [0, 3.0] | ~94.5 | ~93.8 | ~73.4 | 2/512 |

\* seed 42 only (600 episodes).

## Final comparison, thick walls (8 cm; pooled seeds 42 + 7, ~2070 episodes)

| Checkpoint | Retrained on thick walls | Momentary | Sustained (10 steps) | Blow-up envs |
|---|---|---|---|---|
| `..._ft_clip_actrate5e-3/model_3249` (old code, no guard) | no | 95.6 | 83.5 ± 0.8 | 1/256 |
| `..._ft_clip_actrate5e-3/model_3249` (final code) | no | 95.4 | 83.1 ± 0.8 | 1/256 (reset by robot_blowup) |
| `..._ft_thick_blowguard_actrate5e-3/model_3600` | yes | 98.0 | 87.2 ± 0.7 | – |
| **`..._ft_thick_blowguard_actrate5e-3/model_3625`** | **yes** | 97.6 | **87.9 ± 0.7** | **0/256** |
| `..._ft_thick_blowguard_actrate5e-3/model_3648` | yes | 98.4 | 86.6 ± 0.7 | – |

## Lessons

- **Evaluate with enough episodes.** A 100-300 episode eval has ±3-5pp noise. "62.7% → 59.5%" looked like a regression, but at 600+ episodes the two checkpoints were identical.
- **Pass every changed setting on resume.** `--resume` reloads the code defaults, so `--num_envs 256` and `env.rewards.action_rate.weight=...` must be given every time. Missing them caused step 10 (4096 envs) and the reverted penalty in step 12. Check `params/env.yaml` after launch.
- **`--max_iterations` on resume means extra iterations.** The counter continues from the checkpoint, e.g. 1999 + 50 → 2049.
- **Save often and sweep.** The best checkpoint was rarely the last one; `save_interval=25` plus `sweep_*/run_sweep.sh` finds it.
- **Unclipped actions can break the physics.** Finger targets outside the joint range caused blow-ups, which then polluted PPO through value-loss spikes and a collapsed learning rate. The upper bound mattered too (option B).
- **Check the simulation before blaming the policy.** A third of the remaining gap was the gear tunneling through thin kinematic walls, not a policy problem (step 15-16).
- **An environment fix can open a new failure mode.** Thick walls removed tunneling but let the fingers wedge in a corner; training then needs a guard that resets exploded envs and keeps their reward out of PPO (step 17-18).
- **A grasp check must prove the object moves with the hand.** "Fingers half closed and the object close" was fine on the floor, but on the axle a pinch that never holds the gear passed it, and PPO farmed it both from scratch and from a good warm start (G1, G3). Requiring the gear to rise 5 mm closed it (G4). Test a new check with a hand-over pull: take over at the "grasped" moment, pull up, and see if the object comes along.
- **A shaping reward does not always help.** The GearBase centring reward looked like it was behind the G6 gain, but an ablation (G7) showed the noise cut alone did better (26.2% vs 23.1%), and the policy centred about as well without the reward. When two changes go in together, turn one off before giving it credit, and keep a shaping term only if the ablation shows it helps.
- **Check that a monitor is actually running before trusting it.** In G4 the live alarm and the mid-run evals never ran, so the run went 220 iterations past its peak (lifting fell from ~4150, the last checkpoint is 6.8%). Cause: the alarm looked up the run directory with `ls` before training had created it and looped on an empty path, and the eval loop called a helper script without execute permission (`Permission denied`), with both errors hidden by `2>/dev/null` / background output. Next time: start the monitor after the run directory exists, call helpers with `bash script.sh`, and confirm the monitor's first output before leaving it. In G7(a) the mid-run evals were again silently skipped
  (`(ck - 4349) % 50` never matched the multiple-of-25 checkpoint numbers); a correct first line is not enough, so also
  confirm the first eval actually ran.

## Stage 2: GearBase (gear seated on an axle), 11-02

Task: `Isaac-ShelfRetrieval-Pregrasp-GearBase-V0`: the same shelf and robot, but the gear sits on an axle of a
fixed gear base and must be pulled up off it (lift threshold 0.245 = gear bottom ~2 cm above the axle top).
Details: `2026-11-02_gearbase_v21_scratch.txt`, results in `gearbase/`.

**Final result: `2026-11-02_22-25-02_gearbase_noiseonly_ft3850/model_4349.pt`: lifted 53.1%, momentary 50.5%,
10-step sustained 26.2% ± 0.7** (seeds 42 + 7 + 13, 3607 episodes; 25.8 / 26.3 / 26.2 per seed).
Up from 19.6% (model_3850) and 10.0% (floor policy without GearBase training). Recipe: G4 grasp check + G6 lower
exploration noise; the G6 centring reward was removed after the G7 ablation showed it did not help.
Videos: `final_videos/gearbase_FINAL_noiseonly_model4349_26.2pct_seed39.mp4` (typical success: two re-grasps, pulls the
gear off at step 133 and holds it to the end), `final_videos/gearbase_ONESHOT_noiseonly_model4349_seed111.mp4` (one close,
pulled off at step 52). Earlier videos are kept next to them (`gearbase_*_model4349_*` = G6 with centring,
`gearbase_*_model3850_*`).

| # | Change | Result | Record |
|---|---|---|---|
| G1 | From scratch, all floor fixes (v2.1, damping 1.0, clip, robot_blowup, thick walls), 1500 iter | **0% sustained**: stable, but learned a **fake grip**. Fingers pinch/wedge the gear on the axle, which passes the grasp check and earns grasp_hold with no lift. Hand-over pull test: 0/32 lift. A scripted top-down grasp at EE z 0.215-0.235 lifts 12/12, so the physics is fine | `gearbase/eval_model1499_seed42.txt` |
| G2 | Floor policy model_3625 zero-shot | 10.2% sustained (pooled 10.0%) | `gearbase/eval_floor3625_zeroshot_seed42.txt` |
| G3 | Warm start from 3625, same grasp check (+ lift-progress rest height 0.195 → 0.200) | **fake grip returned within ~100 iter**: lift/hold 0.76 → 0.08, sustained 9.9% → 3.5%; stopped at ~3746. Nothing beat the untrained 10.2% | `gearbase/ft3625_sweep/` |
| G4 | **grasp_hold paid only while the gear is ≥ 5 mm above its axle rest height** (`object_grasped_and_raised`, GearBase only), warm start from 3625, 750 iter | exploit closed (grasp_hold stays low; fake-grip envs get 0.00). **model_3850: 19.6%**, about 2× the start. Training past ~4150 lowers lifting again; **model_4374 (last) 6.8%, not usable** | `gearbase/hold5mm_sweep/`, `hold5mm_seed7/`, `final_3850/`, commit 8037018 |
| G5 | Gap analysis of model_3850 (analysis only) | Approach is fine (0% never reach the gear). 54% of episodes never get the gear off the axle (it climbs 0.5-2 cm and slides out of the fingers), 25% lose it after. Scripted physics: extraction needs the grasp within ~1 cm of the axle and a pull within 15° of vertical; the policy is within 1 cm on only ~5% of attempts. Lift reference heights match the geometry (gear clears the axle at z ~0.220). More iterations of the same recipe made it worse | `2026-11-02_gearbase_gap_analysis.txt`, `gearbase/gap_3850/` |
| G6 | **Precision fine-tune** from 3850, 500 iter: centring reward tried (EE over the extraction sweet spot while low, weight 0.2) + **exploration noise cut** (std clamped ≤ 0.5, mean 0.834 → 0.467; entropy 0.005 → 0.001) | model_4349 (`..._precision_ft3850`): 23.1% pooled (+3.5pp). Both changes together, so the cause was unclear. **The G7 ablation showed the centring reward did not help (slightly worse), so it was removed** | `2026-11-02_gearbase_precision_finetune.txt`, `gearbase/precision/` |
| G7 | (a) G6 recipe for 500 more iter (4349 → 4848). (b) **Ablation**: G6 from 3850 with the centring reward off (noise cut only) | (a) plateau: best 4500 21.0%, 4750 20.3% pooled, both below 23.1%. (b) **noise only model_4349: 26.2%** pooled (25.8 / 26.3 / 26.2), vs 23.1% with centring at the same iteration (+3.1pp, SE ~1.0). The centring metric improved about as much without the reward (<1 cm ~7.5%). → **final**; centring term removed from the GearBase config. One training run per variant | same file, `gearbase/gearbase_precision_ft4349/`, `gearbase/gearbase_noiseonly_ft3850/` |

One-shot (recorded single-env episodes, `analysis/an14_oneshot_gearbase.py`; success = lifted and held to the end):
final (noise only) model_4349, 200 episodes: 3 one-shot, 25 successes after fumbling first, 71 lifted then dropped,
101 never lifted. G6 model_4349 (with centring), 200 episodes: 1 one-shot, 15 successes after fumbling first, 78 lifted then dropped, 106 never lifted.
model_3850, 80 episodes: 3 one-shot, 6 after fumbling, 30 dropped, 41 never lifted. One-shots are rare for all; these
small play samples are noisier than the eval numbers above. The floor classifier `an13` does not apply here: a gear
spinning on the axle moves its off-centre root by cm and reads as a knock.

## Stage 2b: why is the medium gear hard? Large vs medium, 11-03/04

Question (professor): would a large gear give a different result, and if so, why?
Record: `2026-11-03_gearbase_large_assets.txt`; results in `gearbase_large/` and `gearbase/gearbase_med*_ft3625/`; convergence runs in
`gearbase/gearbase_medmatch_ext4374/` and `gearbase_large/gearbase_largectr_ext4374/`.
Protocol for every row below: same recipe (warm start from floor policy model_3625, 750 iter, default PPO,
grasp_hold only once the gear is ≥ 5 mm off the axle = G4), 10-step sustained grasp, pooled seeds 42 + 7 + 13
(~3600 episodes, SE ~0.7 pp), best checkpoint of the run. **One training run per variant.**

| Row | Gear | Base | Gear origin | Mass | Finger lower bound | Best ckpt | Sustained | Lifted |
|---|---|---|---|---|---|---|---|---|
| M1 | medium | 3 axles | as is (+20.3 mm from centre) | 12 g | 0.30 | 3850 | 19.6 | 44.7 |
| M2 | medium | 3 axles | centred | 12 g | 0.30 | 4300 | 21.6 | 43.5 |
| M3 | medium | medium axle only | centred | 12 g | 0.30 | 4300 | 24.2 | 43.4 |
| M4 | medium | medium axle only | centred | 26 g | 0.25 | 4325 | **38.6** | 68.6 |
| L1 | large | large axle only | as is (−30.3 mm, on the rim) | 26 g | 0.25 | – | **0.0** | 0.0 |
| L2 | large | large axle only | centred | 26 g | 0.25 | 4374 | **82.7** | 88.7 |

(Medium final with the extra noise-cut stage, G7b: 26.2. Zero-shot model_3625: M1 10.2, M2 8.4, M3 2.0, L1 0.0, L2 0.2.)
Steps: origin M1→M2 **+2.0** | neighbouring axles M2→M3 **+2.6** | mass + finger bound M3→M4 **+14.4** |
gear size M4→L2 **+44.1** pp.

**Converged (M4 and L2 trained 300 more iter from model_4374, 1050 iter in total, same recipe):**

| Row | 750 iter (best) | 1050 iter: final | Pooled sustained | Lifted |
|---|---|---|---|---|
| M4 medium | 38.6 (4325) | **`2026-11-04_14-18-28_gearbase_medmatch_ext4374/model_4550.pt`** | **51.2 ± 0.8** (53.0 / 51.1 / 50.8) | 77.2 |
| L2 large | 82.7 (4374) | **`2026-11-04_14-51-26_gearbase_largectr_ext4374/model_4650.pt`** | **95.7 ± 0.3** (96.5 / 95.8 / 95.5) | 97.9 |

Both level off: M4 46-51% over 4550-4673, L2 94.6-95.7% over 4600-4673. Gap 44.5 pp (44.1 pp at 750 iter).

### Setup facts the reasoning depends on

- Factory gear USDs put each gear's origin on the **base origin**, not on the gear centre: large −30.25 mm,
  medium +20.25 mm, small +50.75 mm in x. The reaching reward and the observation use that origin.
- Gears: tip diameter large 62 mm, medium 42 mm, small 22 mm; hole 10 mm, thickness 25 mm. The 2F-85 opens to
  85 mm (±42.5 mm about the hand centre).
- The official Isaac Lab examples (direct/factory, deploy/gear_assembly) correct this offset in code with
  hard-coded per-gear offsets and start with the gear already in the hand. The USDs have no grasp frame. Here the
  offset was instead baked into the asset (`scripts/make_gear_centered.py`: the mesh is shifted so the origin is on
  the axis; z unchanged).

### Round 1: origin-offset hypothesis → right for large, small for medium → partly disproved

- **Why this hypothesis first:** the first large fine-tune (L1) gave 0%. Even the scripted centred grasp lifts the
  large gear, so physics and gripper width are not the limit. The converged policy pinches the gear's **back rim** at
  x ≈ 0.78, which is exactly the large gear's origin, 3 cm off its centre. Geometry says why: with the hand at the
  origin, the open gripper straddles the whole gear only if |offset| + radius < 42.5 mm. Large:
  30.3 + 31 = 61.3 mm (a finger lands on the gear). Medium: 20.3 + 21 = 41.3 mm (fits, 1 mm margin).
- **Test:** centre the origin. Large L1 → L2: **0 → 82.7%**. Confirmed for large.
- **Control on medium** (M1 → M2, the only change): **+2.0 pp**. Geometry predicted this: for medium the
  origin-targeted hand still straddles the gear.
- **Why narrow further:** the origin offset is decisive only when it pushes the grasp outside the gripper's reach.
  It does not explain why centred large (82.7) beats centred medium (21.6) by ~60 pp. So something else that differs
  between the two envs must explain the gap. The most visible difference was that **the large env had its
  neighbouring axles removed**. That had been done after a scripted test showed the open finger landing on the empty
  medium axle (large: 16/44 lifted on the 3-axle base vs 44/44 on the large-only base).

### Round 2: axle-interference hypothesis → also small for medium → partly disproved

- **Why this hypothesis:** the scripted grasp on the medium gear showed the same mechanism. On the 3-axle base it
  lifted 34/44; on a medium-only base, 44/44. On the 3-axle base the hand stops ~2 cm higher (EE z 0.254-0.259 vs
  0.236) because a finger rests on a neighbouring empty axle, so the gear is held only by its upper part. This matched
  the G5 gap analysis: in 54% of episodes the gear climbs 0.5-2 cm and slides out of the fingers. It looked like the
  main cause.
- **Test** (M2 → M3, base with only the medium axle, `scripts/make_gear_base_single_axle.py --keep medium`):
  **+2.6 pp** (24.2%). The pre-set criterion, "M3 clearly above the medium final 26.2 → axle interference is the core
  bottleneck", is **not met**. Origin + axles together give +4.6 pp (~5 SE): real, but moderate.
- **Why narrow further:** after rounds 1 and 2 the medium env (M3) and the large env (L2) differ in only three
  things: **gear size** (42 vs 62 mm), **mass** (12 vs 26 g), and the **grasp-check finger lower bound** (0.30 vs
  0.25; lowered for large because it is held at 0.261-0.266 rad). The base position also differs, but both gear
  centres sit at the same point. Size cannot be changed without changing the gear, but mass and the bound are just
  settings. So one run that copies them onto medium (M4) separates the question. If M4 ≈ L2, mass or the criterion
  was the cause. If a large gap remains, gear size is the cause.

### Round 3: size / mass / criterion hypothesis → mass + criterion +14.4 pp, size +44.1 pp

- **Test** (M3 → M4: medium-only base, centred, 26 g, finger bound 0.25; size is the only remaining difference to
  L2): **38.6 ± 0.8%** (seeds 38.3 / 39.7 / 38.1), lifted 68.6%.
- **Is the +14.4 pp just the looser success criterion?** No. The sustained metric uses the same grasp check, so a
  lower bound could in principle count more episodes as success. With the old fixed check (0.30-0.70, `v2sus` in
  the eval files): M3 24.8% → M4 39.6%. The criterion-free "lifted" also rises, 43.4 → 68.6%. Medium is held at
  ~0.45 rad, inside both ranges, so the gain is a change in behaviour. Mass and the bound were changed together, so
  their shares are not separated. The bound also changes the training reward (grasp_hold, lifting).
- **Gear size:** M4 → L2 **+44.1 pp** with everything else equal. This is the largest single factor.

### Answer to the professor's question

1. **Yes, the large gear is much easier: final 95.7% vs 51.2%** under identical conditions (converged, 1050 iter).
   **The gap stays at about 44 pp both at 750 iter (82.7 vs 38.6) and after convergence (95.7 vs 51.2): gear size is
   the largest factor.**
2. **But only once the asset's origin offset is fixed.** With the Factory USD as is, the large gear gives **0%**:
   the reaching reward aims the hand at the origin on the rim, where the 2F-85 cannot straddle the gear. A naive
   large-vs-medium comparison would conclude the opposite.
3. For medium, the setup choices add up to +19 pp at 750 iter (19.6 → 38.6): origin +2.0, neighbouring axles +2.6,
   mass + finger bound +14.4. Longer training then takes M4 to 51.2%.

Not shown: *why* size helps so much. Untested candidates: the policy's hand error (G5: median ~3 cm from the
extraction sweet spot) is smaller relative to a 62 mm gear; the large gear fills the open gripper (held at
0.26 rad), so closing on it leaves less room to tilt or slide. Caveats: one run per variant; M1-M3 were not
trained past 750 iter (their step sizes are 750-iter numbers); mass and finger bound are not separated; the
medium-only and large-only bases are edited assets, not Factory originals.

## Stage 3: Place task (gear from the shelf-1 floor onto a peg on shelf 2), 11-04 to 11-16

Task: `Isaac-ShelfRetrieval-Place-V0`. Peg at (0, 0.70) on the shelf-2 floor (top z 0.20); pre-insert point
P_pre = (0, 0.70, 0.245). Starts from the Stage-1 grasp policy (model_3625). Full record:
`2026-11-04_place_reward_draft.txt` (sections 1-59).

**Final (for the presentation): `2026-11-08_20-45-43_place_main12/model_3924.pt`**, deterministic rollouts,
256 envs × seeds 7 + 42 (512 episodes):

| Metric | model_3924 |
|---|---|
| gear held within 3 cm of the peg (xy) | **33.1%** (32.1 / 34.1) |
| within 4 mm (xy) | 3.5% |
| inserted on the peg | **0%** |
| gear dropped | 40.8% |
| physics blow-ups | **0 / 512** |
| corner strikes (share of exits from shelf 1) | 16% |
| held behind the robot base | 0 |

Note on "within 3 cm": xy only. In those episodes the gear hovers at z 0.60-0.65 above the peg, ~0.4 m above
P_pre (no episode got the held gear below z 0.35 near the peg). Lowering onto the peg is not learned yet.

Fixed so far:
- **Carrying the gear behind the robot:** hard action clips, shoulder_pan within ±120° of the reset pose and
  shoulder_lift ≥ -95° (the arm could tip back over the top). Held steps behind the base: 49% of drops → 0.
  Stage-1 floor grasp unaffected (88.3% pooled with the clips vs 87.9%).
- **Gripper driven through the shelf floor / to the ground** (blow-up cause in the main run): EE height penalty
  below z 0.20 (`ee_below_floor`, weight -30). Steps below the floor 4362 → 94 per 256 episodes. Tested by
  fine-tuning from model_3924 (run `2026-11-09_02-44-46_place_eefloor`); that run auto-stopped at the first
  check on a new blow-up type, and none of its checkpoints had 0 blow-ups on both seeds (best: model_4025,
  43.9% within 3 cm, 1/512 blow-ups), so model_3924 stays the result.

Still open:
- **Corner strikes (16%):** gears hit the front edge of the shelf-1 +y wall on the way out; exit y stays at
  0.41-0.49 under every shaping tried (exit waypoint, centring reward, wall-proximity cost, exit centre gate).
- **Two blow-up causes left:** (a) gear carried high (EE z ~0.85) under the front edge of the shelf-2 ceiling,
  gear slips and the closing gripper strikes the ceiling slab; (b) re-grasping a gear dropped on the shelf-2
  floor, the gripper catches the floor's front edge at z ~0.20.
- **Insertion is still 0%.** Diagnosed 11-12 to 11-16, next section.

### Why insertion is 0%: low-start diagnosis, 11-12 to 11-16 (notes sections 45-59)

Diagnostic task `Isaac-ShelfRetrieval-Place-LowStart-V0`: every episode starts with the gear already held just
above the peg (gear z 0.46-0.55, within 2 cm in xy), so only the last step (lower, align, release) is left. Current
geometry: peg axis (0, 0.62), seated gear root z 0.300, pre-insert point P_pre z 0.365. Three separate problems were
stacked on top of each other.

**1. Insertion was physically impossible with the original axle** (scripted closed-loop IK, no policy; 63 envs):

| Axle | Seated | Why |
|---|---|---|
| Factory medium axle (r 4.75 mm, 0.25 mm radial clearance) | 0-1/63 | needs < 0.25 mm alignment (a free gear dropped on it only goes on at 0 mm offset); the arm holds 1-3 mm |
| thinner (r 3.25 mm) + 5 mm cone tip | 6/63 | the 2F-85 fingertips reach 3.2 cm below the EE and hit the base plate before the gear reaches the axle |
| + 2 cm taller axle, open the gripper once the gear is ~8 mm on | 61/63 | gear engages before the fingers touch the plate |
| same, on the training config (+ `release_on_axle` reward) | **62/63** | |

Asset: `scripts/make_gear_base_chamfer_peg.py` → `assets/factory_gear_base_medium_chamfer.usd` (top 0.045; Place
and Place-LowStart only). PLACE_PRE moved up 2 cm with the axle.

**2. Every holding reward became a parking spot.** Each time holding stopped paying in one place, the policy held
the gear wherever it still paid (inserted 0 in every row):

| Change (section) | Where the gear ended up |
|---|---|
| fine-tune from model_3924 (48) | climbed back to z 0.66-0.74, tilt 56-103° |
| fresh policy, lifting reward off within 8 cm of the peg (49) | hovered 11-41 cm from the peg, still lifted |
| lifting paid only inside shelf 1, like grasp_hold (50) | carried back into shelf 1 within ~20 steps |
| no holding reward at all (51) | 97-100% dropped |
| grasp_hold 0.5 anywhere, original noise (52) | 99-100% dropped |
| from scratch, carry offset 0, drop penalty (53) | set down on the shelf-1 floor, still gripped |

**3. Key finding: action 0 meant "go back to shelf 1".** The arm action is a joint-position target relative to the
default joint pose (`use_default_offset`, scale 0.5), and that pose puts the EE at (0.75, 0, 0.30), inside shelf 1.
Holding still above the peg needed a large, steady action (~+1.5 rad of shoulder pan) that a policy almost never
samples, so every low-start run drifted back toward shelf 1 and the near-peg rewards were never seen. Fix (LowStart
only): default joint pose = a start pose above the peg. Result: drops ~100% → 0%, gear held within 8 cm of the peg in
58% of envs after 100 it (was 0), distance to the axle 9.2 → 1.7 cm by 300 it (sections 54-55).

**Then: a hover above the axle.** `descend` paid a flat base of 20/step within 2 cm of the axle at any height or tilt,
so the policy hovered at z 0.55 with the gripper tilted ~120°. Base now × height factor × tilt factor (LowStart only):
hover 0.55 → 0.41, tilt 122° → 78°, then stuck again (section 56). Offline per-term reward at the two poses (section
57): parked pose (z 0.41, 78°) 35.4/step, vertical at the same height 60.0, target (z 0.365, vertical) 70.7. No term
favours the tilted pose; it is a local optimum carried over from the earlier policy.

**Habit vs fresh start, same reward** (section 58, settled pose):

| Run | Gear z | To axle | Gripper tilt |
|---|---|---|---|
| continue the tilted policy (model_350) +200 it | 0.417 | 1.6 cm | 78° → 90° |
| from scratch, 300 it | 0.487 | 3.6 cm | 16° |
| from scratch, 600 it (section 59, model_598) | 0.384 | 2.7 mm (< 4 mm in 80%) | 13° |

The continued policy got more tilted; the fresh one learned a near-vertical approach and kept descending.

**Current state** (`2026-11-16_16-10-38_place_lowbase_scr600/model_598.pt`, seeds 7 + 42): 0% drops, 0 blow-ups,
gear centred within 4 mm of the axle in 80% of envs, gripper 13° from vertical, but held 1.9 cm above P_pre:
**insertion still 0**. model_500 of the same run did go down onto the axle (2 releases on it) but lost 10-13% of gears
pushed off-centre, and by model_598 it holds back above P_pre.

LowStart-only config (Place unchanged): default joint pose above the peg, lifting_object / grasp_lift_progress 0,
grasp_hold 0.5 (paid anywhere), carry_coarse outer_offset 0, drop penalty −1000, shaped descend base. LowStart
policies do not transfer to Place (the action offset differs).

## Next step (left open)

- **Place, insertion:** in LowStart, the last ~2 cm down and the release without the off-centre drops (e.g. a softer
  drop penalty, or reward for staying centred while lowering). Then bring the default-pose lesson back to the full
  Place task, where action 0 also returns the arm to shelf 1.
- **Place (model_3924):** add a penalty for the gripper near the front edges of the shelf-2 ceiling and floor
  (the two remaining blow-up causes), then continue training. After that: lowering onto the peg (the gear
  hovers ~0.4 m above it) and the shelf-1 corner strikes.

- **GearBase (closed at 26.2%):** the policy is still imprecise (median grasp ~3 cm from the extraction sweet spot,
  <1 cm on ~7.5% of attempts) and more iterations plateau (G7a). Further gains would need a different idea, e.g.
  observing the gear/axle position more precisely or a dedicated alignment phase.

- **Reduce slips during the carry (priority 2 in `2026-11-01_gap_analysis_model3249.txt`):** penalize EE speed/acceleration while grasped, or cap the lifting height. 76% of slips happen in the fast lift-and-swing to the +y wall.

## Reproduce

```bash
# eval one checkpoint (sustained grasp etc.; current code = thick walls + robot_blowup)
EVAL_EPISODES=600 python scripts/rsl_rl/eval_grasp.py --task Isaac-ShelfRetrieval-Pregrasp-V2-UR5-v0 --headless \
  --num_envs 256 --seed 42 --checkpoint <ckpt.pt> env.commands.object_pose.debug_vis=False
# sweep many checkpoints (OUTDIR / SEED / EPS / PAR / EXTRA env vars)
OUTDIR=experiments/sweep_x experiments/sweep_clip/run_sweep.sh <ckpt.pt>...
python experiments/sweep_clip/summarize.py experiments/sweep_x
# finger target / blow-up stats
ALOG=out.pt EVAL_EPISODES=600 python experiments/analysis/eval_actlog.py <same args as eval_grasp>
python experiments/analysis/an8_finger_target.py out.pt
# blow-up termination log (which envs/steps robot_blowup reset, reward on that step)
BLOG=b.pt GLOG=g.pt EVAL_EPISODES=512 python experiments/analysis/eval_blowcheck.py <same args as eval_grasp>
# training stability (value-loss spikes, lr floor) from tensorboard
python experiments/thick_walls/train_stability.py logs/rsl_rl/shelf_retrieval_ur5/<run>
```
