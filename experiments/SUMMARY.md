# Shelf retrieval (UR5 + Robotiq 2F-85, gear grasp): experiment timeline

Task: `Isaac-ShelfRetrieval-Pregrasp-V2-UR5-v0` (rsl_rl PPO). Runs live in `logs/rsl_rl/shelf_retrieval_ur5/`.

**Stage 1 (gear on the shelf floor) final result: `2026-11-01_19-59-17_ft_thick_blowguard_actrate5e-3/model_3625.pt`: 10-step sustained grasp 87.9% on the thick-wall shelf, 0 physics blow-ups in 512 episodes.**
Video: `/tmp/grasp_FINAL_model3625_87.9pct.mp4` (copy of that run's `videos/play/rl-video-step-0.mp4`).

How the last two gains differ:

| Step | Policy | Environment | Sustained |
|---|---|---|---|
| **72.1% → 83.5%** | **same policy (model_3249), no retraining** | **shelf walls/floor 2 cm → 8 cm** | environment fix only |
| **83.5% → 87.9%** | **fine-tuned 3249 → 3625 (retraining)** | thick walls + robot_blowup termination | includes retraining |

The thin-wall numbers (≤ 72.1%) and the thick-wall numbers (≥ 83.5%) come from different environments.
Under the final code (with robot_blowup), model_3249 measures 83.1%, so the fine-tune gain is +4.8pp (z 4.4).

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

## Next step (left open)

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
