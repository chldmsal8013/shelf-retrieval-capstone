# CarryFix3-Large: 10× wall-contact cost + scripted pre-grasp test (11-28)

Files: `carryfix3_large/`
- `monitor.py`: a copy of the CarryFix2 monitor with a 5 h limit.
- `progress.log`.
- `run_evals.sh`: one process per seed; normal start → `evals/`, pre-grasp start → `pregrasp/`.
- `summarize.py` → `summary_normal.md`, `summary_pregrasp.md`.
- `wallcheck/`: a check of the shelf monitor's gear geometry.
- `train_console.log`.

Run: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/`, resumed from CarryFix2 `model_8200.pt`. Final model: **`model_8800.pt`**.

## Result

1. **model_8800 seats more gears than CarryFix2 model_8200.**
   - **Held-out seeds** (1001, 2002, not used for any choice): 55.1 % vs 49.6 %, same seeds.
   - **3-seed mean** (42 / 7 / 123, used for selection): 56.0 % vs 51.7 %.
   - The scripted pipeline reference is 46.6 %.
   - The held-out gain is 5.5 points on 512 episodes per model, about 1.8 standard errors, so it is probably but not certainly real.
2. **The 10× wall cost did not reduce wall pushing; it rose** (77 % → 89 % of lifted grasps). The gain comes from more hand-offs (71 % → 85 %), not from cleaner grasps.
3. **The scripted pre-grasp start did not help.**
   - CarryFix2 model_8200: 51.7 %, the same as its normal start.
   - CarryFix3 model_8800: 48.4 %, below its normal start (56.0 %).
   - **With these RL grasp policies, a cuRobo approach to pre-grasp tops out at about 50 %, no better than the policy's own approach.** The limit is how the policy grasps.

| | CF2 model_8200 | **CF3 model_8800** |
|---|---|---|
| **seated, held-out seeds 1001 / 2002** | 53.9 / 45.3 → **49.6** | 53.1 / 57.0 → **55.1** |
| seated, 3 seeds 42 / 7 / 123 | 53.5 / 50.8 / 50.8 → 51.7 | 54.7 / 60.5 / 52.7 → **56.0** |
| grasp (held-out mean) | 94.3 | 93.9 |
| hand-off | 71.1 | **84.8** |
| hand-off ≤ 15° (of hand-offs) | 32.8 | 35.1 |
| reach (held within 3 cm of the axle) | 70.2 | 84.2 |
| drop | 14.6 | 13.9 |
| **wall push** (% of lifted grasps) | 78.4 | **88.6** |
| in-hand angle at grasp p50 (°) | 22.5 | 22.6 |
| **scripted pre-grasp start, seated (3 seeds)** | 51.6 / 52.7 / 50.8 → **51.7** | 49.2 / 51.6 / 44.5 → **48.4** |
| pre-grasp start: wall push / grasp angle p50 | 72.2 % / 22.4° | 92.2 % / 29.7° |

**Run-to-run noise.** The same checkpoint at the same seed is not reproducible: GPU PhysX is non-deterministic. CF2 model_8200 at seed 42 gave 53.5 % in the CarryFix2 run and 48.8 % as the start eval here. Differences under about 5 points between single runs are noise.

## 1. Wall weight: −2 → −20

**The weight was too small to matter.** In CarryFix2's training log, every reward term is logged as an episode sum per second of episode, so the terms are directly comparable.

| term (CarryFix2, end of training) | per second |
|---|---|
| descend | +14 to +16 |
| lifting | +7.0 |
| carry_coarse | +3.2 |
| grasp_hold | +2.4 |
| grasp_lift_progress | +2.3 |
| reaching | +0.6 |
| **positive total** | **about +31** |
| inhand_angle | −0.6 to −1.0 |
| **gear_wall (w −2)** | **−0.12 to −0.15 (0.5 % of the positive total)** |

**At −20 it was the intended size.** CarryFix3's training log shows gear_wall at −1.3 to −1.5 per second throughout, about 5 % of the positive total. That is as large as the in-hand angle cost, which did change the grasp angle.

**The policy still did not reduce the contact.** The term stayed flat across all 3,300 iterations: −1.39 at the start, −1.44 at the end.

**Why: the corner is part of how this policy picks up the gear.**
- The shelf monitor's contact events (`evals/eval_8800_s42.pt`, `../carryfix2_large/evals/eval_5700_s42.pt`) put the gear against the **back-left corner of shelf 1** (left wall y 0.405, back wall x 0.95; contact points x 0.85–0.95, y 0.36–0.40).
- This happens **0.35–0.8 s into the episode** (step p10/p50 17–20 / 35–58), with the gear slightly lifted (contact z 0.22–0.26). The gear spawns at x 0.72–0.78, |y| ≤ 0.10.
- So the policy grabs the gear and drags it about 30 cm into the corner within half a second, before lifting it clear. The corner squares the gear up in the fingers.
- A cost of about 1.4 per second of episode is smaller than what the policy would lose by grasping without the corner, so it keeps the strategy.
- **The monitor geometry is correct.** `wallcheck/gear_pts_check.py` shows its gear point cloud is a 62 mm disc around the gear root (z 0.205–0.23) and moves with it. The env's own wall term uses only the gear root and agrees.

Fixes that might work (not tried):
- make the corner a termination with a penalty;
- spawn the gear further from the corner;
- or replace the RL grasp with the scripted top-down grasp, which holds 256 of 256 gears at 0.4–2° in the shelf diagnosis (`shelf_diag/vgrasp.py`).

## 2. Training and seed-42 progress

**Stop:** the 5 h wall-clock limit, at iteration 11502 (3,300 iterations).
- No NaN or inf.
- The training blowup rate peaked at 2.7 % on single iterations and averaged 0.04–0.6 % per 300 iterations, under the 2 % stop rule.
- Mean reward 233 → 231. The action std grew steadily, 1.08 → 1.20.
- After about iteration 9800 the policy got worse and noisier (seated often 10–35 %). The 8400–8800 checkpoints are the best.

Seed-42 eval every 100 iterations (`progress.log`; full columns in `summary_normal.md`):

| it | grasp | hand-off | reach 3 cm | **seated** | drop | wall push | grasp tilt p50 |
|---|---|---|---|---|---|---|---|
| 8200 (start, CF2 final) | 94.1 | 69.9 | 69.5 | 48.8 | 14.8 | 74.3 | 21.6 |
| 8300 | 91.8 | 73.8 | 73.0 | 47.7 | 15.2 | 78.2 | 23.4 |
| 8400 | 94.9 | 77.7 | 77.7 | 53.9 | 19.1 | 87.9 | 19.6 |
| 8500 | 94.5 | 82.0 | 82.0 | 53.9 | 15.2 | 91.2 | 23.5 |
| 8600 | 92.6 | 75.0 | 74.6 | 49.2 | 17.2 | 86.0 | 23.3 |
| 8700 | 94.1 | 72.3 | 71.9 | 32.0 | 21.9 | 96.2 | 36.4 |
| **8800** | 94.5 | 86.3 | 85.9 | **54.7** | 11.3 | 90.4 | 25.0 |
| 8900 | 91.8 | 74.6 | 73.4 | 51.2 | 13.7 | 87.1 | 26.0 |
| 9000 | 94.9 | 76.2 | 75.4 | 44.5 | 16.4 | 87.2 | 29.8 |
| 9100 | 92.6 | 66.4 | 66.0 | 41.8 | 19.5 | 93.5 | 35.4 |
| 9200 | 90.2 | 55.5 | 51.2 | 35.5 | 19.1 | 82.4 | 22.4 |
| 9300 | 92.6 | 73.0 | 72.7 | 50.8 | 16.8 | 84.3 | 23.1 |
| 9400 | 89.1 | 61.7 | 61.3 | 42.6 | 19.5 | 78.9 | 24.3 |
| 9500 | 87.9 | 69.5 | 69.5 | 52.7 | 19.9 | 81.1 | 19.9 |
| 9600 | 85.9 | 69.5 | 66.8 | 51.2 | 22.7 | 78.4 | 19.7 |
| 9700 | 86.7 | 60.2 | 60.2 | 35.9 | 17.2 | 75.6 | 25.3 |
| 9800 | 92.6 | 72.3 | 71.5 | 50.8 | 19.5 | 78.8 | 20.8 |
| 9900 | 84.4 | 16.4 | 16.0 | 13.3 | 26.6 | 71.8 | 16.9 |
| 10000 | 82.8 | 64.5 | 63.3 | 48.0 | 24.2 | 73.3 | 20.8 |
| 10100 | 85.9 | 53.9 | 53.1 | 37.5 | 25.0 | 76.2 | 20.1 |
| 10200 | 89.8 | 60.9 | 60.2 | 33.2 | 25.0 | 94.2 | 28.3 |
| 10300 | 88.3 | 68.8 | 68.4 | 47.7 | 21.9 | 83.3 | 21.9 |
| 10400 | 90.6 | 41.8 | 40.2 | 25.8 | 12.9 | 85.0 | 23.7 |
| 10500 | 87.9 | 68.4 | 65.6 | 29.3 | 20.7 | 91.7 | 31.4 |
| 10600 | 91.0 | 64.8 | 63.3 | 37.5 | 19.5 | 79.0 | 24.2 |
| 10700 | 84.0 | 62.1 | 60.9 | 42.6 | 15.6 | 82.9 | 25.0 |
| 10800 | 93.0 | 37.9 | 36.3 | 10.9 | 16.8 | 90.1 | 28.1 |
| 10900 | 86.3 | 21.9 | 20.7 | 9.8 | 16.8 | 93.0 | 28.2 |
| 11000 | 92.2 | 39.8 | 38.7 | 16.4 | 13.3 | 79.4 | 20.7 |
| 11100 | 88.7 | 48.4 | 45.7 | 18.0 | 21.1 | 96.7 | 36.0 |
| 11200 | 88.3 | 69.9 | 68.0 | 46.1 | 17.6 | 81.1 | 26.7 |
| 11300 | 84.0 | 71.1 | 68.4 | 44.1 | 19.5 | 81.3 | 21.5 |
| 11400 | 89.8 | 54.3 | 52.7 | 27.3 | 13.3 | 88.5 | 30.2 |
| 11500 | 87.1 | 70.3 | 68.4 | 45.3 | 16.8 | 76.2 | 23.5 |
| 11550 (last save) | 88.3 | 69.1 | 68.0 | 46.5 | 14.5 | 73.0 | 17.6 |

## 3. Selection

1. **Candidates:** the 4 best seed-42 checkpoints (8800, 8400, 8500, 9500), evaluated with seeds 7 and 123.
2. **Pick:** the highest 3-seed mean seated.

   | ckpt | seated, 3-seed mean | wall push | grasp tilt p50 |
   |---|---|---|---|
   | **8800** | **56.0** | 89.1 | 23.9 |
   | 8400 | 54.8 | 85.4 | 19.9 |
   | 8500 | 53.3 | 90.4 | 23.4 |
   | 9500 | 52.2 | 80.2 | 20.4 |

3. **Held-out check:** model_8800 and CF2 model_8200 on two new seeds, 1001 and 2002. Neither seed was used to choose any candidate or checkpoint, in this run or in CarryFix2. Results are in the table at the top.

## 4. Scripted pre-grasp start (upper bound for a cuRobo approach)

**New option in `shelf_diag/pipeline_shelf.py`:** `PREGRASP_H=<m>` (default off; the normal eval is unchanged).
- For the first 50 steps, closed-loop DLS IK moves the EE in a straight line to `PREGRASP_H` above the gear root. It keeps the reset orientation (pointing straight down, reset yaw) with the gripper open, takes 40 steps to get there and holds for 10.
- Then the carry policy takes over: it descends, grasps, lifts and carries, and the rest of the pipeline is unchanged.
- The episode is lengthened by those 50 steps, so the policy still gets 12 s.

**Settings and positioning:**
- I used `PREGRASP_H = 0.10`, the pre-grasp height planned in the cuRobo check.
- The EE reached the target within 1.7–1.9 mm (p50; max 3.4 mm), pointing straight down (|cos| = 1.0000), without touching the gear (it moved under 5 mm while settling at spawn). The move was about 5 cm.

**Result: no gain.**
- CF2 model_8200 gets the same 51.7 % as its normal start.
- CF3 model_8800 drops to 48.4 %.

**Why:**
- After the descent the policies still drag the gear into the corner (wall push 72 % and 92 %).
- CF3's grasp angle gets worse (29.7° vs 22.6°), because a start from directly above is off its training distribution. Its approach was trained from the reset pose.

**What this means for cuRobo.** cuRobo planning to the pre-grasp gives no gain while the RL policy still does the grasp. A cuRobo route needs a scripted (or separately trained) top-down grasp after the pre-grasp. The shelf diagnosis showed that grasp holds every gear at 0.4–2°, well inside the 15° the scripted insertion handles best. The next test would be pre-grasp + scripted top-down grasp + lift, then the carry policy (or a planned carry) and scripted insertion.

## Choices I made

- **Wall weight −20 (exactly 10×).** I checked its size against the logged reward terms (section 1). Everything else is unchanged from CarryFix2 (vertical approach +1, ceiling lip −3, same observations and actions), so model_8200 loads as is.
- **Reset fix** (`refresh_contacts`) not used, as in CarryFix2: CarryFix envs are not affected.
- **Training:** 256 envs, action_rate −0.005, seed 42, checkpoints every 50 iterations, a 5 h limit (stopped at 11502).
- **Evaluation:**
  - **Normal eval:** the full pipeline with the shelf-contact monitor, 256 envs per seed: carry policy → bridge → scripted insertion.
  - **Seeds:** seed 42 every 100 iterations; seeds 7 and 123 for the candidates; seeds 1001 and 2002 held out.
  - **CF2 held-out baseline:** run on the same held-out seeds, so the comparison uses identical seeds. Its earlier 51.7 % used seeds that also chose it.
  - **Pre-grasp test:** I ran it on 3 seeds (42 / 7 / 123) for both CF2 model_8200 and CF3 model_8800.
- **GPU:** the CF2 pre-grasp and held-out evals ran one at a time during training. After training, up to 4 evals ran at a time (about 2.2 GB each).
- **Changes outside experiments/:** only the new env class and its registration. Existing envs and models are untouched; the pipeline option is default-off. Nothing is committed.
