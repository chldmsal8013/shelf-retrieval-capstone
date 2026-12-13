# CarryFix4-Large: pre-lift push limit (curriculum) + lift in-hand bonus (11-30)

Status: **done** (12-01 00:44). Chosen model: **model_9000** (`logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_18-19-36_carryfix4_large/`).
Summary: cleaner grasps without a loss end to end, but no clear gain either. End to end with bridge + scripted insertion it is
59.5 % vs 58.1 % for model_8800 (within seed spread); with V1 RL insertion it is worse, 13.4 % vs 18.4 %.

## Setup

- **Env:** `Isaac-ShelfRetrieval-Place-CarryFix4-Large-V0`, a new class `UR5ShelfRetrievalPlaceCarryFix4LargeEnvCfg` subclassing CarryFix3-Large. CarryFix3 and model_8800 are unchanged.
  - New code is in `mdp/carryfix4.py`.
  - Observations (44) and actions (7) are the same as CarryFix3, so model_8800 loads as is.
- **Task:** unchanged from CarryFix3: start at home, grasp, carry, hand off within 3 cm (xy) of the peg; 12 s episodes. All CarryFix3 rewards are kept.
- **Added:**
  - **Pre-lift push termination.** The episode ends when the gear's horizontal distance from its spawn point exceeds the current limit before the lift moment. Penalty −5, once.
    - "Lift moment": the first step where the fingers are closed on the gear (grasp mask), the gear root is within 5 cm of the EE point, and the root is ≥ 2 cm above its settled start height.
  - **Lift bonus.** One-shot at the lift moment: 30 × exp(−in-hand angle / 15°), which is 30 at 0°, 11 at 15°, 4 at 30° and 0.5 at 60°.
    - For scale, CarryFix's in-hand cost over a ~5 s carry is only −2.1 at 15° and −4.2 at 30°, so the bonus is the larger signal.
  - **Curriculum term `push_limit_cm`** (logged as `Curriculum/push_limit_cm`).
- **Training:** resumed from CarryFix3 model_8800, 256 envs, `action_rate −0.005`, save every 50 iterations, PPO settings unchanged, at most 5 h.
- **Monitor (`carryfix4_large/monitor_cf4.py`):** every 100 iterations it runs `eval_cf4.py` on seed 42 with 256 envs and logs to `carryfix4_large/progress.log`:
  - pre-lift push (median);
  - in-hand angle at the lift (median, share ≤ 15°);
  - hand-off rate, with the in-hand angle distribution at hand-off;
  - drops;
  - the current push limit.

## Curriculum steps (my rules)

Limits: **10 → 7 → 5 → 4 → 3 cm.** The rules are evaluated on finished training episodes at the current level, where the training policy is still stochastic.

- **Advance to the next limit** when all of these hold:
  - at least 100 iterations and 1,024 episodes have passed at the current level;
  - over the last 1,024 episodes, the hand-off rate is ≥ 60 %;
  - over the same episodes, push terminations are ≤ 15 %.

  60 % is about 70 % of model_8800's deterministic hand-off rate (84 %), which leaves room for exploration noise.
- **Collapse fallback (item 4), applied once:** if hand-off stays < 25 % after 200 iterations at the first level, the first level is loosened to **20 cm**.
  - I chose 20 cm rather than 15 cm because of how far model_8800 pushes: p10 / p50 / p90 = 133 / 195 / 465 mm (64-env check, seed 42), with only 1.6 % of lifts under 10 cm. A 15 cm limit would still end most episodes.
- **Stop:** if the monitor's evaluated hand-off rate is < 20 % on three evals in a row (counting from 400 iterations after the start), the monitor stops training. I then write up the cause here.
- The monitor also stops on NaN, on repeated blowups (training blowup > 2 % over 100 iterations), or at the 5 h limit.

## Measurement (`carryfix4_large/eval_cf4.py`)

- The eval uses the CarryFix4 env with the push termination and the curriculum switched off, so model_8800 and CarryFix4 checkpoints are measured the same way.
- Home start, 12 s, deterministic policy, first episode per env.
- **Drop:** after the lift and before the hand-off, the gear is out of the grasp mask and back within 1 cm of its start height (or below it) for 10 steps.
  - I changed this from the 5 cm "held" test: a rim grasp carries the gear root more than 5 cm from the EE point, which falsely counted 38 % drops for model_8800.

**model_8800 check** (64 envs, seed 42, before the drop fix): lifted 98 %, hand-off 84 %.

| metric | value |
|---|---|
| pre-lift push p50 | 195 mm |
| in-hand angle at lift p50 | 16.7° |
| lifts at ≤ 15° | 43 % |
| in-hand angle at hand-off p50 | 20.9° |

## Plan after training

1. Pick 3–4 checkpoints, evaluate seeds 42 / 7 / 123, choose the best 3-seed mean, then check seeds 1001 / 2002.
2. Run the same 5 seeds for model_8800 and the chosen checkpoint, and compare:
   - the metrics above and the in-hand angle distribution at hand-off;
   - (a) end to end with bridge + scripted insertion (`pipeline_shelf.py --after scripted`, BASE3AX);
   - (b) all-RL with the V1 RL insertion (`--after handoff`, V1 model_5900).

## Results

### Training (18:19–23:19, iterations 8800 → 12268, stopped at the 5 h limit; no NaN, no blowup stop)

Held-out hand-off rate (seed 42, every 100 iterations; `carryfix4_large/progress.log`):

| it | 9000 | 9200 | 9400 | 9600 | 9800 | 10000 | 10200 | 10400 | 10600 | 10800 | 11000 | 11200 | 11400 | 11600 | 11800 | 12000 | 12200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hand-off % | 81.2 | 79.7 | 38.3 | 66.8 | 67.6 | 66.0 | 69.9 | 61.3 | 45.7 | 19.1 | 35.5 | 36.3 | 9.0 | 14.1 | 55.1 | 30.5 | 24.6 |

- **Pushing and in-hand angle improved steadily:** pre-lift push p50 fell from 313 mm (it 8900) to 70–100 mm (it 10500+). The in-hand angle at the lift fell from 33° to 9–13°.
- **The hand-off rate fell after ~10400:** the policy grasped more carefully but finished the carry less often.
- **Curriculum:** never advanced past 10 cm. The training hand-off rate over the last 1,024 episodes never reached 60 % with ≤ 15 % push terminations.
  - At training step 62,329 (about iteration 11,400) the collapse rule fired (training hand-off 24.9 %) and the first level was loosened to 20 cm. Hand-off recovered briefly (50.8 / 55.1 % at 11700 / 11800), then fell again.
  - The monitor's stop rule (three evals < 20 % in a row) never fired.

### Selection (`carryfix4_large/post.log`)

- **Score:** "good hand-offs" = hand-off rate × share of hand-offs at ≤ 30° in hand.
- **Candidates:** the top 4 on seed 42 (9000, 10100, 10200, 10300), then seeds 7 / 123.

| ckpt | 42 | 7 | 123 | mean | hand-off (3 seeds) | hand-offs at 0–15° |
|---|---|---|---|---|---|---|
| **9000** | 63.7 | 53.1 | 61.3 | **59.4** | 77 % | 44 % |
| 10100 | 57.8 | 56.6 | 58.6 | 57.7 | 70 % | 69 % |
| 10200 | 55.1 | 60.2 | 52.7 | 56.0 | 68 % | 67 % |
| 10300 | 53.5 | 50.8 | 57.0 | 53.8 | 65 % | 71 % |

- **Held-out seeds for model_9000:** 1001 → 55.5, 2002 → 61.3, against 52.0 / 53.5 for model_8800, so the choice holds.
- **Choice:** model_9000 is only 200 iterations into CarryFix4. The later checkpoints hold the gear straighter (~70 % of hand-offs at ≤ 15° vs 44 %) but hand off less often. Under the score the two effects nearly cancel (57.7 vs 59.4).

### model_9000 vs model_8800 (5 seeds, mean)

| metric | model_8800 | model_9000 |
|---|---|---|
| hand-off | 83.9 % | 77.6 % |
| good hand-offs (score) | 53.6 | 59.0 |
| hand-offs at in-hand 0–15° / 15–30° | 34.6 % / 29.3 % | 43.4 % / 32.6 % |
| pre-lift push p50 | 194 mm | 125 mm |
| in-hand angle at lift p50 | 17.0° | 17.0° |
| lifts at ≤ 15° | 40.0 % | 41.5 % |
| drop | 9.0 % | 6.8 % |

The push is shorter and the hand-off in-hand distribution shifts toward small angles, but the in-hand angle at the lift itself is unchanged at this checkpoint.

### End to end (5 seeds, 256 envs, BASE3AX; `carryfix4_large/compare_e2e.md`)

| pipeline | handed off | seated | seated / handed off | 0–15° | 15–30° | 30–60° | 60°+ |
|---|---|---|---|---|---|---|---|
| model_8800 + bridge + scripted insertion | 84.0 % | **58.1 %** | 69.2 % | 96.5 % (n 376) | 91.1 % (325) | 32.5 % (246) | 3.9 % (128) |
| **model_9000** + bridge + scripted insertion | 80.1 % | **59.5 %** | 74.3 % | 96.2 % (469) | 85.9 % (297) | 32.9 % (170) | 0.0 % (89) |
| model_8800 + V1 RL insertion | 84.4 % | **18.4 %** | 21.8 % | 27.5 % (382) | 29.7 % (333) | 11.5 % (243) | 2.5 % (122) |
| **model_9000** + V1 RL insertion | 79.9 % | **13.4 %** | 16.8 % | 18.6 % (473) | 21.8 % (293) | 11.7 % (171) | 0.0 % (86) |

- **Scripted insertion: +1.4 points, not significant.** Per seed, model_9000 gives 52.3–65.6 % and model_8800 54.3–65.2 %. More hand-offs land in the 0–15° bin (469 vs 376), and those seat 96 %. But 4 points fewer gears are handed off, which takes back most of the gain.
- **V1 RL insertion: −5.0 points.** The per-seed ranges do not overlap (12.1–15.6 % vs 15.2–21.5 %). Success is lower in every bin, including 0–15° (18.6 % vs 27.5 %). Likely cause: V1 was trained only on model_8800 hand-off states, and model_9000's hand-offs differ (shorter push, a different arm pose at hand-off).
- **Conclusion:**
  - The push limit and lift bonus change the grasp in the intended direction: half the push and more straight grasps.
  - The end-to-end success rate doesn't move, because the hand-off rate drops by about the same amount.
  - The later checkpoints, with ~70 % straight grasps, lose even more hand-offs.
  - model_8800 stays the carry policy for the Reorient work.
  - Making CarryFix4 pay off would need the hand-off rate to hold, for example with a gentler push limit (15–20 cm from the start) or a longer stay per level.

### All-RL end to end with Reorient V3 (12-01; `allrl_cf4/e2e/compare_e2e.md`)

Chain: carry → Reorient V3 model_10600 → InsertFromBridge model_5700 (auto release), BASE3AX, 5 seeds × 256 envs. Same seeds and settings as the model_8800 runs (`reorient/v3/e2e`).

| carry | hand-over | handed off | seated | seated / handed off | 0–15° | 15–30° | 30–60° | 60°+ |
|---|---|---|---|---|---|---|---|---|
| model_8800 | V3 range | 86.0 % | **45.0 %** | 52.3 % | 82.8 (n 378) | 58.8 (335) | 21.7 (254) | 8.2 (134) |
| **model_9000 (CarryFix4)** | V3 range | 79.5 % | **45.3 %** | 57.0 % | 79.5 (469) | 60.1 (293) | 15.5 (168) | 5.7 (88) |
| model_8800 | best moment | 85.0 % | 44.2 % | 52.0 % | 81.7 | 58.9 | 20.9 | 9.8 |
| model_9000 (CarryFix4) | best moment | 79.0 % | 44.8 % | 56.7 % | 80.3 | 58.6 | 14.4 | 3.5 |

- **Per seed (V3 range):** model_9000 50.0 / 41.4 / 42.2 / 43.4 / 49.6; model_8800 44.1 / 51.2 / 43.4 / 41.4 / 44.9.
- **Difference:** +0.3 points (V3 range) and +0.6 (best moment). Not significant, and far below the 3-point threshold for swapping the carry (user, 12-01). **model_8800 stays.**
- **Same pattern as with the scripted chain:** more hand-offs at 0–15° (469 vs 378) and a higher success per hand-off (57 vs 52 %), offset by 6.5 points fewer hand-offs.
