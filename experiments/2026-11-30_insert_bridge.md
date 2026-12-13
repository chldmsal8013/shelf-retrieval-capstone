# InsertFromBridge-Large V0: RL insertion after the scripted bridge (11-30)

## Result

**End to end, 5 seeds (42 / 7 / 123 / 1001 / 2002), 256 envs each:**

| pipeline | seated |
|---|---|
| CarryFix3 model_8800 → scripted bridge → **RL insertion (InsertFromBridge model_5700)** | **46.1 %** |
| same carry → scripted bridge → scripted insertion | 58.1 % |
| same carry → all-RL V1 (no bridge, model_5900) | 18.4 % |

- Putting the scripted bridge in front of the RL insertion takes all-RL from 18.4 % to 46.1 %. That closes about 70 % of the gap to the scripted pipeline (+27.7 points of the 39.7-point gap).
- The hand-off rate is the same in all three (84 %). Only the stage after the hand-off differs.
- Per seed, bridge + RL insertion gives 44.9 / 47.3 / 45.7 / 47.3 / 45.3 %. All five seeds land within 2.4 points, so the difference from both other pipelines is far larger than the seed spread.

## Run

- **Env:** `Place-InsertFromBridge-Large-V0`. Training starts from recorded bridge-end states (`insert_bridge/record/train.pt`, 2,993 states). The held-out set `test.pt` has 439 states.
- **Training:**
  - resumed from `2026-11-29_17-00-00_bridge_init/model_3200.pt`;
  - 256 envs, entropy 0.001, `action_rate −0.005`, save every 50 iterations;
  - 13:55 to 17:55, stopped at the 4 h limit at iteration 6046;
  - no NaN and no repeated blowups.
- **Run directory:** `logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/`.

### Held-out trend (test.pt, seed 42, seated %, every 100 iterations; `insert_bridge/progress.log`)

| it | 3300 | 3400 | 3500 | 3600 | 3700 | 3800 | 3900 | 4000 | 4100 | 4200 | 4300 | 4400 | 4500 | 4600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seated | 25.0 | 27.0 | 28.1 | 34.8 | **51.2** | 35.2 | 25.4 | 22.7 | 24.2 | 36.3 | 34.8 | 25.8 | 17.6 | 32.4 |

| it | 4700 | 4800 | 4900 | 5000 | 5100 | 5200 | 5300 | 5400 | 5500 | 5600 | 5700 | 5800 | 5900 | 6000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seated | 30.9 | 40.2 | 20.7 | 33.2 | 14.1 | 20.7 | 21.9 | 22.7 | 38.3 | 41.8 | **54.7** | 23.0 | 28.9 | 26.6 |

- The starting checkpoint scored 12.1 % on the monitor's post-run eval (13.3 % on the earlier smoke test).
- Neighbouring checkpoints swing by up to 30 points, so the checkpoint has to be chosen by evaluation, not taken from the end of the run.

### Selection

- **Candidates:** the top 4 on seed 42, then seeds 7 and 123 (`insert_bridge/post.log`, `evals/`).

| ckpt | 42 | 7 | 123 | mean |
|---|---|---|---|---|
| **5700** | 54.7 | 61.7 | 55.5 | **57.3** |
| 3700 | 51.2 | 52.0 | 50.4 | 51.2 |
| 4800 | 40.2 | 45.7 | 37.5 | 41.1 |
| 5600 | 41.8 | 41.4 | 38.7 | 40.6 |

- **Held-out seeds for model_5700:** 1001 → 53.9 %, 2002 → 50.4 %. These are below its 3-seed mean (57.3 %) but still above every other candidate's mean, so I kept model_5700.
- These are in-env numbers: bridge-end start states from `test.pt`, one episode per env.

## End to end per in-hand angle at hand-off (5 seeds pooled; `insert_bridge/compare_e2e.md`)

| in-hand angle at hand-off | scripted bridge + scripted insertion | all-RL V1 | scripted bridge + RL insertion |
|---|---|---|---|
| 0–15° | 96.5 % (363/376) | 27.5 % | 80.4 % (304/378) |
| 15–30° | 91.1 % | 29.7 % | 59.1 % |
| 30–60° | 32.5 % | 11.5 % | 27.4 % |
| 60°+ | 3.9 % (5/128) | 2.5 % | **20.0 % (25/125)** |
| all | 58.1 % | 18.4 % | 46.1 % |

- **Where RL is behind:** mostly in the 15–30° bin (59 % vs 91 %) and the ≤ 15° bin (80 % vs 97 %). After the bridge the gear is upright over the axle, so this remaining gap is the last-mm alignment, which V1 also showed.
- **Where RL is ahead:** gears that were held at 60°+ at hand-off (20 % vs 4 %). The scripted insertion only descends when the gear is centred within 2 mm and tilted under 3°, and these grasps rarely get there. The RL policy seats some of them anyway.
- **Boundary in this pipeline:**

  | stage | method |
  |---|---|
  | carry | RL |
  | bridge | script |
  | insertion arm | RL |
  | release | rule |

## Judgement calls

- **Candidates:** the 4 best on seed 42 rather than the last checkpoint, because the curve swings ±15 points between neighbouring checkpoints.
- **Model:** chosen by the 3-seed mean (42 / 7 / 123) and confirmed on 1001 / 2002, as for V1.
- **End-to-end script:** run with the unchanged `insert_handoff/run_pipe.sh bridge_rl` (BASE3AX scene, the same carry checkpoint and seeds as the scripted and V1 runs).
