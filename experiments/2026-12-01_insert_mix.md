# InsertFromBridge-Large-V1: model_5700 fine-tune on reorient hand-over states (12-01)

Status: **done** (12-01 14:30). **No gain on the reorient hand-over states:** the selection picked the run's first checkpoint, which is model_5700 after one PPO update. The all-RL chain stays at 44–45 %; see Results.
`2026-11-30_reorient.md`.

## Why

- **All-RL chain:** model_8800 carry → Reorient V3 model_10600 → model_5700 seats 44–45 % end to end. The scripted bridge gets 46.1 %.
- **The gap** is in gears held at 30°+ in the hand. V3 stands these up, but hands them over with the arm in a different configuration:

  | joint | V3 hand-over | bridge end |
  |---|---|---|
  | wrist 3 | 2.25 rad | 5.61 rad |
  | elbow | −1.57 | −0.65 |
  | lift | 0.055 | −0.59 |

  0 % of V3 success states are inside the bridge-end range. model_5700 seats 9–14 % from them, against 66 % from bridge ends.
- **Cause:** model_5700's arm action is absolute: target = PLACE_LARGE_ARM_OFFSET + 0.1 · a. From those states, action 0 would swing wrist 3 by ~3 rad.

## Setup

1. **Hand-over states** (`insert_mix/record_switch.sh`, `merge_mix.py`):
   - model_8800 → V3 model_10600 with the V3-range switch (or the 200-step budget), BASE3AX, 256 envs;
   - full state recorded at the switch (`pipe_reorient.py`, new option `RECORD_SWITCH`);
   - seeds 6001–6014 → `record/ro_train.pt`, 6015–6016 → `record/ro_test.pt` (held out);
   - none of the eval seeds 42 / 7 / 123 / 1001 / 2002;
   - kept only if the gear is held at the switch.
2. **Env `Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V1`** (new class; V0 untouched). V0 with:
   - **start states:** `record/mix_train.pt` = bridge-end `insert_bridge/record/train.pt` (2,993) + `ro_train.pt` (about the same count), so roughly 50/50;
   - **arm frame** (`mdp.ClampedStartShiftJointPositionAction`):
     - target = offset + shift + 0.1 · a, then the usual clip;
     - shift = start q − clamp(start q, RO_Q_LO, RO_Q_HI), where RO_Q_LO / RO_Q_HI are the bridge-end core p1 / p99;
     - inside that box shift = 0, so it is exactly V0's frame and model_5700 loads and acts unchanged;
     - from a hand-over pose the frame moves by the part outside the box (mostly wrist 3), so action 0 holds the arm instead of swinging it;
   - 45 obs / 6 actions as V0.
3. **Training** (`start_mix.sh`):
   - resume from `2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt`;
   - 256 envs, `action_rate −0.005`, entropy 0.001, LR 1e-4 fixed, save every 50 iterations;
   - at most 3 h (`monitor_mix.py`: NaN / repeated-blowup stop rules as before).
4. **Held-out checks every 100 iterations** (seed 42), V1 env, on two sets:
   - **br:** bridge-end `test.pt` (439 states);
   - **ro:** hand-over `ro_test.pt`.
5. **After the run** (`post_mix.sh`):
   - **candidates:** the top 4 by ro on seed 42, among those with br ≥ 48;
   - **seeds 7 / 123:** keep the best 3-seed ro mean with br mean ≥ 48;
   - **held-out confirmation:** 1001 / 2002;
   - **end to end**, 5 seeds:
     - V3 → NEW, V3-range switch;
     - V3 → NEW, best moment;
     - scripted bridge → NEW;
   - **compared with** the same chains with model_5700 (45.0 / 44.2 / 46.1 %).
   - The pipeline uses `--ins_frame clampshift` for the new policy.

## Smoke check

- **model_5700 in the V1 env, bridge-end test.pt, seed 42:** 52.0 % seated, against 54.7 % in V0 (same seed). That is within seed noise.
- **Why it differs at all:** the frame shift is 0 for core states. It is non-zero only for the few test states outside the core box.

## Judgement calls

- **Selection rule left as written,** although it picked the near-unchanged checkpoint. The rule was fixed before the run, and changing it after seeing the numbers would be cherry-picking. Iteration 7500's bridge-end gain is reported separately.
- **The post-run evaluation was re-run once, cleanly** (13:53). Two duplicate post-run instances had collided (GPU out of memory on six parallel evals), and the selection found no seed-7 results. Eval parallelism is now 2.

- **Frame:**
  - **Rejected, fully start-relative frame:** it would have broken model_5700's mapping on bridge-end starts, so it would not have been a fine-tune.
  - **Rejected, absolute frame:** it would swing wrist 3 by ~3 rad on hand-over starts.
  - **Chosen, clamped shift:** it keeps V0 exactly inside the bridge-end range.
- **Start-state mix:** 50/50 bridge end and hand-over, so the bridge path is kept while learning the new states. Bridge-end regression is checked every 100 iterations (br) and is a selection constraint (br ≥ 48, model_5700: 52–55 on seed 42).
- **LR:** 1e-4 fixed, below V0's adaptive run (which started at 1e-3), to keep model_5700's skill. Entropy 0.001 as V0.
- **Recorded states:** V3-range switch, the causal rule, rather than the best-moment snapshots. The best-moment hand-over states come from the same policy and are also tested end to end.

## V1 → V2 (12-01 10:53): the shifted frame was the wrong call

**Recorded hand-over states** (`merge_mix.py`):

| set | held states | V3-range successes | gear z p50 | xy p50 | tilt p50 | wrist 3 p50 | lift p50 |
|---|---|---|---|---|---|---|---|
| ro_train (seeds 6001–6014) | 2,958 of 2,994 | 137 (5 %) | 0.345 m | 50 mm | 0.9° | 6.28 rad | −0.23 |
| ro_test (seeds 6015–6016) | 433 of 441 | 21 | | | | | |

- The in-hand bins of ro_train are 1,113 / 842 / 658 / 345.
- **Most hand-overs happen at the 200-step budget**, not at a V3 success. In those, wrist 3 sits near 2π, only ~0.5 rad above the bridge-end range (5.14–5.75).
- The "wrist 3 at 2.25 rad" case from the reorient doc is the ~5 % V3-success states only. I had generalised from those.

**model_5700 on the held-out hand-over states (ro_test, seed 42):**

| arm frame | seated | 0–15° | 15–30° | 30–60° | 60°+ |
|---|---|---|---|---|---|
| V0, absolute | **51.6 %** | 79.2 | 63.0 | 20.4 | 7.9 |
| V1, clamped shift | 30.1 % | 54.5 | 35.9 | 4.1 | 0.0 |

- The shift keeps wrist 3 ~0.5 rad away from where model_5700 was trained. The absolute frame rotates it back, and that works.
- **V1 training check (it 5800, 100 iterations in):** br 35.2 %, ro 25.8 %.
- **What I did:**
  - stopped V1 (training, monitor and automation, by exact PID);
  - moved its logs to `insert_mix/v1_aborted/`;
  - deleted its run directory (my own; checkpoints 5750–5850 only).
- **V2 (`Place-InsertFromBridge-Large-V2`, new class):** V0 unchanged (absolute frame) + the same mixed start states (`mix_train.pt`). V1 stays registered but unused.
- **LR lowered to 5e-5 fixed:**
  - the V0 training curve swung ±15 points between neighbouring checkpoints;
  - V1 lost 17 points on br in its first 100 iterations;
  - a gentler fine-tune keeps more of model_5700.
- End to end uses the pipeline's default absolute frame (no `--ins_frame`).
- **Run:** started 10:54, at most 2.7 h (`start_mix.sh 2.7`), so ends by ~13:36. `post_mix.sh` runs after it.

## Results

### Training (V2, 10:54–13:36, iterations 5700 → 7542, stopped at the 2.7 h limit)

Held-out, seed 42, seated %:

| it | 5700* | 5800 | 5900 | 6000 | 6100 | 6200 | 6300 | 6400 | 6500 | 6600 | 6700 | 6800 | 6900 | 7000 | 7100 | 7200 | 7300 | 7400 | 7500 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| br | 53.5 | 50.4 | 56.6 | 28.1 | 28.1 | 30.1 | 31.2 | 30.5 | 31.2 | 31.6 | 23.8 | 39.8 | 45.7 | 57.8 | 50.4 | 55.5 | 54.7 | 51.6 | **61.7** |
| ro | 51.2 | 49.2 | 48.4 | 20.3 | 26.2 | 23.4 | 27.7 | 26.2 | 18.8 | 18.8 | 19.5 | 26.2 | 31.6 | 36.3 | 44.5 | 49.6 | 42.2 | 40.6 | 52.0 |

\* 5700 = the run's first checkpoint, saved after one PPO update. Its actor weights differ from model_5700 by at most 7e-4.

- **Collapse:** from it 6000 both sets fell to ~20–30 %. There was no NaN and no blowup.
- **Recovery:** from ~6800 on. By 7500, br is above model_5700 while ro is only back to its level.

### Selection (`post_mix.sh`, `select_mix.py`)

| ckpt | ro 42 / 7 / 123 | ro mean | br 42 / 7 / 123 | br mean |
|---|---|---|---|---|
| **5700\*** | 51.2 / 56.2 / 57.8 | **55.1** | 53.5 / 59.8 / 55.1 | 56.1 |
| 7500 | 52.0 / 47.3 / 55.5 | 51.6 | 61.7 / 62.9 / 59.0 | **61.2** |
| 5800 | 49.2 / 53.9 / 51.6 | 51.6 | 50.4 / 55.5 / 53.1 | 53.0 |
| 7200 | 49.6 / 47.3 / 48.8 | 48.6 | 55.5 / 60.9 / 50.8 | 55.7 |

- **Pick by the rule (best 3-seed ro mean, br ≥ 48):** 5700\*, i.e. effectively model_5700.
  - 1001 / 2002: ro 51.6 / 46.1, br 54.7 / 50.0.
- **Iteration 7500:** better on bridge ends (+5 points, 3 seeds) and worse on hand-overs (−3.5).

### End to end, 5 seeds × 256 envs (`insert_mix/e2e/compare_e2e.md`)

The selected checkpoint is effectively model_5700, so this mainly re-measures the old numbers on fresh runs:

| chain | model_5700 (earlier runs) | selected checkpoint (this run) |
|---|---|---|
| model_8800 → scripted bridge → insertion | 46.1 % | 46.2 % |
| model_8800 → V3 → insertion, V3-range switch | 45.0 % | 44.4 % |
| model_8800 → V3 → insertion, best moment | 44.2 % | 43.8 % |

- **Per seed:**
  - V3-range switch: 41.0 / 49.2 / 46.5 / 40.2 / 44.9;
  - best moment: 38.7 / 50.4 / 43.8 / 43.0 / 43.4.

  Both sets are within the ±5-point seed spread of the earlier runs.

### Reading

- **model_5700 already handles most hand-over states:** 51–58 % on held-out hand-overs, about the same as on bridge ends (53–60 %).
  - Most hand-overs are at the 200-step budget, near the bridge-end range.
  - The "different arm configuration" problem is real only for the ~5 % V3-success states.
- **What fine-tuning did:**
  - 2.7 h on the 50/50 mix improved the bridge-end path (7500: +5 points on 3 seeds);
  - it did not improve the hand-over path, which got −3.5 at 7500 and was worse at every other checkpoint;
  - it went through a 900-iteration collapse on the way.
- **Gap to the scripted bridge:** in the 30–60° and 60°+ in-hand bins (all-RL 18–22 % / 8–10 % vs bridge 24–27 % / 20 %). The insertion policy cannot close it from the states it is given. The lever is the reorient policy: V3 leaves those gears ~5 cm off the axle and ~13 cm low (xy p50 50 mm, z p50 0.345 m).
- **Next options:**
  1. **e2e of 7500 on the bridge path:** its +5 points on bridge ends may lift scripted bridge + RL insertion above 46 %. It does not help all-RL. Not run.
  2. **Reorient:** reward ending near the axle. V3's success range allows 20 mm but the budget hand-overs are at 50 mm, so the xy term needs weight.
  3. **Harder-bin weighting:** oversample 30°+ in-hand hand-over states in a further fine-tune (they are 34 % of ro_train). Lower LR (2e-5) to avoid the 6000–6700 collapse.
