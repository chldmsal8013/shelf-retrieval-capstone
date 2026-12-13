# Medium / small gears through the large all-RL chain (transfer, no training) + overnight gear training (12-01)

Status: transfer done (15:20). Overnight training queued (`night_1201/night.sh`, log `night_1201/night.log`).

## Transfer test (user step 2)

**Chain** (`transfer_gears/run_transfer.sh`):

| stage | medium | small |
|---|---|---|
| carry | CarryFix model_4600 | CarryFix-Small model_6500 |
| reorient | large Reorient V3 model_10600 | same |
| insertion | large InsertFromBridge model_5700, auto release | same, with the 0.5 s opening ramp (25 steps from 0.63) as its own env |

**Settings:**
- No training.
- **Target axle:** the gear's own axle. The 3-axle base is shifted so that the gear's axle sits at the carry target (0, 0.62) (new option `BASE3AX_AXLE=medium|small` in `reorient/pipe_reorient.py`), so carry, reorient and insertion targets are unchanged.
- Small gear collision stack 2**29, as its env.
- **Hand-over:** V3 range, or the 200-step budget.
- 256 envs × seeds 42 / 7 / 123.
- **Stage table:** `transfer_gears/stages.py` → `transfer_gears/stages.md`, with the large chain (model_8800, same seeds) for reference.

| stage (% of all envs, seeds 42/7/123 pooled) | large (ref, model_8800) | medium (CarryFix model_4600) | small (CarryFix-Small model_6500) |
|---|---|---|---|
| lifted | 93.8 | 86.6 | 70.7 |
| lost in carry | 10.3 | 21.1 | 7.0 |
| handed off | 85.4 | 68.9 | 54.7 |
| lost in reorient | 0.7 | 7.7 | 31.5 |
| switched to insertion | 84.9 | 67.1 | 41.9 |
| upright @switch (tilt ≤ 12°) | 75.8 | 20.4 | 13.5 |
| near axle @switch (xy ≤ 20 mm) | 17.4 | 22.3 | 7.9 |
| upright and near | 12.6 | 8.7 | 4.3 |
| in V3 range | 3.6 | 0.4 | 0.0 |
| released | 47.8 | 13.9 | 0.1 |
| lost in insertion | 7.6 | 9.5 | 3.8 |
| **seated (end to end)** | 46.2 | 15.5 | 0.1 |
| drop termination (any phase) | 11.8 | 22.8 | 24.2 |
| seated per seed (42 / 7 / 123) | 44.1 / 51.2 / 43.4 | 14.1 / 16.0 / 16.4 | 0.4 / 0.0 / 0.0 |
| seated / handed off by in-hand 0–15 / 15–30 / 30–60 / 60+ | 84.2 / 64.2 / 20.8 / 10.1 | 40.0 / 32.7 / 21.4 / 4.8 | 1.0 / 0.0 / 0.0 / 0.0 |
| gear z at switch p10/50/90 | [0.316, 0.347, 0.543] | [0.325, 0.436, 0.596] | [0.31, 0.318, 0.577] |
| xy mm at switch p10/50/90 | [12.2, 49.8, 61.1] | [6.3, 38.9, 380.2] | [11.7, 44.2, 196.6] |
| tilt at switch p10/50/90 | [0.3, 0.9, 13.0] | [2.3, 49.3, 94.3] | [2.9, 97.9, 98.3] |

**Reading:**
- **Medium: 15.5 %** end to end (14.1 / 16.0 / 16.4).
  - The large chain mostly works mechanically: the gear is handed off (69 %), kept through reorient (7.7 % lost) and inserted when it is near (seated / handed off 40 % at 0–15°).
  - The weak point is uprighting. Only 20 % are upright at the switch (large: 76 %); median tilt at the switch is 49°, against 1° for large. Large V3 does not turn the medium gear the way it turns the large one.
  - Carry is also weaker: 21 % lost in carry.
- **Small: 0.1 %** (1 of 768).
  - 31.5 % of all gears are lost during reorient.
  - Tilt at the switch is p50 98°: the gear ends up sideways.
  - Only 0.1 % are released. The release band needs the gear upright and within 4 mm.
  - The small gear (4.9 g, held at finger 0.55–0.67) does not survive the large policy's turning motion.
- Both are below the 20 % threshold, so both get the full gear-specific recipe below.

## Overnight plan (user step 4; chosen automatically by `night_1201/night.sh`)

**Rules (user):**
- Transfer ≥ 20 % → short fine-tune; otherwise the large recipe (record hand-offs → Reorient → InsertFromBridge). Medium first.
- CarryFix4 ≥ +3 points all-RL → swap the large carry.
- Then large Reorient V4.
- Each training at most 4 h.

**Decisions:**

| item | result | decision |
|---|---|---|
| medium transfer | 15.5 % | full recipe, 4 h + 4 h |
| small transfer | 0.1 % | full recipe, 4 h + 4 h |
| CarryFix4 − model_8800, all-RL | +0.3 points | no carry swap |
| large Reorient V4 | — | 4 h, last |

**Recipe per gear (`night_1201/lib.sh`):**
1. **Record carry hand-offs:** seeds 7001–7010 train, 7011–7012 test, gear on its own axle → `gear_<g>/record/handoff_{train,test}.pt`.
2. **Reorient training:**
   - task `Reorient-FromHandoff-<G>-V3`: new class, V3 rewards and success range, gear swapped;
   - resumed from large V3 model_10600, LR 2e-4 fixed (as V3), at most 4 h;
   - `monitor_ro.py` checks the held-out hand-offs every 100 iterations.
3. **Reorient selection:** top 4 → seeds 7 / 123 → best, as for V3.
4. **Record that policy's hand-over states:** V3-range switch or budget, seeds 8001–8010 / 8011–8012 → `switch_{train,test}.pt`.
5. **InsertFromBridge training:**
   - task `Place-InsertFromBridge-<G>-V0`: new class, V0 absolute frame, gear swapped, small 0.5 s release ramp;
   - start states = those hand-overs;
   - resumed from model_5700, LR 5e-5 fixed (as insert_mix V2), at most 4 h.
6. **Insertion selection:** top 4 seated on seed 42 → seeds 7 / 123.
7. **End to end, 3 seeds (42 / 7 / 123):**
   - gear Reorient + gear insertion;
   - gear Reorient + model_5700;
   - compared with the transfer numbers above.

**Large Reorient V4** (`2026-12-01_reorient_v4.md`): V3 + placement rewards for gears held at ≥ 30°, 4 h from V3 model_10600. 5-seed end to end vs V3.

**Expected times** (from the large runs; each stage starts when the previous ends):

> **Restart:** the first start (15:27) recorded empty hand-off files, because the pipeline's `--out` file had the same name as the record file and overwrote it. Medium training could not start. I stopped the queue (small recording had begun), fixed the name (`*.pipe.pt`, also in the hand-over recording), and restarted at 15:51. All times below shift by ~25 min. Logs of the failed start: `night_1201/night_failed_1527.log`.

| step | until |
|---|---|
| video (step 3) | ~16:00 |
| medium hand-off recording | ~16:40 |
| medium Reorient | ~20:50 |
| selection + hand-over recording | ~21:45 |
| medium insertion | ~01:55 |
| selection + end to end | ~02:35 |
| small hand-off recording | ~03:15 |
| small Reorient | ~07:40 |
| hand-over recording | ~08:20 |
| small insertion | ~12:45 |
| end to end | ~13:10 |
| large V4 | ~17:35 |
| V4 end to end | ~18:25 (12-02) |

## Judgement calls

- **Axle placement:** the base is shifted so the gear's own axle is at the carry target, rather than moving every target to the gear's axle. The carry policies were trained to hand off at (0, 0.62), so this keeps them and the large reorient / insertion policies on their trained targets.
- **Gear insertion training data:** the gear Reorient's own hand-over states, not scripted bridge ends ("large와 같은 방식" except the scripted bridge, which is no longer used). For large, insert_mix showed model_5700 handles hand-over states as well as bridge ends.
- **Initialisation:** large V3 and model_5700 (same observations and actions), not from scratch. Transfer already gives non-zero medium results, so starting from the large policies is the shorter path.
- **Record sizes:** 12 seeds per recording instead of 16, to save ~15 min per recording × 4.
- **Small hand-offs are recorded after medium finishes,** not in parallel. Running them in parallel would slow medium's fixed 4 h of training.
- **The carry-swap branch is only logged, not implemented,** since its condition did not hold (+0.3 points).

## Medium results (night queue, 12-02 01:03)

- **Reorient-medium:**
  - Trained from V3 model_10600 on 1,825 recorded medium hand-offs, 4 h, stopped at iteration 14388.
  - Held-out success 0.4 % at the start → ~79 % (seed 42) at the best checkpoint, **model_14100**.
  - By in-hand at the hand-off (seed 42): 0–15° 88 %, 15–30° 98 %, 30–60° 84 %, 60°+ 45 %.
- **Insertion-medium:**
  - Trained from model_5700 on 1,767 recorded switch states, 4 h, stopped at iteration 8828.
  - Best **model_8800**: held-out seated 60.2 / 58.2 / 57.0 % (mean 58.5). The next best, 6400, scored 54.9.

| medium chain, end to end (256 envs, seeds 42 / 7 / 123) | seated |
|---|---|
| transfer (large V3 + model_5700) | 15.5 % (14.1 / 16.0 / 16.4) |
| Reorient-medium model_14100 + model_5700 | 20.1 % (23.0 / 20.3 / 16.8) |
| **Reorient-medium model_14100 + Insert-medium model_8800** | **38.2 % (37.1 / 44.9 / 32.4)** |

- **Gain:** about 2.5× the transfer result. Most of it comes from the medium insertion policy (+18 points on top of the medium Reorient).
- **Remaining loss:** 21 % of medium gears are lost during the carry (transfer stage table), which the new policies do not address.
- **Small chain:** started 01:03 (same recipe).
