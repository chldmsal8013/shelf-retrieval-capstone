# E-small (model_200 start) stopped (2026-12-03)

User item 2 of the 12-03 plan: small hybrid insertion fine-tune starting from the low-start Small-3Axle model_200, converted to the
InsertFromHybrid-Small layout (`experiments/day_1206/init_small200.py`), on the v2 planner's cuRobo-end states
(`experiments/hybrid_small/record`), LR 5e-5 fixed, 4 h max. **Stopped by the user at 12-03 22:47, iteration ~1716 of the 4 h run
(started 21:11). No candidate was evaluated; not adopted (small hybrid stays model_12350, 31.2 %).**

**Why it was stopped:**
- **Weak start:** held-out seated (seed 42, test.pt) was 14.8 % for the converted model_200, against 52.3 % for model_12350.
- **Training got worse:** per 50 log lines (moving average from the start):

| training log lines | seated at reset (Latch/seated) | released in the band (Latch/in_band) | mean reward |
|---|---|---|---|
| 1-50 | 5.0 % | 7.8 % | 14.7 |
| 253-302 | 2.3 % | 2.1 % | 8.4 |
| 505-554 | 1.8 % | 0.5 % | 5.8 |
| 757-806 | 0.0 % | 0.0 % | 4.4 |
| 1009-1517 | 0.0 % | 0.0 % | 4.0-4.5 |

The policy stopped bringing the gear into the release band at all. There was no NaN or blowup.

**Kept:**
- checkpoints model_200 … model_1700 (every 50) in `logs/rsl_rl/shelf_retrieval_ur5/2026-12-03_21-11-27_insert_e_E_small/`;
- training log `experiments/day_1206/E_small/train/train_console.log`;
- start-point evals `experiments/day_1206/E_small/start_*.json`.

**In its place:** E-small-b (`experiments/day_1206/stage_E_small_b.sh`) fine-tunes from model_12350 on the same states, LR 2e-5, 3 h max.
Same selection and adoption rule (5-seed mean > 31.2 %). Report: `experiments/<date>_E_small_b.md`.
