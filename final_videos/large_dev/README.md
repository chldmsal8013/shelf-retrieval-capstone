# Large gear development videos (11-26)

All clips: 300 steps (6 s at 50 fps), 2×2 tiles = 4 envs unless noted, close-up of the axle. Overlay per env: phase/state, gear z,
xy distance to the axle, gear tilt. No env/code changes. Test-only settings are in the scripts copied to `scripts/`.

| # | File | What it shows | Axle / base | Policy / checkpoint | Seed | num_envs | Result |
|---|---|---|---|---|---|---|---|
| 1 | `1_FAIL_scripted_origLargeAxle_d9.5h20_rel0.333_seed1.mp4` | Failure 1: gear released at z 0.333 lands on the axle tip and stays tilted | original Factory large axle (d 9.5 mm, h 20 mm), `factory_gear_base_large_only.usd` at (0, 0.58975, 0.30) yaw −90 | scripted insertion (`vid_insert.py`, = `scripted_insert8.py` logic), release z 0.333 | 1 | 4 | 0/4 seated, all stuck on the tip, tilt 18–36° |
| 2 | `2_SUCCESS_scripted_3axleChamferAxle_d6.5_rel0.333_seed1.mp4` | Success 1: same script, same start poses (identical start joint angles) | 3-axle base, thin chamfered axle (d 6.5 mm, cone to d 3 mm), placed so the large axle is at (0, 0.62) = clip 1's axle position: base (0.03525, 0.62, 0.30) yaw 0 | same as 1 | 1 | 4 | 4/4 seated, tilt 0° |
| 3a | `3a_TRAIN_early_3axleLarge_model100_seed42.mp4` | Early training: releases at the 4 mm edge, gears flip off the axle | 3-axle base, large axle (env Large-3Axle-V0) | model_100 | 42 | 4 | 0/4 (3 flipped off, 1 still hovering) |
| 3b | `3b_TRAIN_collapse_3axleLarge_model3300_seed42.mp4` | Collapse checkpoint: holds the gear down on the axle and never lets go | same | model_3300 (10.9 % in 256-env eval) | 42 | 4 | 1/4 inserted, 3 held at z 0.322 to the end |
| 3c | `3c_TRAIN_final_3axleLarge_model3200_seed42.mp4` | Final model | same | model_3200 (100 % on 3 seeds) | 42 | 4 | 4/4 inserted |
| 4a | `4a_FAIL_tiltInGrip_3axleLarge_model4700_seed42_n256_env104.mp4` | Remaining failure (a): gear tilts 25° in the fingers 16 mm off the axle, released at step 30, ends leaning on the base | same | model_4700 (last checkpoint) | 42 | **256** (shows env 104) | not inserted |
| 4b | `4b_FAIL_bounceOffTip_3axleLarge_model4700_seed42_n256_env85.mp4` | Remaining failure (b): released 2 mm / 4° from the axle, flips off the tip and lands upside down on the medium axle | same | model_4700 | 42 | **256** (shows env 85) | not inserted |
| 4b2 | `4b2_FAIL_bounceOffTip_3axleLarge_model4600_seed42_n256_env4.mp4` | Failure (b), second example: released 1 mm / 4°, bounces off and lands flat on the plate 42 mm away | same | model_4600 | 42 | **256** (shows env 4; env 27 identical) | not inserted |

Policy clips: normal starts (`SHELF_PLACE_LOWSTART_BAND_FRAC=0`), deterministic policy, `action_rate.weight=-0.005`.
Checkpoint dir: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_00-50-51_place_large3ax_scratch/`.

## Notes

- **Clip 4 is not from model_3200, and not at 4 envs.** model_3200 had no failures in the 768-episode eval. The failures
  come from model_4700 (last checkpoint) and model_4600. At num_envs 4 they did not reproduce: 0 failures in 232 4-env
  episodes (model_4700 seeds 1–48, model_4600 on 15 seeds), including 6 seeds that put an env on the same start pose as
  the 256-env failures. Contact physics changes slightly with env count. The clips are therefore the actual 256-env eval
  episodes. Same result three times (eval, diag, video).
- Failing start poses at 256 envs, seed 42:
  - model_4700: all 5 failures share one start pose, q₀ = [1.505, −0.556, −0.636, −0.457, −1.618, 5.834].
    (a) env 89, 104; (b) env 85, 142, 217.
  - model_4600: envs 4 and 27 share q₀ = [1.507, −0.591, −0.521, −0.536, −1.618, 5.831].
- How to reproduce:
  ```
  SHELF_PLACE_LOWSTART_BAND_FRAC=0 python scripts/vid_policy.py \
    --checkpoint <run>/model_4700.pt --seed 42 --num_envs 256 --show 104 --out x.mp4
  ```
  Use `--show 85` for (b), or `--norender` to print the class only.
- Clips 1/2:
  ```
  TASK=Isaac-ShelfRetrieval-Place-LowStart-Large-V0 BAND0=1 NO_AUTO=1 SEED=1 PEG_USD=<base usd> PEG_POS=... [PEG_ROT=1,0,0,0] \
    python scripts/vid_insert.py --fk_dir <dir with ur5_fk.py> --n 4 --release_z 0.333 --steps 300
  ```
- Classification (`vid_policy.py`):
  - (a) tilt > 10° while still held, in the 5 steps before the grasp ends
  - (b) grasp ends with tilt ≤ 10° and xy ≤ 4 mm, but not inserted
