# Small gear on the 3-axle base: videos (11-26)

All clips: 300 steps (6 s at 50 fps), 4 envs in 2×2 tiles, seed 1, front view of the base (large / medium / small axle from
left to right; the target is the small axle on the right). **All four clips use the same 4 start poses** (start joint angles
printed by the scripts are identical): the env's start poses (`Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0`), i.e. the
medium start poses with the small gear in the hand, 16–56 mm from the small axle. Overlay per env: phase/state, gear z,
xy distance to the small axle, gear tilt, finger joint (scripted clips).

| # | File | Gear | Insertion | Release / opening | Seed | num_envs | Result |
|---|---|---|---|---|---|---|---|
| 1 | `1_FAIL_scripted_small3g_openInstant_rel0.333_seed1.mp4` | small, **3 g** | scripted | release at gear z ≤ 0.333, fingers open at once | 1 | 4 | **1/4 seated**: env 1–3 upright at release (tilt ≤ 0.2°), tip over 24–57° within 5 steps of the fingers opening, end on their side (~98°) |
| 2 | `2_scripted_small4.9g_openInstant_rel0.333_seed1.mp4` | small, 4.9 g | scripted | same as 1 | 1 | 4 | 4/4 seated |
| 3 | `3_SUCCESS_scripted_small4.9g_openRamp0.5s_rel0.333_seed1.mp4` | small, 4.9 g | scripted | release at z ≤ 0.333, fingers open linearly 0.63 → 0 over 25 steps (0.5 s) | 1 | 4 | 4/4 seated |
| 4 | `4_FINAL_policy_small4.9g_model200_normalStart_seed1.mp4` | small, 4.9 g | **final policy model_200** | env auto release (band, tilt < 10°) + 0.5 s opening | 1 | 4 | 4/4 inserted by step ~43 |

Notes
- Clips 1–3 run in the new env with test-only overrides (env vars of `scripts/vid_small3ax.py`): `MASS`, `RAMP` (env opening
  ramp steps, 0 = at once), `NO_AUTO=1` + `--release_z 0.333` (scripted release as in the 11-25 tests instead of the env's
  auto release). No env/code change.
- Clip 2: with 4.9 g the instant opening failed only 2/63 in the 11-25 test (61/63); in 4-env runs with seeds 1–6 it was
  4/4 every time, so this clip shows a success. The 3 g failure (clip 1) was 2–4 of 4 in every seed tried (1–6).
- In clip 4 the overlay says "HELD" until the grasp check ends: the gear is already seated (z 0.300) while the fingers are
  still opening over 0.5 s.
- Checkpoint: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_18-11-10_place_small3ax_scratch/model_200.pt`.

Reproduce (from the repo root, `<S>` = folder with `ur5_fk.py`, `small_start_poses.json`):
```
SEED=1 MASS=0.003  RAMP=0  NO_AUTO=1 python scripts/vid_small3ax.py --fk_dir <S> --target small --n 4 --release_z 0.333 \
  --eye 0.01 0.47 0.385 --lookat 0.01 0.62 0.335 --out 1.mp4        # clip 1 (MASS=0.0049 → clip 2; + RAMP=25 → clip 3)
SHELF_PLACE_LOWSTART_BAND_FRAC=0 python scripts/vid_policy.py --task Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0 \
  --checkpoint <run>/model_200.pt --seed 1 --num_envs 4 --eye 0.01 0.47 0.385 --lookat 0.01 0.62 0.335 --out 4.mp4
```
