# Small gear full pipeline with the small CarryFix policy: videos (11-27)

Both clips: 600 steps (12 s at 50 fps, the full episode), 1280×720, 4 envs in 2×2 tiles, seed 42, run with **256 envs**
(the same run as the eval; the 4 shown envs are picked from it). Pipeline: small CarryFix policy `model_6500`
(`Isaac-ShelfRetrieval-Place-CarryFix-Small-V0`) grasps the small gear in shelf 1 and carries it → scripted bridge to above
the axle → scripted insertion with the release opening ramped over 25 steps (`RAMP=25`). Overlay per env: stage, gear z,
xy distance to the axle, gear tilt, finger joint.

| # | File | Envs | Result |
|---|---|---|---|
| 1 | `1_SUCCESS_pipeline_small_carryfix_model6500_envs45-15-41-9_seed42.mp4` | 45, 15, 41, 9 | **4/4 seated**: handed off at step 49–71 with gear-vs-gripper angle 4°, 6°, 27°, 44°; released at step 349–367; end 0.3–1.7 mm from the axle, tilt 0° |
| 2 | `2_FAIL_pipeline_small_carryfix_model6500_envs16-7-2-1_seed42.mp4` | 16, 7, 2, 1 | **0/4**: env 16 and 7 handed off with the gear edge-on in the hand (89°, 78°); the insertion script cannot stand it up and ends 13–33 mm off with 17–19° tilt, never released. Env 2: gear lost before hand-off, `object_dropping` at step 350. Env 1: never handed off; gear left on its side in shelf 1 (time-out) |

Run result (all 256 envs, seed 42): handed off 56.2 %, **seated 23.4 %** (41.7 % of handed off), drop 18.0 %.
This is the same as the reference per-env eval `experiments/small_carry/diag/per_env_6500_s42_ramp.pt`; seated, termination
and hand-off step match it env for env.

Notes
- Camera `--eye -0.5 0.2 1.2 --lookat 0.45 0.3 0.3`. The default eye sits inside a neighbouring env's shelf when there are
  256 envs, so it was moved behind the robot. Shelf 1 is on the left of each tile and shelf 2 with the axle base is at the
  bottom.
- Checkpoint: `logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/model_6500.pt`.

Reproduce: `bash experiments/small_carry/video/run_video.sh`. It calls `experiments/small_carry/diag/pipeline_gear.py`
with `TASK=Isaac-ShelfRetrieval-Place-CarryFix-Small-V0 GEAR=keep RAMP=25 --seed 42 --num_envs 256 --show <envs> --video
<file>`, and `--fk_dir` = a folder with `ur5_fk.py`.
