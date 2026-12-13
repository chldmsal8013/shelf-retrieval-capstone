# Grasp-FromPregrasp-Large: short grasp for the cuRobo hybrid (11-30)

Status: **paused.** The env and tools are built and smoke-tested. Training waits until CarryFix4 is done, by the user's change of
plan (CarryFix4 first).

## Env `Isaac-ShelfRetrieval-Grasp-FromPregrasp-Large-V0`

New class `UR5ShelfRetrievalGraspFromPregraspLargeEnvCfg`, subclassing CarryFix-Large, with new code in `mdp/grasp_pregrasp.py`.
Existing envs are unchanged.

- **Start (`reset_arm_pregrasp`).** DLS IK puts the EE point 10 cm above the gear root, gripper straight down, gripper open. Arrival error: ±5 mm in xy, ±5 mm in height, yaw ±30° (uniform).
  - I chose ±30° for yaw. The gear is nearly round, so yaw mainly changes which teeth the fingers land on.
  - The gear spawn range is unchanged (x ±3 cm, y ±10 cm, yaw ±0.26 rad).
  - Start IK error is 0.0 mm.
- **Observations and actions:** as CarryFix (44 / 7), so model_8800 loads as is.
- **Success (termination):** the gear is held and ≥ 5 cm above its start height for 10 consecutive steps.
  - "Held" means the grasp mask is on and the gear root is within 5 cm of the EE point.
- **Failure terminations (−5 each):**
  - Gear slid > 2 cm horizontally at any time before success. I applied this to the whole pre-success phase, not only while the gear is on the floor, so it can't be lifted a little and dragged.
  - Gear tilted ≥ 20° while within 2 cm of its start height (knocked over).
- **Rewards:**
  - kept: reaching, grasp hold (3), lift progress (5), lifted ≥ 5 cm (15), top-down approach (1), approach-speed cost, in-hand angle cost, below-floor cost, action rate, joint velocity;
  - success bonus 50 × (0.3 + 0.7·exp(−in-hand / 10°)), which is 50 at 0°, 23 at 15° and 17 at 30°;
  - all carry, peg, insertion and waypoint terms removed.
- **Episode 4 s (200 steps).** The scripted vertical grasp from the same start finishes at step ~152 (descend ~65, close 40, lift ~35, hold 10), so 200 steps is ~1.3× that, against 600 steps for the full carry.

## Smoke checks (done)

- **Scripted vertical grasp in this env** (64 envs, seeds 42 and 7):
  - success 100 %, in-hand angle at success 0.5–0.7°, pre-lift gear movement 2.4–2.5 mm (p50), success at step ~152;
  - the fingertips reach the floor with the EE ~32 mm above the gear root, the same as `shelf_diag/vgrasp.py`.
- **Reset after a success with the gear still in the hand:** the new gear did not move (0.0 mm, 0° tilt), so no contact carry-over kick.
- **20-iteration training smoke from scratch:** 44 obs / 7 actions, all terms active, ~14 s per iteration while sharing the GPU.
- **Proxy end-to-end (`grasp_pregrasp/pipe_grasp.py`), model_8800 as the grasp policy, 16 envs:**
  - Chain: grasp → scripted transit (the stand-in for cuRobo: up to z 0.45, then out to x 0.45) → bridge → scripted insertion.
  - Grasp 100 %, but 50 % drops after the transit and 12.5 % seated.
  - The transit and bridge with a gear in hand need work before the proxy number means much.

## Files

`grasp_pregrasp/eval_grasp.py` (rules on/off; policy or `scripted`), `monitor_grasp.py`, `pipe_grasp.py`, `smoke_*.out`.
