# Insertion robustness: scripted vs RL insertion (11-27/28, eval only)

No env or code change. Test script: `insert_robustness/robust_eval.py`. Graphs: `insert_robustness/robustness_{medium,large,small}.png`. Table: `insert_robustness/summary.md`.

## Result

Success is the share of 256 envs seated, mean of seeds 42 and 7. The two seeds never differed by more than 7 points.

| | medium (model_325) scripted / RL | large (model_3200) scripted / RL | small (model_200) scripted / RL |
|---|---|---|---|
| tilt 0° | 99.2 / 97.5 | 99.6 / **100.0** | 100.0 / 100.0 |
| tilt 10° | 99.2 / **68.0** | 99.6 / **44.5** | 100.0 / **47.5** |
| tilt 20° | 100.0 / 45.5 | 100.0 / 1.0 | 99.2 / 48.2 |
| tilt 30° | 100.0 / 49.2 | 99.6 / 0.0 | 100.0 / 47.9 |
| tilt 45° | 99.4 / 29.1 | 99.6 / 0.0 | 97.1 / 45.5 |
| tilt 60° | **45.9** / 0.4 | **48.0** / 0.0 | **48.2** / 31.8 |
| axle error 1 mm | 99.2 / 96.5 | 99.4 / 99.8 | 99.8 / 99.0 |
| axle error 2 mm | 97.1 / 92.0 | 98.8 / 98.6 | 100.0 / **79.3** |
| axle error 3 mm | 87.1 / **63.7** | 98.4 / 94.5 | 99.2 / **54.3** |
| axle error 5 mm | **12.5 / 10.9** | **15.2 / 13.9** | **1.2 / 32.6** |

- **In-hand tilt.**
  - Scripted insertion handles up to 45° on every gear.
  - RL insertion breaks at 10°. With no tilt it matches scripted at 98–100 %, but the policy can't see the gear's orientation.
    - Its action 0 means "gripper vertical over the axle", so a gear tilted in the hand stays tilted.
    - The env's auto-release needs gear tilt < 10°, so it never opens the gripper.
- **The tilt direction decides almost everything.** Each env gets a random tilt direction (± about the finger axis). Forcing one direction gives:

  | case | + direction | − direction |
  |---|---|---|
  | medium, scripted, 60° | **100 %** | **0 %** |
  | large, RL, 10° | 77 % | 6 % |
  | small, RL, 10° | 99 % | 0 % |

  - The ~48 % values in the table are just the share of envs tilted the "good" way.
  - For RL in the good direction, the gear starts more tilted in the world (14–15° after 5 steps vs 8–9° in the other direction) and still succeeds. That suggests contact with the axle pushes it upright in the hand in one direction only. I didn't check the mechanism, nor why scripted fails every time at −60°.
  - Runs: `insert_robustness/sign/`.
- **Axle-position error.**
  - Both controllers hold up to 2 mm, except RL on small (79 % at 2 mm).
  - At 3 mm, RL drops on medium (64 %) and small (54 %). Scripted drops only on medium (87 %).
  - At 5 mm both fail on every gear (1–33 %). The auto-release gate trusts the believed axle position, so the gear is let go 5 mm off and lands on top of the axle. The scripted descent also centres on the wrong point.
  - Noise this large needs a sensing or search step. Neither policy nor script can fix it without one.
- **Earlier sweep numbers were wrong.**
  - The first sweep ran all conditions back to back in one process. After a 60° episode, the next episode starts with the gear about 50° in the hand, and scripted success fell from 99.6 % to 75.4 % (`check_obs.out`, `check_order_*.out`).
  - That sweep produced the dip at 1 mm of noise and RL 0° at 93 %. It is kept in `seq_contaminated/` and not used.
  - The final sweep (`run_fresh.sh`) starts **one fresh process per condition**: 3 gears × 2 seeds × 2 controllers × 10 conditions = 120 runs.
  - 28 small-gear runs first crashed at start-up from GPU out-of-memory (4 lanes). They were rerun with 3 lanes; the crash logs are `fresh/*.oom.out`.
  - The same carry-over may affect training and multi-episode evals. That is the next task (reset check).

## Setup

- **Start states.** Each policy's own low-start env with `SHELF_PLACE_LOWSTART_BAND_FRAC=0`: the normal start poses with the gear held above the axle, without the 30 % of training starts already in the release band.
  - medium: `Place-LowStart-V0`, `~/locked_checkpoints/place_lowstart_medium_model_325/model_325.pt`
  - large: `LowStart-Large-3Axle-V0`, `2026-11-26_00-50-51_place_large3ax_scratch/model_3200.pt`
  - small: `LowStart-Small-3Axle-V0`, `2026-11-26_18-11-10_place_small3ax_scratch/model_200.pt`, opening ramp as in its env
- **Tilt.** Right after reset, the gear is rotated by the given angle about the finger-closing axis, through the gear-axis point at the grip (EE) height. The direction (±) is random per env. After 5 steps the gear is still held at exactly the injected angle in every case.
- **Axle-position error.** The believed axle is the true axle plus a fixed offset of the given size, in a random direction per env and fixed for the episode. It is fed to:
  - the script's target;
  - the policy's command observation and its `peg_offset` observation;
  - the env's auto-release gate (`_peg` of the release action term).

  Success is always measured against the true axle: xy < 2 mm, root z < 0.310, tilt < 10°, alive at time-out.
- **Scripted insertion** is the same as the pipeline's `--after scripted`:
  - turn the gear axis vertical at up to 1.5° per step, using the measured gear orientation;
  - centre on the believed axle;
  - descend only when xy < 2 mm and tilt < 3°.

  It knows the gear's orientation; the RL policy doesn't. That is the main reason for the gap.
- The medium env's PhysX collision stack overflows at 256 envs ("contacts dropped"). I kept the env default because the locked 98.4 % result was measured that way; a larger stack gives RL 93 % at 0° tilt.

## 3. Plan: fine-tune RL insertion on "bridge end + tilt 0–60° + axle error"

As a new env, without touching the existing ones (e.g. `Place-LowStart-Robust-{Medium,Large,Small}-V0`).

| step | work | time |
|---|---|---|
| 1. Start-state bank | Save bridge-end states (arm joints, gear pose in the EE frame) from pipeline runs. The per-env files from `pipeline_gear.py` already hold most of this. Add the existing low-start poses. | 1 h (GPU 0.5 h) |
| 2. Reset event | Sample from the bank, then apply a tilt of 0–60° about the finger axis, both directions, using the same pivot as here. Add a fixed per-episode axle error of 0–3 mm in the observation and the release gate. Use a curriculum: start at 0–15° and 0–1 mm, and widen as success grows. | 2 h |
| 3. Observation | **Add the gear axis in the EE frame (3 values)**; without it the policy can't learn to stand the gear up. Warm start: load model_325/3200/200 and zero-pad the new first-layer inputs. | 1 h |
| 4. Action | The action range is small (0.1 rad/unit around one upright pose). Fixing a 60° tilt needs about 1 rad on the wrist. Options: a relative (delta) joint action, or scale 0.3 plus a wrist offset term. This changes what the action means, so expect 300–500 iterations of relearning. | 1 h |
| 5. Reward | Keep the insertion terms. Add a gear-uprightness term (−tilt) before the release band. | 0.5 h |
| 6. Smoke test | 30 iterations per gear, then check the tilt and noise curriculum. | 0.5 h (GPU) |
| 7. Training | About 4.2–5.3 s per iteration at 256 envs; 1500–2500 iterations per gear means **2–3.5 h per gear**. Running 3 gears back to back on one GPU means **7–10 h**. | 7–10 GPU-h |
| 8. Eval | This sweep (fresh process per condition) plus the full pipeline, 3 seeds. About 2 h for 3 gears with 4 lanes (3 for small). | 2 GPU-h |

- **Total:** about 6 h of setup plus about 11 GPU-h, so 1.5–2 days of wall time.
- **Expected result:** tilt up to 45° should come close to scripted. Gains above 60° and beyond 3 mm of noise are limited, because the edge-on grasp and the wrong release gate set the ceiling there.

## All-RL pipeline

- It is feasible only if insertion is fine-tuned on actual carry hand-off states, as above.
- It also needs the gear-axis observation, a wider or relative action, and tilt plus noise randomisation.
- The ceiling is set by grasp quality. 38–45 % of hand-offs hold the gear 30–90° off the gripper axis, and above 60° even the script fails.
- Following the shelf diagnosis (`2026-11-27_shelf_diag.md`), fixing the grasp first (no wall pushing, top-down) cuts the tilted hand-offs. That makes an all-RL pipeline more realistic.
- Estimate: the grasp fine-tune (2–4 h per gear) plus the insertion fine-tune (above) comes to about 12–18 GPU-h.

## Choices I made

- **Success** is measured on the last step before time-out, with no earlier termination; seating and then falling counts as failure.
- **Axle error** is a fixed bias per episode, not noise that changes every step, because a real pose estimate is biased per episode.
- **Tilt pivot:** I used the EE point. Pivoting at the finger-body origins, which sit about 115 mm up at the knuckles, threw the gear out of the hand.
- **Isolation:** every condition runs in its own process, because of the carry-over between episodes.
