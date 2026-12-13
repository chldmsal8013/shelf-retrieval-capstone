# cuRobo hybrid (large): RL grasp → cuRobo move + upright → RL insertion (12-02)

Status:
- **Daytime part done** (cuRobo only, no Isaac Lab): hand-off definition, goal pose, planner, proxy dry run.
- **Evening part done** (12-02 07:05–07:31, right after the night queue (05:36) and the 3-layout check (06:44)).
  - The first attempt (06:47) was stopped and fixed: the real hand-off states could not be planned (see "Fix" below).
- Results go to `curobo_hybrid/` and `final_videos/hybrid_large/`.

Pipeline: grasp [RL, model_8800, stops when the gear is held and 5 cm off the floor] → move + upright [cuRobo] → insertion [RL, InsertFromBridge model_5700] → release [auto rule, unchanged].

No code / env / model change. New files only, in `scripts/curobo/`:

| file | what |
|---|---|
| `hybrid_plan.py` | the planner (goal pose, IK, path, failure reasons); offline mode on recorded or proxy states; planning server mode. Runs in its own process with `PYTHONPATH=~/curobo_pydeps`, so cuRobo is never imported into Isaac. |
| `hybrid_pipe.py` | runs `pipe_reorient.py` unchanged (read + exec) with text insertions. Modes: `record` (lift hand-off states), `hybrid` (cuRobo path in the scripted bridge's slot, then model_5700), `rlonly` (same metrics for the all-RL chain). |
| `analyze_hybrid.py` | the hybrid vs all-RL table |
| `run_evening.sh` | the evening order |
| `out/hybrid/` | the robot model with narrowed limits, proxy results |

## 1. Hand-off condition

- **Definition** (kept; see the fix below for the brake added after it): the first step in a model_8800 episode where the env grasp check passes (`_grasp_streaks["grasp"]` mask) **and** the gear root is ≥ 5 cm above its own rest height on the floor (gear z at step 3, per env).
- **Existing records cannot be used:** they are all at the old hand-off (gear within 3 cm of the axle at shelf 2), not at the lift. Recording the lift moment needs the sim, so it moves to the evening (`HYB_MODE=record`, pipe's own `RECORD_HANDOFF` recorder: all joints, gear pose, EE pose, in-hand angle).
  - Seeds 42 / 7 / 123, 256 envs, the same seeds as the evaluation.

## 2. cuRobo goal pose

- **Gear goal:**
  - **Position:** the gear root at the centre of model_5700's start states. The bridge-end median is (0.0001, 0.6197, 0.4778) m, which matches the Reorient target (0, 0.62, 0.479).
  - **Orientation:** gear axis vertical (pointing up, as the sim's tilt and seated tests require).
  - **Yaw about the axis is free:** 24 candidates, one every 15°, solved as one cuRobo goalset.
- **EE goal:** gear goal × (gear in EE)⁻¹, where gear in EE is the **actual in-hand pose** at the hand-off (sim EE and gear poses). The in-hand tilt is therefore taken into account exactly.
  - **EE frame check:** cuRobo FK of the sim joints matches the sim EE frame to 0.0 mm (protocol test on 4 recorded states).
- **IK and the wrist-3 branch:**
  - Seeds come from model_5700's training-start joints (half σ 0.05 rad, half σ 0.5 rad).
  - Wrist 3 is moved to the 2π branch nearest those starts. model_5700's arm frame is absolute, so a goal on the other branch would make it spin the wrist by 2π.
  - Of the solutions, the one closest to the training median is used.
  - Then `plan_cspace` runs from the hand-off joints to that goal.
- **Robot model:**
  - The closed-gripper robot from 11-30 (`build_closed.py`), with the gear attached as the same 22 spheres (USD size) at the actual in-hand pose.
  - The URDF limits of shoulder pan / lift are narrowed to the carry env's arm-action clip (pan −0.146 ± 120°, lift ≥ −95°), because the path is sent through that action term.
- **Scene:** the 11-28 boxes, with the 3-axle base box moved +55.5 mm in x (large axle at (0, 0.62)). The robot base vs ground gap (8 mm, constant) is not counted for the robot.
- **Tolerances:** 2 mm / 0.02, tighter than the default 5 mm, because model_5700's start states are within 4 mm of the axle.
- **Execution:**
  - Path interpolated at the env step (0.02 s), sent as arm joint targets through the carry env's action, gripper command closed.
  - Then 10 settle steps, then model_5700 exactly as in pipe's `bridge_rl` (absolute arm frame, auto release, grace 18).
  - A failed plan ends the env (counted as a failure).

## 3. Planning table

Evening: on the recorded lift states → `curobo_hybrid/plan_recorded.md`.

### Daytime dry run on proxy lift states

- **Grasp geometry:** real, from 400 model_8800 hand-off records.
- **Arm pose:** synthetic (gripper pointing down at the reset yaw ± 30°, gear root at a random spawn-window xy, 5 cm up, by IK).
- These are not the real lift states, so the table only shows that the pipeline works and where the limits are. Full table: `curobo_hybrid/plan_proxy400.md`.

| in-hand | n | plan success | main failure | plan time p50 | path p50 | goal inside model_5700's core joint box |
|---|---|---|---|---|---|---|
| 0–15° | 144 | 95.1 % | goal collision 6 | 0.14 s | 2.8 s | 94 % |
| 15–30° | 110 | 90.0 % | goal collision 8 | 0.14 s | 2.8 s | 92 % |
| 30–60° | 97 | 79.4 % | goal collision 19 | 0.14 s | 2.8 s | 79 % |
| 60°+ | 49 | 81.6 % | goal collision 5, path 4 | 0.12 s | 2.8 s | **5 %** |
| all | 400 | 88.2 % | goal collision 38, IK 2, path 7 | 0.14 s (p90 0.19) | 2.8 s (p90 3.2) | 80 % |

- **Goal collisions** (an IK solution exists without the scene) are the robot against the shelf-2 floor (33) or the base (5). To stand a gear held at a large in-hand angle upright, the wrist must go low or sideways at the goal height.
- **Path length:** p50 10 rad in joint space, 1.1 m for the EE. Most of the joint distance is wrist 3: the proxy start has wrist 3 ≈ 0 and model_5700's branch is ≈ 5.6.
  - Real lift states will differ: at the old hand-off model_8800's wrist 3 median is 2.3.
- **Clearance (sphere model):** gear < 3 mm from a box in 0.6 % of paths, robot in none. The closest boxes are the shelf-1 left wall and floor (backing out of shelf 1).
- **60°+ grasps plan, but only 5 % end inside model_5700's training joint box.** Expect the insertion to struggle there, as it did after the scripted bridge.
- **GPU:** the 400-state run took 78 s. A planning server holds 0.7–1.1 GB.

## 4–6. Evening run (`run_evening.sh`)

1. **Record** the lift states (3 seeds × 256 envs).
2. **Offline planning table** on them.
3. **Speed pilot** (64 envs, seed 42): path at plan speed vs ×0.5. Half speed is kept only if it seats ≥ 3 points more.
4. **Hybrid**, 256 envs × seeds 42 / 7 / 123.
5. **All-RL rerun** (model_8800 → V3 model_10600 → model_5700, V3-range switch, the 12-01 arguments) with the same added metrics.
6. **Table** → `curobo_hybrid/compare.md`:
   - success per seed and by in-hand bin;
   - cuRobo plan failures and reasons;
   - shelf within 3 mm (render-mesh monitor, shelf boxes only; middle segment vs insertion);
   - drop;
   - hand-off time, middle-segment duration, time to seated;
   - executed arm jerk in the middle segment.
7. **Video:** seed 42, 8 candidate envs from the seed-42 eval (seated first, then failures after the hand-off), 4 tiles picked from the video run.
   - Labels "[1] 집기 [RL]" → "[2] 이동+세우기 [cuRobo]" → "[3] 삽입 [RL]"; banner with the 3-seed success rate.
   - Output: `final_videos/hybrid_large/hybrid_large_seed42.mp4`.

## Judgement calls

- **Isaac Lab during the day:** never launched. Everything above the evening section is cuRobo only.
  - The cuRobo runs (about 3 min of GPU in total) were short. A second GPU process does slow the night queue's training while it runs (measured 12-01: 3.5 → 8.5 s per iteration), which is why they were kept brief.
- **In-hand bins:**
  - **Hybrid:** in-hand angle at the lift.
  - **All-RL:** at its own hand-off near the axle (as in all earlier tables).
  - The in-hand angle is set at the grasp and barely changes during the carry (11-26 diagnosis), so the bins are comparable.
- **"Gear axis vertical" means axis up**, as the sim's tilt and seated tests require. A gear held upside-down relative to the gripper therefore needs the wrist below the gear, which is where most goal collisions come from.
- **Planning is synchronous, so no sim time passes while planning.** The table reports plan time separately.
- **Shelf contact uses the existing render-mesh monitor** (3 mm). Base and axle contact during insertion is expected, so it is not counted.

## Fix after the first sim run (brake + escape)

The first record run showed the real hand-off is unlike the daytime proxy:

- **What model_8800 does:** it grasps and lifts within ~10 steps, then sweeps the gear up and toward +y along the shelf-1 left wall.
  - The grasp mask switches on at step ~22–24. The gear is then already ~20 cm up, at y ≈ 0.37, against the side wall (inner face at 0.405).
  - At that moment the arm moves at ~3.1 rad/s (joint speed limit) and the gear at ~1.1 m/s.
- **Planning failed:** offline planning on those states succeeded in only **5.4 %**. 87 % of the states were "start collision": the wrist_2 / gripper / gear spheres were up to 15 mm inside the left wall (sphere padding plus real wall contact).
- **cuRobo cannot skip this:** its graph planner rejects a colliding start, and there is no option to turn the check off.
- **Kept:** the hand-off definition, as asked.
- **Added, both in the new scripts only:**
  1. **Brake** (`hybrid_pipe.py`): at the hand-off, hold the hand-off joints with the gripper closed until max |qd| < 0.1 rad/s, capped at 25 steps.
     - In practice this takes 1–6 steps, and the in-hand angle barely changes.
     - The state after the brake goes to cuRobo. The brake is part of the "[2]" segment.
  2. **Escape** (`hybrid_plan.py`): if the start spheres are inside a box, gradient steps on the penetration move the joints out until every sphere is ≥ 3 mm from every box.
     - The escape moves the hand ~20–40 mm, on a cosine profile (peak 0.5 rad/s), before the planned path.
     - "start collision" now means the escape failed, which happened 0 times.
- **Effect:** offline plan success went from 5.4 % to **83.8 %**.
- **Archive:** the old outputs are in `curobo_hybrid/old_prebrake_0647/`.

## Results

### Step 3: planning on the recorded states (748 post-brake states, seeds 42 / 7 / 123)

| in-hand at the hand-off | n | plan success | main failures | goal in model_5700's core box |
|---|---|---|---|---|
| 0–15° | 241 | 92.5 % | goal collision 7, path 6 | 94.6 % |
| 15–30° | 229 | 86.9 % | goal collision 15, path 12 | 87.9 % |
| 30–60° | 178 | 72.5 % | goal collision 27, path 18 | 77.5 % |
| 60°+ | 100 | 76.0 % | path 15, goal collision 9 | 6.6 % |
| **all** | 748 | **83.8 %** | IK impossible 7, joint range (goal) 5, goal collision 58, start collision 0, path 51 | 78.3 % |

- **Goal collision is almost all the robot against the shelf-2 floor** (51 of 58). For large in-hand angles, an upright gear needs the wrist below it.
- **Plan time:** p50 0.07 s. **Path:** 3.0 s at plan speed (EE path 1.2 m).
- Full table: `curobo_hybrid/plan_recorded.md`.

### Steps 4–5: hybrid vs all-RL, 256 envs × seeds 42 / 7 / 123

| metric | **cuRobo hybrid** (model_8800 → cuRobo → model_5700) | all-RL (model_8800 → Reorient V3 → model_5700) |
|---|---|---|
| **seated, 3-seed mean** | **41.9 %** (40.2 / 45.3 / 40.2) | **46.2 %** (44.1 / 51.2 / 43.4) |
| reached the hand-off | 95.6 % (lift) | 85.4 % (near the axle) |
| seated, in-hand 0–15° | 73.4 % (n 237) | 84.2 % (n 228) |
| seated, in-hand 15–30° | 50.0 % (n 226) | 64.2 % (n 190) |
| seated, in-hand 30–60° | 16.9 % (n 183) | 20.8 % (n 159) |
| seated, in-hand 60°+ | 4.5 % (n 88) | 10.1 % (n 79) |
| cuRobo plan failures | 125 / 733 (17 %): goal collision 63, path 52, IK 7, joint range 3 | – |
| shelf within 3 mm, middle segment / insertion (% of handed off) | 9.1 / 8.3 % | 3.5 / 11.6 % |
| drop | **6.4 %** | 11.8 % |
| time to seated p50 / p90 | 7.12 / 7.96 s | 6.38 / 7.40 s |
| middle segment p50 | 6.16 s (brake + escape + path ×0.5 + settle) | 3.98 s (Reorient) |
| arm jerk in the middle segment, max p50 / p90 | **78 / 187 rad/s³** | 7267 / 31388 rad/s³ |

- **The hybrid is 4.3 points below all-RL** on the same seeds (41.9 vs 46.2 %). It is lower in every in-hand bin.
- **Where it loses (of handed off):**

  | stage | hybrid |
  |---|---|
  | plan ok | 83 % |
  | path completed | 81.7 % |
  | REACHED (held, tilt < 10°, xy < 4 mm, z ± 1 cm) | 75.3 % |
  | seated | 43.8 % |

  So **model_5700 seats only ~58 % of the gears cuRobo delivers upright and on target.** The insertion step is the main loss, not the planner.
  - Likely cause: the arm configurations and in-hand poses at the cuRobo goal are not the ones model_5700 was trained from. The arm is in the core box in 78 %, but it comes from the lift grasp, not from the scripted bridge's grasp history. This is not tested yet.
- **The hybrid's gains:**
  - fewer drops (6.4 vs 11.8 %);
  - ~90× smaller arm jerk;
  - more envs reach a hand-off (95.6 vs 85.4 %), since the carry part is short.
- **The hybrid's costs:**
  - 0.7 s slower per success, because the path runs at ×0.5 (chosen by the pilot: 42.2 vs 39.1 %, just over the +3-point rule);
  - more shelf contact in the middle segment (9.1 %), mostly the escape and passes near the left wall and ceiling.
- **Frame check:** cuRobo FK of the start joints vs the sim EE: 0.00 mm.

### Step 6: video

`final_videos/hybrid_large/hybrid_large_seed42.mp4`:
- 4 tiles, seed 42: envs 1 / 3 / 6 seated, env 0 a plan failure (goal collision, in-hand 35°);
- labels "[1] 집기 [RL]" → "[2] 이동+세우기 [cuRobo]" → "[3] 삽입 [RL]";
- banner "3시드 성공률 41.9% (40.2/45.3/40.2)".
- Stage [1] lasts only ~0.5 s, so it is brief in the video.

### Next steps (not started; for the user's decision)

- **Fine-tune model_5700 on cuRobo goal states** (record the post-path states, as was done for the bridge-end states). This attacks the 58 % insertion step, the hybrid's largest loss. It could be compared against the large neighbour fine-tune for the night slot.
- **Planner:**
  - add goal candidates with the gear yaw and wrist branch chosen away from the shelf-2 floor (63 goal collisions);
  - add more trajopt attempts (52 path failures).
  - Together that is worth up to ~+7 points of hand-offs.

