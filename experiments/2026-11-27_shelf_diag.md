# How much of the carry loss is caused by the shelf? (11-27, test only)

No env or code change. All runs use test scripts in `experiments/shelf_diag/`, 256 envs, `action_rate` −0.005. Full tables are in
`shelf_diag/analysis.md` (made by `analyze.py`).

## Result

- **The shelf rarely knocks the gear out of the hand.** Losses that follow a shelf contact within 15 steps are 18 % of
  failures for medium, 14 % for large and 3 % for small. Removing the shelf-1 ceiling raises seated:
  - medium: 37.1 → 43.6 % (+6.5 points, about 10 % of failures);
  - large: 48.2 → 49.8 % (+1.6);
  - small: no gain (26.0 → 25.0).
- **Medium is the only gear where the ceiling clearly matters.** On the way out of shelf 1, the gripper hits the front lip of
  the ceiling in 35 % of episodes. In those episodes the gear's angle in the hand goes from 12° at lift to 31° at hand-off
  (median). Episodes without shelf contact keep the same angle.
- **The bigger factor is how the policies use the walls.** All three policies push the gear about 30 cm from where it spawns
  into the left wall or back corner of shelf 1 before grasping (75–89 % of lifted episodes).
  - These pushed grasps end up tilted in the hand and seat 16–46 % of the time.
  - Episodes where the gear never touched a wall seat 74–84 %.
  - If the pushed episodes seated at that rate, 39–57 % of all failures would go away. That is an upper bound, because the
    easy episodes may simply be the ones that didn't need a push.
- **The shelf does not force that push.** A scripted straight-down grasp inside shelf 1 works everywhere in the spawn
  range for all three gears:
  - the gear ends up 0.4–2° off the gripper axis, held in 256 of 256 envs;
  - the gripper stays at least 32 cm below the ceiling and the arm at least 22 cm;
  - nothing touches the walls, there are no IK failures and no joint limits are hit;
  - the result is the same with and without the ceiling.
- **Estimate.** The shelf's direct physical effect (ceiling or wall contacts during carry) explains about **10–18 %** of the
  medium loss, **3–14 %** of large and **0–3 %** of small. The wall-pushing grasp strategy accounts for up to **40–57 %**. That
  part comes from how the policy chose to grasp, not from the geometry, because a clean vertical grasp is open.

## 1. CarryFix policies in the full pipeline (with contact monitor)

Policies: medium `2026-11-27_01-35-39_carryfix_medium/model_4600`, large `2026-11-26_21-31-57_carryfix_large/model_5700`,
small `2026-11-27_10-26-51_carryfix_small/model_6500`. The pipeline is the same as for the videos and evals: policy grasp and carry, then scripted bridge, then scripted insertion. The small gear uses the 25-step opening ramp.
Seeds 42 and 7 are pooled (512 envs per gear). Script: `shelf_diag/pipeline_shelf.py` = `small_carry/diag/pipeline_gear.py` + monitor hooks.

**Contact monitor** (`shelf_monitor.py`). Points are sampled from the render meshes of the gripper (wrist_3 + all gripper links), the
arm (upper arm, forearm, wrist 1–2) and the gear, then checked against the shelf boxes. A contact means the distance is under 3 mm.
"Edge" means the closest point is within 1.5 cm of two box faces (lip or corner). Render meshes approximate the collision
shapes, so a contact here means "within about 3 mm". It is not a PhysX contact report.

**First loss** means the gear is out of the hand for 5 or more steps after a lifted grasp, during carry or an un-latched bridge.

| | medium | large | small |
|---|---|---|---|
| lifted grasp | 85.4 % | 92.0 % | 67.0 % |
| handed off | 69.5 % | 72.9 % | 56.6 % |
| first loss (carry or bridge) | 20.5 % | 13.3 % | 9.2 % |
| object_dropping termination | 19.9 % | 14.8 % | 19.7 % |
| **seated** | **37.1 %** | **48.2 %** | **26.0 %** |

### Where the gear is lost

Zones (env frame):

| zone | definition |
|---|---|
| shelf 1 inside | x > 0.55, \|y\| < 0.405 |
| shelf 1 exit | 0.40 < x ≤ 0.55 |
| near shelf 2 | y > 0.45, or within 15 cm of the axle |
| transit | everything else |

| first loss during carry | shelf 1 inside | shelf 1 exit | transit | near shelf 2 | n |
|---|---|---|---|---|---|
| medium | 34 % | **40 %** | 12 % | 15 % | 101 |
| large | **47 %** | 14 % | 34 % | 5 % | 64 |
| small | 26 % | **37 %** | 11 % | 26 % | 38 |

- Losses during the bridge (scripted) all happen near shelf 2: 4, 4 and 9 envs.
- The `object_dropping` termination fires where the gear reaches the ground. That is mostly shelf-1 exit or transit (27–43 % and 40–51 %), so its position shows where the gear fell, not where it slipped out of the hand.
- Most first losses (61–74 %) happen inside shelf 1 or at its opening: the gear slips just after the lift or on the way out.

### Contacts (share of envs with at least one contact in that phase)

| | medium | large | small |
|---|---|---|---|
| gripper on shelf-1 floor before lift | 100 % | 100 % | 100 % |
| gear pushed into left wall before lift | 79 % | 79 % | 62 % |
| gear pushed into back wall before lift | 53 % | 43 % | 63 % (69 % edge: back-left corner) |
| gripper on left wall before lift | 98 % | 97 % | 67 % |
| **gripper hits ceiling during carry** | **35 %** (63 % edge: front lip at x 0.55, z 0.85) | < 2 % | < 2 % |
| gear touches left wall during carry | 29 % (z ~0.8, near the opening) | 21 % | < 2 % |
| gripper touches left wall during carry | 18 % (82 % edge: lip) | 66 % (z ~0.54, inside) | 7 % (56 % edge) |
| peg base during insertion (gear / gripper) | 36 / 35 % | 48 / 48 % | 21 / 25 % |

### With and without shelf contact (lifted envs, both seeds)

| | envs | in hand at lift (p50) | in hand at hand-off (p50) | hand-off ≤ 15° | lost in carry/bridge | seated |
|---|---|---|---|---|---|---|
| medium, gripper hit ceiling during carry | 183 | 12° | **31°** | 27 % | 25 % | 52 % |
| medium, no shelf-1 contact during carry | 212 | 45° | 44° | 5 % | 19 % | 36 % |
| large, shelf-1 contact during carry | 394 | 19° | 13° | 54 % | 12 % | 58 % |
| large, no shelf-1 contact during carry | 77 | 45° | 41° | 21 % | 27 % | 22 % |
| small, shelf-1 contact during carry | 44 | 67° | 67° | 3 % | 27 % | 16 % |
| small, no shelf-1 contact during carry | 299 | 54° | 42° | 25 % | 12 % | 34 % |
| **medium, gear pushed into a wall before lift** | 384 | 34° | 44° | 8 % | 25 % | **38 %** |
| **medium, gear never touched a wall** | 53 | 5° | 12° | 64 % | 21 % | **74 %** |
| **large, pushed** | 388 | 32° | 23° | 43 % | 16 % | **46 %** |
| **large, never touched** | 83 | 9° | 8° | 76 % | 10 % | **84 %** |
| **small, pushed** | 250 | 63° | 57° | 7 % | 17 % | **16 %** |
| **small, never touched** | 93 | 15° | 13° | 55 % | 5 % | **74 %** |

- **Contact during carry doesn't mean failure.** For medium and large, episodes with a carry contact do *better* overall,
  because they are the ones with a good corner grasp that then rub the wall on the way out. The medium ceiling hit is the one
  contact that clearly costs: the gear starts at 12° in the hand and arrives at 31°.
- **What separates good and bad episodes is the grasp**, decided before the lift: pushing the gear into a wall gives a
  tilted grasp.

### Ceiling removed (`NO_CEIL=1`: `cfg.scene.shelf_ceiling = None` in the test script, same seeds)

| | lifted | handed off | first loss | seated (seed 42, 7) | in hand at hand-off p50 |
|---|---|---|---|---|---|
| medium with → without ceiling | 85.4 → 85.7 % | 69.5 → 78.7 % | 20.5 → 13.9 % | **37.1 → 43.6 %** (36.3/37.9 → 39.8/47.3) | 40° → 32° |
| large | 92.0 → 93.4 % | 72.9 → 74.4 % | 13.3 → 11.7 % | 48.2 → 49.8 % | 15° → 17° |
| small | 67.0 → 73.0 % | 56.6 → 58.8 % | 9.2 → 8.2 % | 26.0 → 25.0 % | 42° → 41° |

The policies were trained with the ceiling, so this is a lower bound on what a policy trained without a ceiling would gain.

## 2. Is a vertical grasp from above possible inside shelf 1?

Yes, for all three gears and all 256 spawn poses. Script: `shelf_diag/vgrasp.py`, results `vg2_*.json`, plus `vg_*.json`
with and without the ceiling.

**Method.**
- Start from the CarryFix env's reset pose (EE at (0.75, 0, 0.30), pointing down).
- IK goes to 10 cm above the gear centre with the gripper straight down, keeping the reset yaw.
- It then descends at 1.5 mm/step to 13 mm above the gear root, stopping early if the gripper comes within 4 mm of the floor.
- It closes for 40 steps, lifts 15 cm and holds for 30 steps.
- IK is DLS (damped least squares) through the env's own joint-position action (scale 0.5).

| | medium | large | small |
|---|---|---|---|
| ceiling clearance, gripper (min / p50) | 326 / 326 mm | 326 / 326 mm | 326 / 326 mm |
| ceiling clearance, arm (wrist 1–2, forearm) | 221 mm | 221 mm | 221 mm |
| side walls, gripper / arm (min) | 268 / 181 mm | 268 / 181 mm | 268 / 181 mm |
| back wall, gripper / arm (min) | 92 / 131 mm | 92 / 131 mm | 92 / 131 mm |
| IK position error (max) | 2 mm | 2 mm | 2 mm |
| joint-limit hits | 0 | 0 | 0 |
| joint tracking error on approach (p50 / max) | 2.1° / 5.9° | same | same |

- **Ceiling clearance.** The arm comes down from above in an elbow-up pose with the wrist about 0.5 m high. The highest arm point
  stays 22 cm below the ceiling at 0.85 m. The ceiling never limits the grasp.
- **Descent.** Every descent stops on the floor check (gripper within 4 mm of the shelf floor). The finger tips reach the
  floor before the EE point gets to 13 mm above the gear root. The grasp then closes at the lowest reachable height,
  32–38 mm between the gear centre and the EE point.

## 3. Scripted vertical grasp: tilt and success

| | medium | large | small |
|---|---|---|---|
| gear knocked over (> 10°) before closing | 0 % | 0 % | 0 % |
| gear tilt at close (p10/50/90) | 0.5 / 0.6 / 0.9° | 1.3 / 1.3 / 1.4° | 0.6 / 1.2 / 5.1° |
| gear vs gripper axis at close | 1.1 / 1.4 / 1.5° | 0.4° | 0.5 / 1.1 / 4.1° |
| **held 10+ cm up after the lift** | **256/256** | **256/256** | **256/256** |
| in hand ≤ 15° after the lift | 100 % | 100 % | 100 % |
| in-hand angle after the lift (p10/50/90) | 1.0 / 1.4 / 1.5° | 0.4° | 0.2 / 2.3 / 4.8° |
| **without the ceiling** | identical | identical | identical |

- In 56 of 256 envs (the spawns furthest back, x ≈ 0.77) the IK stops 4–10 mm short of the 15 cm lift target, so the
  script never reaches its "hold" phase. In all 56 the gear is in the hand, more than 10 cm up and within 15°. The first
  run (`vg_*.json`, "held after lift 78 %") counted these as failures. `vg2_*.json` checks every env at the end.
- For comparison, the policies at lift: in-hand p50 30° (medium), 25° (large), 63° (small), and 4–33 % of lifted
  grasps never reach hand-off.

## 4. Conclusion: what share of the loss is the shelf?

| | medium | large | small |
|---|---|---|---|
| failures (not seated, of 512) | 322 | 265 | 379 |
| lost within 15 steps after a shelf-1 contact | 59 (18 %) | 37 (14 %) | 10 (3 %) |
| gain from removing the ceiling | +33 (10 %) | +8 (3 %) | −5 (0 %) |
| **direct shelf effect (estimate)** | **10–18 %** | **3–14 %** | **0–3 %** |
| failures that would go away if wall-pushed grasps seated like the never-pushed ones (upper bound) | 137 (42 %) | 150 (57 %) | 146 (39 %) |

Where the remaining failures come from:

| gear | never lifted | lost in carry or bridge | the rest |
|---|---|---|---|
| medium | 15 % | 21 % | handed off but not seated: mostly tilted in the hand (44° p50), where the scripted insertion can't stand the gear up |
| large | 8 % | 13 % | same |
| small | 33 % | 9 % | same |

Notes:
- The **direct** effect is small except for medium's ceiling lip.
- The **indirect** effect is large: the pushed grasp produces the tilted in-hand gears that fail at insertion. But the shelf
  doesn't force the push, since a vertical top-down grasp has at least 22 cm of free space and gives about 1° tilt in the hand.
- So the fix is to change the grasp, not the shelf. Two options:
  - reward a top-down grasp without wall contact, or penalise gear–wall contact before the lift;
  - use a scripted or teacher vertical grasp, then a policy carry.
- For medium, a little extra clearance at the shelf-1 exit (or a penalty on gripper–ceiling contact) adds about 5–7 points.

## Choices I made (test only)

- Removing the ceiling only removes `shelf_ceiling`, the shelf-1 roof at z 0.85–0.87. The `shelf2_*` boxes above it (the second
  storey of the same rack) stay.
- I counted the gear resting on the shelf-1 floor as a contact only after the first lifted grasp.
- "Lifted grasp" means gear root z > 0.25, within 5 cm of the EE, for 10 or more steps.
- I used the vertical-grasp script's own IK through the env's arm action, so it can't use the gripper output the way the policy does. It always closes with action +1.
- The vertical-grasp runs used seed 42 only. The spawn poses are the env's reset distribution, and the results were identical across gears, so I didn't run a second seed.
