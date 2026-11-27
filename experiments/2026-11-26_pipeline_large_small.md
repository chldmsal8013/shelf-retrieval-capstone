# Full pipeline (floor grasp → carry → insert) for the large / small gear: investigation (11-26)

Investigation and tests only: no env/config/code change. Test copies of the pipeline script are in
`experiments/pipeline_large_small/` (`pipeline_gear.py`, `grasp_diag.py`) with all outputs.

## 1. How the medium full pipeline is built

`scripts/pipeline/full_pipeline.py` (notes sections 89–95, `experiments/2026-11-04_place_reward_draft.txt`). One episode of
`Isaac-ShelfRetrieval-Place-V0` (12 s): the gear lies flat on the shelf-1 floor, the robot starts at the pregrasp pose
(gripper open ~10 cm above the gear).

| Stage | What | Model | Success (256 envs, seed 42) |
|---|---|---|---|
| Floor grasp + carry | one RL policy grasps from the floor, leaves shelf 1, turns, carries to shelf 2 | `~/locked_checkpoints/place_carry_holdorig_model_4123/model_4123.pt` | env grasp 98 %, physical grasp 86–88 %, handed off 47–52 %, drops 23–24 % |
| Hand-off | gear held (env grasp mask) and within 3 cm (xy) of the peg | — | — |
| Bridge | 60-step joint move to the low-start pose, then 90 steps of closed-loop IK turning the **gear axis** vertical (≤ 1.5°/step) to (peg xy, z 0.48) | scripted (`ur5_fk.py`) | — |
| Insertion | scripted: centre (< 2 mm), descend to z 0.333, auto release (xy < 4 mm, z 0.326–0.340, tilt < 10°) | scripted (`--after scripted`, default). RL option `--after policy` = low-start model_325, worse (7.8–8.2 %) | **seated 21.9 % (s42) / 22.7 % (s7)** end to end |

- The insertion is limited by the in-hand angle the carry policy leaves: by gear-axis-vs-gripper angle at hand-off, seated
  0–15° 20/27, 15–30° 16/23, > 30° 20/82 (s42).
- Existing videos: `final_videos/2026-11-25_pipeline/` (`6_headline_env69_s42.mp4`, `_closeup`, `5_carry_model4123_env17_s42.mp4`,
  stage diagnostics). The script that rendered them is not in the repo or the scratchpad.

## 2. Policies for large / small

| | Floor grasp | Carry | Insertion |
|---|---|---|---|
| medium | model_4123 (grasp + carry in one policy) | same | scripted, or low-start model_325 |
| large | **none** (only GearBase-Large model_4650: pulls the gear off an axle in shelf 1, not a floor grasp) | **none** | Large-3Axle model_3200 (low start, gear already in hand) |
| small | **none** | **none** | Small-3Axle model_200 (low start) |

So for large and small only insertion policies exist.

## 3. Medium grasp + carry applied to large / small (gear USD + mass swapped, grasp range unchanged 0.30–0.70)

256 envs, seed 42, the full pipeline (model_4123 → bridge → scripted insertion) on Place-V0 (single chamfered peg; its axle
fits all three bores). "Physical grasp" = gear root ≥ 2 cm off the floor and within 5 cm of the EE point for ≥ 10 steps.
"Reach" = physically held within 3 cm (xy) of the peg = the hand-off condition (insertion-start vicinity).

| Gear (mass) | Env grasp mask | Physical grasp | Reach (≤ 3 cm) | Hand-off (env mask) | In-hand angle at hand-off p50 | Drops | Seated end to end |
|---|---|---|---|---|---|---|---|
| medium (12 g) | 98.0 % | 85.9 % | **49.6 %** | 51.6 % | 40° | 24.2 % | **21.9 %** |
| large (26 g) | 97.7 % | 86.7 % | **21.1 %** | 18.8 % | 80° | 33.6 % | **1.6 %** |
| large, hand-off on physical grasp | 96.5 % | 90.2 % | 21.9 % | 21.9 % | 82° | 37.9 % | 2.0 % |
| small (4.9 g) | 97.7 % | **34.8 %** | **7.0 %** | 7.0 % | 78° | 24.6 % | **0.8 %** |
| large at 12 g (mass test) | 95.7 % | 85.5 % | 17.6 % | 16.4 % | 85° | 33.2 % | 0.0 % |
| small at 12 g (mass test) | 96.1 % | 24.2 % | 5.5 % | 5.5 % | 89° | 29.3 % | 0.0 % |

Grasp phase (`grasp_diag.py`, first 80 steps, 256 envs): gear tipped onto its edge (tilt > 45° while still on the floor) /
lifted and in hand at step 80: medium 56 % / 55.5 %, large 91 % / 41 %, small 90 % / 9.4 %. Finger once settled
p10/50/90: medium 0.4/0.5/0.6, large 0.3/0.5/0.7, small 0.4/0.6/0.8 (0.8 = closed on nothing).

Videos (4 envs, 600 steps = full 12 s episode, seed 42, pipeline unchanged): `final_videos/pipeline_large_small/`
- `pipeline_large_mediumCarry4123_bridge_scriptedInsert_seed42.mp4`: 4/4 grasped, 2/4 handed off, 1 drop, 0 seated.
- `pipeline_small_mediumCarry4123_bridge_scriptedInsert_seed42.mp4`: 2/4 lifted, 1/4 handed off, 0 seated; by step 25 three of
  the four small gears stand on their edge next to the fingers.
(4-env statistics differ from 256-env ones; contact physics depends on the env count.)

## 4. Why it does not work

- **Small: grip geometry.** The medium policy brings the fingertips down where a 42 mm gear's rim would be; on the 22 mm
  small gear they hit it and stand it on its edge (90 % before any lift), and the fingers then close on nothing or on an
  edge-on gear. Physical grasp 35 % (medium 86 %). **The env grasp mask is misleading here**: 97.7 % "grasped" because it
  only checks finger 0.30–0.70 and a distance < 10 cm, which a partly closed gripper next to the gear passes.
- **Large: delivery and in-hand angle.** The grasp itself works (physical 87–90 %, fingers 0.27–0.60, so the 0.30–0.70 range
  is not the blocker: env mask 97.7 %). But 91 % are tipped edge-on first, the gear sits ~80° off the gripper axis (medium
  40°), drops rise to 34–38 % (medium 23–24 %) and only 21 % reach the peg. With an ~80° in-hand angle the bridge and the
  scripted insertion rarely line the gear up (seated 3/44 in the > 30° bin vs 20/82 for medium).
- **Mass is not the cause:** large and small at 12 g give the same or worse numbers.
- **Grasp check range:** not the cause for either gear (large's 0.27–0.30 tail only matters for the hand-off trigger:
  physical hand-off adds 3 points). Finger interference with the shelf was not separately measured; the large-gear drop
  increase during the carry is consistent with the 62 mm gear held edge-on striking the shelf, but this is not verified.

## 5. Alternatives and estimated work

| Option | What it takes | Estimated work | Expected result / risk |
|---|---|---|---|
| **(a)** retrain the medium grasp+carry for large / small | new Place-V0 variants (gear USD, mass, grasp range for large, likely a different pregrasp pose for small); fine-tune from model_4123 or train from the floor-grasp checkpoints; reward iterations as in the medium history | ~0.5 day setup + 1–2 days training/iteration **per gear**; the medium carry took ~3 weeks of iterations (11-04 → 11-25) | at best medium level (~50 % reach, ~20 % end to end). Small grasp needs a new approach geometry: high risk |
| **(b)** scripted (or cuRobo) grasp + carry, RL only for insertion | top-down grasp of the flat gear (known pose from sim), lift, joint-space waypoints out of shelf 1 and to above the axle (offline IK + collision checks exist: `scripts/pipeline/ur5_fk.py` in the repo; shelf collision model / route IK `ik_study.py`, `ik_route.json`, `ik_shelf2_height.py` only in the session scratchpad), hand-off at the low-start pose to the existing insertion policies (large model_3200, small model_200, medium model_325) | scripted: ~1–2 days for all three gears. cuRobo: installed (0.8.0, `~/IsaacLab/curobo`) but not used in this project yet; world model of the two shelves + integration ~+1–2 days | likely high: a top-down grasp gives the gear-axis-aligned, centred grasp the insertion policies were trained on (scripted insertion 63/63; policies 98–100 % from low starts). Caveat: grasp and carry are not learned |
| **(c)** insertion only for large / small, full pipeline only for medium | nothing new; videos exist (`final_videos/large_dev/`, `final_videos/small_dev/`, `final_videos/2026-11-25_pipeline/`) | ~1–2 h (picking/cutting clips) | consistent with what is learned today; medium full pipeline is ~22 % end to end, so the clip must be a selected episode |

Recommendation: (b) with scripted motion first (fastest route to full large/small videos, reuses the trained insertion
policies); (c) as a fallback if only learned components may be shown.
