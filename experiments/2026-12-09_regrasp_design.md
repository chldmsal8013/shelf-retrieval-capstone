# Regrasp design: put the gear down and grasp it again when it arrives tilted (2026-12-09)

User request 12-09 ("1번 설계해줘"). Design only, nothing run yet.

## Why

After the 12-09 fits, the largest remaining failure is a gear handed over **60° or more off the gripper axis**. Insertion almost never
recovers from that, and earlier fixes did not touch this case: tilt rewards on the insertion, a longer episode, and the upright grasp
(small only).

5 seeds × 256 envs, adopted 12-09 chains:

| chain | episodes with 60°+ at the hand-off | seated when 60°+ | seated when 0–15° |
|---|---|---|---|
| small hybrid (FI_hybrid model_17500) | 31.0 % | 14.4 % | 90.3 % |
| medium hybrid (J_medium model_16500) | 19.5 % | 11.2 % | 84.7 % |
| large hybrid (E_large model_12500) | 12.3 % | 5.7 % | 82.7 % |
| small all-RL (R_small Reorient model_18800) | 24.0 % | 23.1 % | 94.4 % |

**Rough upper bound**, if a regrasp turns a 60°+ hand-off into an upright one with probability p, which then seats at about 0.9:

  gain ≈ (share 60°+) × (0.9 p − seated when 60°+)

With p = 0.6: small hybrid about **+12 %p**, medium about +8 %p, large about +6 %p. This is an estimate, not a measurement.

## What (first version: hybrid chain, scripted, small gear)

When the carry hands over a gear that sits 60° or more off the gripper axis, then:

1. **Put down (cuRobo):** plan with the gear attached, as the hybrid already does. Go to a free flat spot next to the 3-axle base, with
   the gear's lowest point about 1 cm above the surface, then open the gripper. Spot: on the base plate's empty side or on the shelf
   floor, at least 6 cm from the axles; chosen from the scene geometry.
2. **Settle:** wait about 0.5 s and read the gear pose.
   - Lying flat (tilt < 20°): continue.
   - On its edge or rolled away (more than 5 cm off the spot): give up the regrasp and log it as a failure stage.
3. **Top-down grasp (cuRobo + script):** pre-grasp 8 cm straight above the gear centre with the gripper axis vertical, go down, close the
   gripper, check the grasp (finger range as CarryFix small 0.50–0.70), lift 5 cm.
   - With the gear flat and the gripper vertical, the in-hand angle is close to 0°.
4. **Continue as now:** cuRobo carry and upright to the axle, then the insertion policy (fitted 12-09; 90 % seated at 0–15°).

Gate: in-hand angle at the hand-off ≥ 60° (one parameter; also try 45°).

**Why scripted and hybrid first:** the hybrid already has cuRobo with an attached gear and reads gear poses, so steps 1–3 are planner
calls plus a fixed grasp script. No new RL policy is needed to measure p. An all-RL regrasp (a learned put-down / re-grasp policy) is a
second step, and only if p turns out high.

## Implementation (new files only, as before)

- `experiments/regrasp/regrasp_patch.py`: text insertions into `scripts/curobo/hybrid_pipe.py` at load time, the same method as
  `three_gears/seq3_patch.py`. It adds the gate after the hand-off, the regrasp state machine (put down → settle → top-down grasp →
  lift), and per-env logs: regrasp tried, outcome, failure stage, time used.
- `experiments/regrasp/run_regrasp.py`: runs the patched pipeline with the usual command line, plus `REGRASP=1`, `REGRASP_DEG`,
  `REGRASP_SPOT`.
- Report: a compare.py table plus regrasp counts: tried, put down, flat, grasped, upright after the grasp, seated.

## Episode length (needs a decision)

A regrasp costs about 3–4 s (put down about 1.5 s, settle 0.5 s, grasp and lift about 1.5 s). With 12 s episodes, some late hand-offs
would run out of time.

Proposal: evaluate at **16 s for both the regrasp and the baseline**, so the gain is not just extra time. 12-07 data shows extra time
alone adds little (≤ 1 %p). Also report the 12 s numbers.

## Steps and GPU time (one sim at a time)

| step | what | GPU |
|---|---|---|
| 0 | put-down test: 16 envs, scripted put-down only. Do gears lie flat? Where do they end up? | ~10 min |
| 1 | full regrasp smoke test, 16 envs, video of 4 envs | ~15 min |
| 2 | small hybrid, seed 42, gates 60° / 45° | ~10 min |
| 3 | best gate, 5 seeds, with the 16 s baseline also at 5 seeds | ~40 min |
| 4 | if it helps: medium and large with the same settings (5 seeds each) | ~1.5 h |

Adoption rule as before: choose on 42 / 7 / 123, confirm on 1001 / 2002, adopt only if the 5-seed mean is higher (at the same episode
length).

## Risks

- **Gear lands on its edge or rolls** (small, light gear, 4.9 g): step 0 measures this first. If it happens often, lower the release
  height or put the gear down on its side with a short sideways push. That would be a second version.
- **Top-down grasp of a 22 mm gear:** the fingers can push it. Step 1 checks the grasp rate. If it is low, add a slower final approach.
- **Collisions with the axles or base:** the spot is at least 6 cm away, and cuRobo has the base and axles as obstacles, as in
  `plan_v2_obs.py`.
- **Insertion states change again:** after a regrasp the in-hand angle is near 0°, where the fitted insertion already seats 90 %. A
  refit is likely not needed at first.
