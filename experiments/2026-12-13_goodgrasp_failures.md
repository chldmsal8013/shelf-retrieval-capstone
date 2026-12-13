# Straight grasps that still fail the insertion (2026-12-13)

Adopted chains of `experiments/day_1211` (5 seeds × 256 envs each), no new simulation. **Good grasp** = in-hand angle < 15° at the carry hand-off and the gear reached the insertion phase (hybrid: end of the cuRobo move; all-RL: Reorient switch). Contacts are the shelf monitor's geometric ones (within ~3 mm of the 3-axle base box, `peg_base`), counted only during the insertion phase. End state = last alive step: on the axle = xy < 3 mm.

| gear | chain | good grasps | seated | failed | gear never lifted (false hand-off) | lost from the hand before the insertion (transfer) | lost in the insertion phase | released by the auto rule, not seated | still held at the end (time-out) | drop termination |
|---|---|---|---|---|---|---|---|---|---|---|
| large | hybrid | 393 | 87 % | 53 (13 %) | 8 | 2 | 15 | 9 | 17 | 2 |
| large | all-RL | 379 | 87 % | 51 (13 %) | 0 | 6 | 12 | 6 | 27 | 0 |
| medium | hybrid | 394 | 88 % | 46 (12 %) | 23 | 1 | 17 | 1 | 3 | 1 |
| medium | all-RL | 133 | 81 % | 25 (19 %) | 0 | 3 | 15 | 2 | 3 | 2 |
| small | hybrid | 318 | 96 % | 12 (4 %) | 6 | 2 | 3 | 1 | 0 | 0 |
| small | all-RL | 317 | 98 % | 6 (2 %) | 0 | 2 | 4 | 0 | 0 | 0 |

Details (p10 / p50 / p90):

- large hybrid, released (9): xy from the axle [5.8, 12.3, 128.2] mm, tilt [9.7, 59.5, 89.7] deg, z [0.3, 0.3, 0.3] m
- large hybrid, still held at the end (17): xy from the axle [2.7, 3.4, 5.0] mm, tilt [6.1, 14.4, 23.4] deg, z [0.3, 0.3, 0.3] m
- large hybrid, slipped in the insertion phase (15): steps after the insertion start [18.6, 24.0, 53.6]
- large all-RL, released (6): xy from the axle [5.4, 15.0, 54.5] mm, tilt [0.0, 30.3, 113.4] deg, z [0.3, 0.3, 0.3] m
- large all-RL, still held at the end (27): xy from the axle [1.3, 2.0, 6.1] mm, tilt [1.7, 6.0, 169.0] deg, z [0.3, 0.3, 0.4] m
- large all-RL, slipped in the insertion phase (12): steps after the insertion start [17.2, 25.0, 91.5]
- medium hybrid, released (1): xy from the axle [16.2, 16.2, 16.2] mm, tilt [25.7, 25.7, 25.7] deg, z [0.3, 0.3, 0.3] m
- medium hybrid, still held at the end (3): xy from the axle [1.9, 1.9, 6.4] mm, tilt [1.8, 3.0, 61.4] deg, z [0.3, 0.3, 0.3] m
- medium hybrid, slipped in the insertion phase (17): steps after the insertion start [16.6, 24.0, 35.6]
- medium all-RL, released (2): xy from the axle [19.6, 33.6, 47.7] mm, tilt [28.0, 64.5, 101.1] deg, z [0.3, 0.3, 0.3] m
- medium all-RL, still held at the end (3): xy from the axle [4.5, 6.8, 9.0] mm, tilt [36.9, 41.8, 129.3] deg, z [0.3, 0.3, 0.4] m
- medium all-RL, slipped in the insertion phase (15): steps after the insertion start [23.2, 35.0, 99.8]
- small hybrid, released (1): xy from the axle [4.1, 4.1, 4.1] mm, tilt [40.5, 40.5, 40.5] deg, z [0.3, 0.3, 0.3] m
- small hybrid, slipped in the insertion phase (3): steps after the insertion start [16.2, 17.0, 27.4]
- small all-RL, slipped in the insertion phase (4): steps after the insertion start [21.5, 38.5, 47.1]

Note: the shelf monitor's gripper-to-base contact (within 3 mm) is 100 % in seated episodes too, so it is not used as a failure cause.

## Reading (2026-12-13)

- Straight grasps rarely fail: 2–4 % (small), 12–19 % (medium), 13 % (large) of them.
- **Slipping out of the fingers early in the insertion phase** (0.3–0.7 s after it starts, i.e. when the insertion policy starts moving
  the gear onto the axle) is the most common cause for medium (hybrid 17, all-RL 15) and second for large (15, 12): a hold problem of the
  gripper, not an aiming problem.
- **Large: stuck on the axle while still held** (hybrid 17, all-RL 27): within 2–3 mm of the axle but tilted 6–15° and not going down
  (a jam; the fingers let the gear tilt).
- **Hybrid only: false hand-offs** (medium 23, large 8, small 6 of 1280 episodes): the hand-off rule (grasp mask + gear 5 cm above its rest
  height) fired at ~0.3 s while the gear was never lifted; cuRobo then moved an empty hand. A bug in the hybrid hand-off trigger, not an
  insertion failure (medium about 1.8 %p of all episodes).
- Released by the auto rule but not seated: few (≤ 9 per chain).
