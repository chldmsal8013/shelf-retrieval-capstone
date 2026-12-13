# Regrasp v2b / v2c (2026-12-10): splitting the rotation did not help

Same setup as `2026-12-10_regrasp_v2.md` (small hybrid, adopted chain, 16 s). v2b: the gear is first lowered as held to one of 4 spots
(gear root 12 cm above rest, cuRobo), then rotated flat there (6 / 10 cm, 12 yaws). v2c: v2b with the rotation at 10 / 14 cm (RG_ROTZ=0.10).
v2a = the previous v2 (one cuRobo move straight to the flat pose). Code: `experiments/regrasp/regrasp2_patch.py` (v2b/c), `regrasp2_patch_v2a.py`.

| seed | baseline 16 s | v2a | v2b | v2c |
|---|---|---|---|---|
| 42 | 52.3 | 55.1 | 55.1 | 55.1 |
| 7 | 47.3 | 51.2 | 45.3 | 48.8 |
| 123 | 46.5 | 47.3 | 45.3 | 47.3 |
| 1001 | 42.6 | 46.9 | 46.5 | 44.1 |
| 2002 | 49.2 | 49.2 | 48.8 | 49.2 |
| **mean** | **47.6** | **49.9** | 48.2 | 48.9 |
| 확인용 1001/2002 | 45.9 | 48.0 | 47.7 | 46.7 |

| | v2a | v2b | v2c |
|---|---|---|---|
| gated envs | 392 | 378 | 398 |
| full regrasp | 50 | 17 | 14 |
| seated after a full regrasp | 47 | 13 | 11 |
| rotate plan IK failures | 195 | 218 | 204 |
| flat after the put-down | 83 / 154 | 60 / 118 | 52 / 152 |

The flat-pose IK failure does not depend on where or how high the gear is: with the in-hand grasp of these gears (in-hand ≥ 60°), the
EE pose that holds the gear axis vertical is mostly outside the reachable / collision-free set. Raising the put-down height makes the drop
longer and fewer gears land flat. Best variant stays v2a (+2.3 %p over the 16 s baseline). Log `experiments/regrasp/queue.log`.
