# Large gear, all-RL chain (12-01)

`allrl_large_seed42_45.0pct.mp4`: 12 s episode, 25 fps (every 2nd sim step), 2×2 tiles.

**Chain:** CarryFix3 model_8800 (grasp + carry) → Reorient V3 model_10600 (stand up; hands over at the V3 range or after the 200-step budget) → InsertFromBridge model_5700 (insert, automatic release). No scripted stage.

- **5-seed success rate:** 45.0 % (seeds 42 / 7 / 123 / 1001 / 2002, 256 envs each).
- **This run:** seed 42, 256 envs, 44.1 % seated. The earlier evaluation run of the same seed also gave 44.1 %.

**Tiles** (picked from this run's own outcomes, `pipe_reorient.py --video_allrl`):

| tile | env | outcome |
|---|---|---|
| top left | 1 | seated |
| top right | 0 | failure: held at 31° in the hand, stood up (tilt 1°), but handed over 138 mm from the axle; the insertion policy does not recover it and the gear ends on the shelf |
| bottom left | 3 | seated |
| bottom right | 7 | seated |

**Overlays:**
- the stage label ("[1] 집기+carry [RL]" → "[2] 세우기 [RL]" → "[3] 삽입 [RL]", "자동 놓기" after the release);
- distance to the axle, tilt, height;
- the outcome line at the bottom of each tile.

**Camera:** wide view during grasp and carry, close-up on the axle after the hand-off.

**Reproduce:** `make_video.sh` (then the banner strip was redrawn on the frames to fit the full text and clock). Per-env data: `allrl_large_seed42.pt`.
