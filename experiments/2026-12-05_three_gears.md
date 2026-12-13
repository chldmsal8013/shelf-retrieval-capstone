# Three gears in one episode, cuRobo hybrid (2026-12-06)

Demo (user request 12-04). Layout C (zig-zag on the shelf-1 floor). Per gear: carry (CarryFix RL) → move + upright (cuRobo planner, the other gears as obstacle boxes) → insertion (RL) → auto release; adopted models (planner large v1-first, medium / small v2). Code: `experiments/three_gears/` (`seq3_stage.py`, `seq3_patch.py`, `plan_v2_obs.py`, order option `seq3_lib.sh`), report `seq3_report2.py`.

**Counting rule (12-05):** a gear counts as seated only if it is on its axle (xy < 2 mm, root z < 0.310, tilt < 10°) at the end of its own turn **and** still on its axle at the end of the episode. The first report also counted gears that were still held above the axle when their turn timed out and dropped onto it when the next turn reset the robot; those values are at the bottom.

**Simplifications (read before using the numbers):**
- **Base moves between gears:** every policy was trained with its own axle at (0, 0.62), so the 3-axle base is shifted per gear (gears on the base move with it).
- **No move back between gears:** the robot starts each gear at the carry start pose.
- **Dropped gears are taken out:** a gear not seated, not on the base and still in the hand or falling at the end of its turn is parked out of the scene.

"Pushed" = another gear moved ≥ 30 mm or its tilt changed ≥ 30° during that turn.

- **large 차례에 medium이 밀리는 시점 (12-05, 기존 seed 42 기록·영상으로 확인, GPU 미사용):** 확정하지 못함. 기록에는 최대 이동량만 있고 시점은 없음. env 14 영상에서는 RL 집기 구간(0–0.48 s) 중 집게가 large를 잡는 0.24–0.36 s에 medium이 가려졌다가 다른 자리에 보여 이 구간 접촉 가능성이 있으나, 카메라가 함께 움직여 단정할 수 없음. 밀린 방향(선반 안쪽 +x 약 14 cm, 축 쪽 +y 20–38 cm)은 이어지는 cuRobo 이동 방향(+y)과도 맞음. 확정하려면 다음 실행에서 다른 기어가 처음 3 cm 넘게 움직인 step을 기록해야 함.

## Order large → medium → small (K)

**Status:** 나머지 시드 완료 (seeds 42,7,123,1001,2002)

Seeds 42, 7, 123, 1001, 2002 (1280 episodes).

| gears seated (new rule) | 0 | 1 | 2 | **3** | mean count |
|---|---|---|---|---|---|
| % of episodes | 19.5 | 45.9 | 29.8 | **4.7** | 1.20 |

| seed | 3 of 3 | mean count |
|---|---|---|
| 42 | 3.5 % | 1.09 |
| 7 | 5.5 % | 1.22 |
| 123 | 7.4 % | 1.27 |
| 1001 | 3.1 % | 1.23 |
| 2002 | 3.9 % | 1.18 |

| turn | gear | seated (new rule) | single-gear hybrid (5 seeds) | failure stage of the failed ones (% of episodes) |
|---|---|---|---|---|
| 1 | large | 63.9 % | 57.3 % | 삽입 시간 초과 23.0, 집기 (들어 올리지 못함) 4.6, 놓은 뒤 실패 3.9, cuRobo 계획 실패 2.0, 떨어뜨림 1.8, 꽂은 뒤 다른 기어 차례에 밀려 빠짐 0.8 |
| 2 | medium | 36.9 % | 58.3 % | 삽입 시간 초과 34.6, cuRobo 계획 실패 11.2, 집기 (들어 올리지 못함) 8.1, 떨어뜨림 4.2, 앞 차례에서 선반 밖으로 밀림 2.7, 꽂은 뒤 다른 기어 차례에 밀려 빠짐 1.0, 자기 차례 안에서 꽂혔다가 빠짐 0.9, 놓은 뒤 실패 0.4 |
| 3 | small | 18.9 % | 31.7 % | 삽입 시간 초과 40.0, 집기 (들어 올리지 못함) 24.5, cuRobo 계획 실패 9.1, 떨어뜨림 5.9, 자기 차례 안에서 꽂혔다가 빠짐 0.9, 앞 차례에서 선반 밖으로 밀림 0.5, 놓은 뒤 실패 0.3 |

| during the turn of | pushed large | pushed medium | pushed small |
|---|---|---|---|
| large | – | 99.8 % | 3.0 % |
| medium | 9.6 % | – | 5.6 % |
| small | 3.6 % | 19.8 % | – |

## Order medium → large → small (K2)

**Status:** seed 42 (순서 비교용)

Seeds 42 (256 episodes).

| gears seated (new rule) | 0 | 1 | 2 | **3** | mean count |
|---|---|---|---|---|---|
| % of episodes | 28.9 | 38.7 | 28.5 | **3.9** | 1.07 |

| turn | gear | seated (new rule) | single-gear hybrid (5 seeds) | failure stage of the failed ones (% of episodes) |
|---|---|---|---|---|
| 1 | medium | 48.8 % | 58.3 % | 삽입 시간 초과 32.8, cuRobo 계획 실패 10.5, 떨어뜨림 3.1, 집기 (들어 올리지 못함) 3.1, 꽂은 뒤 다른 기어 차례에 밀려 빠짐 1.2, 자기 차례 안에서 꽂혔다가 빠짐 0.4 |
| 2 | large | 39.8 % | 57.3 % | 삽입 시간 초과 31.2, 집기 (들어 올리지 못함) 10.2, cuRobo 계획 실패 9.8, 놓은 뒤 실패 3.5, 앞 차례에서 선반 밖으로 밀림 3.1, 떨어뜨림 2.3 |
| 3 | small | 18.8 % | 31.7 % | 삽입 시간 초과 43.8, 집기 (들어 올리지 못함) 24.6, cuRobo 계획 실패 5.5, 떨어뜨림 4.3, 자기 차례 안에서 꽂혔다가 빠짐 1.2, 앞 차례에서 선반 밖으로 밀림 1.2, 놓은 뒤 실패 0.8 |

| during the turn of | pushed medium | pushed large | pushed small |
|---|---|---|---|
| medium | – | 65.6 % | 10.5 % |
| large | 15.2 % | – | 10.5 % |
| small | 9.0 % | 14.8 % | – |

## Orders side by side (new rule)

| | large → medium → small (seeds 42, 7, 123, 1001, 2002) | medium → large → small (seeds 42) |
|---|---|---|
| **mean count** | **1.20** | **1.07** |
| 0 of 3 | 19.5 % | 28.9 % |
| 1 of 3 | 45.9 % | 38.7 % |
| 2 of 3 | 29.8 % | 28.5 % |
| 3 of 3 | 4.7 % | 3.9 % |
| large seated | 63.9 % | 39.8 % |
| medium seated | 36.9 % | 48.8 % |
| small seated | 18.9 % | 18.8 % |
| large's turn pushed medium | 99.8 % | 15.2 % |
| medium's turn pushed large | 9.6 % | 65.6 % |
| large's turn pushed small | 3.0 % | 10.5 % |
| medium's turn pushed small | 5.6 % | 10.5 % |
| small's turn pushed large | 3.6 % | 14.8 % |
| small's turn pushed medium | 19.8 % | 9.0 % |

Product of the single-gear hybrid rates (independent stages): 10.6 % for 3 of 3.

Videos: `final_videos/final_1207/three_gears/`.

## 이전 기준(과대 집계)

Episode end only (the rule of the first report): a gear on its axle at the end of the episode counts, even if it was not seated at the end of its own turn.

**large → medium → small** (seeds 42, 7, 123, 1001, 2002): 0 / 1 / 2 / 3 of 3 = 14.3 / 44.2 / 35.5 / 6.0 %, mean 1.33; per gear large 74.7 %, medium 39.6 %, small 18.9 %; counted only by the old rule (not seated at its own turn end): large 138, medium 35, small 0 episodes.

**medium → large → small** (seeds 42): 0 / 1 / 2 / 3 of 3 = 26.2 / 38.7 / 30.5 / 4.7 %, mean 1.14; per gear medium 50.0 %, large 44.9 %, small 18.8 %; counted only by the old rule (not seated at its own turn end): medium 3, large 13, small 0 episodes.

