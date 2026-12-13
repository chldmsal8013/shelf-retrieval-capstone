# Auto-release condition sweep, large (2026-12-04)

User item ① (12-03), evaluation only. The auto release fires on the first step (after the grace steps) with the gear within 4 mm of the axle, root z in [lower bound, 0.340] and tilt < limit. Swept: tilt limit 10 / 15 / 20 deg x lower bound 0.326 (as before) / 0.318 (gear bottom 18 mm onto the axle; the fingertips reach the plate at root ~0.318). Everything else unchanged. Large all-RL (carry model_8800 → Reorient V3 → insertion model_5700) and large hybrid (cuRobo planner v2 + V2_V1FIRST=1, insertion model_9200), 256 envs × seeds 42 / 7 / 123 / 1001 / 2002. Runs: `experiments/day_1206/stage_G.sh` (wrapper `relsweep_pipe.py`, options REL_TILT / REL_ZMIN; defaults reproduce the old rule). 10° / 0.326 rows = the existing 12-03 results.

All values are % of episodes, except *seated given released* (% of released).

| method | tilt limit | z lower bound | **seated, 5-seed** | Δ vs 10° / 0.326 | per seed | drop (any) | drop before release | released | seated given released | released, not seated: tilted ≥ 10° | released, not seated: not tilted (bounced / beside) | never released, no drop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all-RL | 10° | 0.326 | **45.0 %** | – | 44.1 / 51.2 / 43.4 / 41.4 / 44.9 | 12.1 | 12.0 | 46.6 | 95.0 | 2.2 | 0.2 | 40.7 |
| all-RL | 15° | 0.326 | **49.8 %** | +4.8 | 48.0 / 57.0 / 46.1 / 48.0 / 50.0 | 12.3 | 11.9 | 54.7 | 90.9 | 4.1 | 0.9 | 33.3 |
| all-RL | 20° | 0.326 | **51.6 %** | +6.6 | 52.7 / 57.0 / 46.5 / 49.6 / 52.0 | 12.5 | 12.0 | 58.2 | 88.5 | 5.6 | 1.1 | 29.8 |
| all-RL | 10° | 0.318 | **46.7 %** | +1.7 | 46.9 / 52.7 / 43.8 / 43.8 / 46.5 | 12.2 | 12.0 | 48.7 | 95.3 | 2.1 | 0.2 | 39.0 |
| all-RL | 15° | 0.318 | **50.4 %** | +5.4 | 48.8 / 57.4 / 46.5 / 48.8 / 50.4 | 12.5 | 12.1 | 55.3 | 91.0 | 4.1 | 0.9 | 32.5 |
| all-RL | 20° | 0.318 | **51.6 %** | +6.6 | 52.7 / 57.0 / 46.5 / 49.6 / 52.0 | 12.4 | 11.9 | 58.3 | 88.5 | 5.6 | 1.1 | 29.8 |
| hybrid | 10° | 0.326 | **55.7 %** | – | 55.9 / 57.0 / 56.2 / 55.9 / 53.5 | 5.6 | 5.4 | 56.3 | 96.3 | 1.6 | 0.5 | 36.8 |
| hybrid | 15° | 0.326 | **61.2 %** | +5.5 | 62.1 / 62.5 / 59.4 / 62.1 / 60.2 | 5.5 | 5.0 | 63.8 | 95.0 | 2.8 | 0.4 | 30.5 |
| hybrid | 20° | 0.326 | **62.0 %** | +6.2 | 61.3 / 63.7 / 60.2 / 64.1 / 60.5 | 5.9 | 5.1 | 65.1 | 95.1 | 2.7 | 0.5 | 29.8 |
| hybrid | 10° | 0.318 | **56.7 %** | +1.0 | 57.4 / 55.9 / 58.2 / 56.6 / 55.5 | 5.7 | 5.5 | 57.7 | 96.1 | 1.6 | 0.6 | 35.5 |
| hybrid | 15° | 0.318 | **61.8 %** | +6.1 | 63.3 / 64.1 / 58.6 / 62.5 / 60.5 | 6.1 | 5.5 | 64.3 | 95.6 | 2.3 | 0.5 | 29.9 |
| hybrid | 20° | 0.318 | **62.4 %** | +6.7 | 63.7 / 63.3 / 60.5 / 63.3 / 61.3 | 5.9 | 5.1 | 65.5 | 95.2 | 2.6 | 0.5 | 29.4 |

Check that the wrapper with the defaults reproduces the old rule (10° / 0.326, seed 42, rerun): all-RL seed 42: 44.1 % through the wrapper vs 44.1 % existing; hybrid seed 42: 56.2 % through the wrapper vs 55.9 % existing.

Seated is counted at any step (xy < 2 mm, root z < 0.310). The hybrid's cuRobo plan failures end the env and count in the last column.
