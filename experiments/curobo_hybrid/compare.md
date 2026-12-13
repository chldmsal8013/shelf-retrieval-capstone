| metric | cuRobo hybrid: model_8800 (to 5 cm lift) → cuRobo → model_5700 | all-RL: model_8800 → Reorient V3 → model_5700 |
|---|---|---|
| **seated (end to end), 3-seed mean** | **41.9 %** (40.2 / 45.3 / 40.2) | **46.2 %** (44.1 / 51.2 / 43.4) |
| hand-off reached (lift 5 cm / near the axle) | 95.6 % | 85.4 % |
| seated by in-hand at the hand-off 0–15° | 73.4 % (n 237) | 84.2 % (n 228) |
| seated by in-hand at the hand-off 15–30° | 50.0 % (n 226) | 64.2 % (n 190) |
| seated by in-hand at the hand-off 30–60° | 16.9 % (n 183) | 20.8 % (n 159) |
| seated by in-hand at the hand-off 60–° | 4.5 % (n 88) | 10.1 % (n 79) |
| cuRobo plan failures (of planned) | 125 / 733 {'IK impossible': 7, 'goal collision': 63, 'path (trajopt)': 52, 'joint range (goal)': 3} | - |
| shelf within 3 mm: middle segment / insertion (% of handed off) | 9.1 / 8.3 | 3.5 / 11.6 |
| drop termination | 6.4 % | 11.8 % |
| hand-off time p50 | 0.46 s | 1.54 s |
| middle segment duration p50 (cuRobo path + settle / Reorient to switch) | 6.16 s | 3.98 s |
| time to seated p50 / p90 (successes) | 7.12 / 7.96 s | 6.38 / 7.40 s |
| executed arm jerk in the middle segment: max p50 / p90, rms p50 (rad/s³) | 78 / 187, 5 | 7267 / 31388, 372 |

Hybrid only: path speed ×0.5; at the path end (of handed off) path completed 81.7 %, gear still held 93.2 % (of completed), REACHED (held, tilt < 10°, xy < 4 mm, z ± 1 cm) 75.3 %; held gears: xy p50 2.4 mm, tilt p90 0.6°; EE frame check (cuRobo FK vs sim) max 0.00 mm
