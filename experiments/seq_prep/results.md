## Step 1: layouts (gear centres, m; shelf-1 floor x 0.55-0.95 (back wall inner face), side walls inner face y +-0.405)

| layout | large | medium | small | edge gap L-M / M-S / L-S mm | min clearance side wall / back wall / floor front edge mm | centres in carry training window (x 0.72-0.78, y +-0.10) with +-5 mm jitter |
|---|---|---|---|---|---|---|
| A | (0.75, -0.095) | (0.75, 0.01) | (0.75, 0.095) | 49 / 50 / 148 | 279 / 169 / 169 | yes |
| B | (0.75, 0.095) | (0.75, -0.01) | (0.75, -0.095) | 49 / 50 / 148 | 279 / 169 / 169 | yes |
| C | (0.725, -0.08) | (0.775, 0.005) | (0.725, 0.09) | 43 / 63 / 128 | 294 / 150 / 144 | yes |

## Step 2: carry on the shared floor (CarryFix policies, 64 envs x seeds 42 / 7 pooled = 128 per cell)

Chain = large (medium + small on the floor) -> medium (small on the floor; medium / small start where the large stage left them) -> small. Solo = the same gear and start pose with nothing else on the floor. Hand-off = held (env grasp mask) within 3 cm xy of the axle.

| layout | gear | lifted solo / chain % | handed off solo / chain % | Δ hand-off (points) | start in training window and flat (chain) % |
|---|---|---|---|---|---|
| A | large | 79.7 / 82.0 | 67.2 / 61.7 | -5.5 | 100.0 |
| A | medium | 95.3 / 71.9 | 87.5 / 62.5 | -25.0 | 1.6 |
| A | small | 66.4 / 75.0 | 44.5 / 55.5 | +10.9 | 20.3 |
| B | large | 98.4 / 93.0 | 85.2 / 81.2 | -3.9 | 100.0 |
| B | medium | 93.8 / 79.7 | 78.9 / 73.4 | -5.5 | 0.8 |
| B | small | 59.4 / 61.7 | 44.5 / 48.4 | +3.9 | 89.8 |
| C | large | 96.9 / 92.2 | 91.4 / 85.2 | -6.2 | 100.0 |
| C | medium | 91.4 / 75.8 | 73.4 / 65.6 | -7.8 | 0.8 |
| C | small | 75.0 / 77.3 | 51.6 / 53.9 | +2.3 | 90.6 |

### Other gears during each stage (chain runs; displacement = start -> end of that stage)

| layout | stage (gear carried) | other gear | moved > 5 mm % | moved > 20 mm % | tipped (tilt > 30°) % | off the floor % | disp p50 / p90 mm | still in window and flat after the stage % |
|---|---|---|---|---|---|---|---|---|
| A | large | medium | 100.0 | 99.2 | 46.1 | 7.0 | 376 / 585 | 1.6 |
| A | large | small | 74.2 | 70.3 | 32.0 | 0.8 | 179 / 314 | 26.6 |
| A | medium | small | 30.5 | 28.1 | 11.7 | 3.1 | 1 / 175 | 20.3 |
| B | large | medium | 99.2 | 99.2 | 7.8 | 0.8 | 260 / 405 | 0.8 |
| B | large | small | 0.8 | 0.8 | 0.0 | 0.0 | 0 / 0 | 99.2 |
| B | medium | small | 9.4 | 8.6 | 3.9 | 0.8 | 1 / 1 | 89.8 |
| C | large | medium | 99.2 | 98.4 | 39.8 | 4.7 | 391 / 412 | 0.8 |
| C | large | small | 3.1 | 3.1 | 0.8 | 0.0 | 0 / 0 | 96.9 |
| C | medium | small | 6.2 | 4.7 | 6.2 | 0.0 | 1 / 1 | 90.6 |

### Whole carry sequence (same env through the three stages)

| layout | all three handed off (chain) % | product of solo hand-off rates % | product of chain per-stage rates % |
|---|---|---|---|
| A | 25.0 | 26.2 | 21.4 |
| B | 28.1 | 29.9 | 28.9 |
| C | 35.2 | 34.6 | 30.1 |

## Step 3: all-RL chain on the 3-axle base with gears already seated (256 envs x seeds 42 / 7 / 123)

| gear (seated already) | models | seated solo base % (per seed) | seated with gears on the base % (per seed) | Δ (points) | handed off solo / with % | switched upright (tilt ≤ 12) solo / with % | drop solo / with % |
|---|---|---|---|---|---|---|---|
| medium (large) | 2026-12-01_16-12-20_reorient_medium/model_14100.pt, 2026-12-01_20-40-21_insert_medium/model_8800.pt | 38.1 (37.1 / 44.9 / 32.4) | 37.2 (38.7 / 37.5 / 35.5) | -0.9 | 70.1 / 72.7 | 68.0 / 68.2 | 21.7 / 20.7 |
|  ↳ seated large disturbed | | max xy off axle p50/p90 0.1/1.8 mm | lifted > 10 mm 0.1 % | tilted > 10° 0.5 % | | | |
| small (large+medium) | 2026-12-01_04-20-42_reorient_v3/model_10600.pt, 2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt | 0.1 (0.4 / 0.0 / 0.0) | 0.0 (0.0 / 0.0 / 0.0) | -0.1 | 54.7 / 58.5 | 13.5 / 19.1 | 24.2 / 24.3 |
|  ↳ seated large disturbed | | max xy off axle p50/p90 0.1/2.2 mm | lifted > 10 mm 0.8 % | tilted > 10° 5.3 % | | | |
|  ↳ seated medium disturbed | | max xy off axle p50/p90 0.0/3.5 mm | lifted > 10 mm 3.0 % | tilted > 10° 12.4 % | | | |
