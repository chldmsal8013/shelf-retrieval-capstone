
## medium (model_4600), seeds [42, 7], 256 envs each, with ceiling

Funnel: lifted 85.4% | handed off 69.5% | seated 37.1% | object_dropping termination 19.9% | first loss (carry or bridge, out of hand >= 5 steps after a lifted grasp) 20.5%

**Where the gear is lost** (first loss position; drops = object_dropping termination position)

| | shelf1_inside | shelf1_exit | transit | near_shelf2 | total |
|---|---|---|---|---|---|
| first loss, during carry | 34 (33.7%) | 40 (39.6%) | 12 (11.9%) | 15 (14.9%) | 101 |
| first loss, during bridge | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 4 |
| drop termination | 0 (0.0%) | 28 (27.5%) | 52 (51.0%) | 22 (21.6%) | 102 |

Never lifted (no grasp): 75 (14.6%).

**Shelf contacts** (rising-edge events; % of envs with >= 1 event in that phase; edge = within 1.5 cm of 2+ faces)

| part | group | phase | envs | events | edge share | typical point (x, y, z) |
|---|---|---|---|---|---|---|
| shelf_floor | gripper | before lift | 100.0% | 4065 | 3% | (0.83, 0.15, 0.20) |
| shelf_left_wall | gripper | before lift | 98.0% | 1521 | 16% | (0.84, 0.41, 0.25) |
| shelf_left_wall | gear | before lift | 79.3% | 981 | 36% | (0.91, 0.40, 0.22) |
| shelf_back_wall | gear | before lift | 52.7% | 917 | 52% | (0.95, 0.34, 0.21) |
| shelf_back_wall | gripper | before lift | 47.5% | 945 | 0% | (0.95, 0.31, 0.26) |
| peg_base | gear | bridge/insert | 36.3% | 188 | 3% | (0.01, 0.61, 0.35) |
| peg_base | gripper | bridge/insert | 35.2% | 183 | 16% | (0.01, 0.60, 0.35) |
| shelf_ceiling | gripper | carry | 34.8% | 201 | 63% | (0.56, 0.36, 0.85) |
| shelf_left_wall | gear | carry | 29.3% | 218 | 30% | (0.59, 0.40, 0.79) |
| shelf_left_wall | arm | before lift | 24.8% | 133 | 6% | (0.65, 0.40, 0.60) |
| shelf_left_wall | gripper | carry | 18.4% | 98 | 82% | (0.55, 0.40, 0.75) |
| shelf_left_wall | arm | carry | 9.8% | 50 | 16% | (0.59, 0.40, 0.67) |
| shelf2b_floor | gear | after loss | 6.1% | 40 | 5% | (-0.01, 0.68, 0.30) |
| shelf_ceiling | gear | carry | 3.5% | 18 | 61% | (0.56, 0.38, 0.85) |
| shelf_right_wall | gear | before lift | 2.9% | 24 | 21% | (0.69, -0.40, 0.22) |
| peg_base | gear | after loss | 2.7% | 15 | 33% | (0.01, 0.61, 0.35) |
| shelf2b_floor | gear | bridge/insert | 2.5% | 13 | 0% | (0.01, 0.62, 0.30) |
| shelf_right_wall | gripper | before lift | 2.3% | 59 | 0% | (0.84, -0.40, 0.29) |
| shelf2b_floor | arm | bridge/insert | 2.3% | 12 | 0% | (0.16, 0.72, 0.30) |
| shelf2b_floor | gear | before lift | 2.1% | 15 | 13% | (0.11, 0.75, 0.30) |

**Episodes with vs without shelf-1 contact** (among lifted envs)

| group | envs | in-hand at lift p10/50/90 (°) | handed off | in-hand at hand-off p10/50/90 (°) | in-hand change lift→hand-off p50 (°) | hand-off in-hand <= 15° | lost in carry/bridge | seated |
|---|---|---|---|---|---|---|---|---|
| touched shelf 1 during carry | 225 | 3/13/49 | 75.1% | 5/31/78 | +14 | 26.0% | 28.4% | 48.0% |
| no shelf-1 contact during carry | 212 | 21/45/85 | 83.5% | 20/44/88 | -0 | 4.5% | 19.3% | 36.3% |
|   of which: ceiling touched during carry | 183 | 3/12/37 | 78.1% | 5/31/75 | +18 | 26.6% | 24.6% | 51.9% |
| gripper/arm touched ceiling or walls before lift | 434 | 4/30/75 | 79.5% | 9/40/84 | +0 | 15.1% | 23.5% | 42.4% |
| no gripper/arm ceiling/wall contact before lift | 3 | 4/7/45 | 33.3% | 57/57/57 | +53 | 0.0% | 100.0% | 33.3% |
| gear pushed against a wall before lift | 384 | 7/34/78 | 78.6% | 17/44/86 | +0 | 7.9% | 24.5% | 38.0% |
| gear never touched a wall before lift | 53 | 2/5/24 | 83.0% | 2/12/40 | +0 | 63.6% | 20.8% | 73.6% |

First losses with a shelf-1 contact in the 15 steps before: 59 of 105 (56.2%).

**Ceiling removed (same policy, same seeds)**

| | lifted | handed off | first loss | seated | in-hand at hand-off p50 | seated per seed |
|---|---|---|---|---|---|---|
| with ceiling | 85.4% | 69.5% | 20.5% | 37.1% | 40° | 36.3, 37.9 |
| no ceiling | 85.7% | 78.7% | 13.9% | 43.6% | 32° | 39.8, 47.3 |

## large (model_5700), seeds [42, 7], 256 envs each, with ceiling

Funnel: lifted 92.0% | handed off 72.9% | seated 48.2% | object_dropping termination 14.8% | first loss (carry or bridge, out of hand >= 5 steps after a lifted grasp) 13.3%

**Where the gear is lost** (first loss position; drops = object_dropping termination position)

| | shelf1_inside | shelf1_exit | transit | near_shelf2 | total |
|---|---|---|---|---|---|
| first loss, during carry | 30 (46.9%) | 9 (14.1%) | 22 (34.4%) | 3 (4.7%) | 64 |
| first loss, during bridge | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 4 |
| drop termination | 3 (3.9%) | 28 (36.8%) | 35 (46.1%) | 10 (13.2%) | 76 |

Never lifted (no grasp): 41 (8.0%).

**Shelf contacts** (rising-edge events; % of envs with >= 1 event in that phase; edge = within 1.5 cm of 2+ faces)

| part | group | phase | envs | events | edge share | typical point (x, y, z) |
|---|---|---|---|---|---|---|
| shelf_floor | gripper | before lift | 100.0% | 1867 | 0% | (0.80, 0.11, 0.20) |
| shelf_left_wall | gripper | before lift | 96.7% | 1139 | 1% | (0.80, 0.41, 0.27) |
| shelf_left_wall | gear | before lift | 79.1% | 861 | 22% | (0.88, 0.40, 0.24) |
| shelf_left_wall | gripper | carry | 66.0% | 362 | 8% | (0.65, 0.40, 0.54) |
| shelf_left_wall | arm | before lift | 63.1% | 348 | 2% | (0.66, 0.40, 0.58) |
| peg_base | gripper | bridge/insert | 47.9% | 245 | 39% | (0.01, 0.59, 0.35) |
| peg_base | gear | bridge/insert | 47.9% | 246 | 25% | (0.02, 0.60, 0.35) |
| shelf_back_wall | gear | before lift | 42.8% | 532 | 37% | (0.95, 0.36, 0.22) |
| shelf_left_wall | arm | carry | 26.4% | 142 | 23% | (0.62, 0.40, 0.60) |
| shelf_back_wall | gripper | before lift | 26.2% | 252 | 13% | (0.95, 0.31, 0.25) |
| shelf_left_wall | gear | carry | 21.3% | 110 | 5% | (0.84, 0.40, 0.54) |
| shelf_floor | gear | after loss | 3.5% | 56 | 4% | (0.82, 0.29, 0.20) |
| shelf_left_wall | gripper | after loss | 3.3% | 76 | 5% | (0.80, 0.41, 0.28) |
| shelf2b_floor | gear | bridge/insert | 3.3% | 17 | 0% | (0.02, 0.62, 0.30) |
| shelf_floor | gripper | after loss | 3.1% | 90 | 1% | (0.81, 0.29, 0.20) |
| shelf_left_wall | gear | after loss | 2.9% | 47 | 34% | (0.87, 0.40, 0.23) |
| shelf2b_floor | gear | after loss | 2.7% | 16 | 6% | (0.06, 0.66, 0.30) |
| shelf_left_wall | arm | after loss | 2.5% | 16 | 12% | (0.63, 0.40, 0.53) |
| shelf2b_floor | arm | bridge/insert | 2.1% | 11 | 0% | (0.14, 0.68, 0.30) |

**Episodes with vs without shelf-1 contact** (among lifted envs)

| group | envs | in-hand at lift p10/50/90 (°) | handed off | in-hand at hand-off p10/50/90 (°) | in-hand change lift→hand-off p50 (°) | hand-off in-hand <= 15° | lost in carry/bridge | seated |
|---|---|---|---|---|---|---|---|---|
| touched shelf 1 during carry | 394 | 3/19/68 | 82.2% | 2/13/60 | +0 | 54.3% | 11.9% | 58.4% |
| no shelf-1 contact during carry | 77 | 12/45/88 | 62.3% | 9/41/74 | +0 | 20.8% | 27.3% | 22.1% |
|   of which: ceiling touched during carry | 9 | 54/88/90 | 0.0% | – | +nan | – | 66.7% | 0.0% |
| gripper/arm touched ceiling or walls before lift | 468 | 4/25/76 | 79.1% | 3/15/63 | +0 | 50.0% | 14.3% | 52.6% |
| no gripper/arm ceiling/wall contact before lift | 3 | 9/12/39 | 66.7% | 19/35/51 | +25 | 50.0% | 33.3% | 33.3% |
| gear pushed against a wall before lift | 388 | 4/32/78 | 75.8% | 3/23/69 | +0 | 43.2% | 15.5% | 45.6% |
| gear never touched a wall before lift | 83 | 2/9/38 | 94.0% | 2/8/36 | +0 | 75.6% | 9.6% | 84.3% |

First losses with a shelf-1 contact in the 15 steps before: 37 of 68 (54.4%).

**Ceiling removed (same policy, same seeds)**

| | lifted | handed off | first loss | seated | in-hand at hand-off p50 | seated per seed |
|---|---|---|---|---|---|---|
| with ceiling | 92.0% | 72.9% | 13.3% | 48.2% | 15° | 44.1, 52.3 |
| no ceiling | 93.4% | 74.4% | 11.7% | 49.8% | 17° | 46.9, 52.7 |

## small (model_6500), seeds [42, 7], 256 envs each, with ceiling

Funnel: lifted 67.0% | handed off 56.6% | seated 26.0% | object_dropping termination 19.7% | first loss (carry or bridge, out of hand >= 5 steps after a lifted grasp) 9.2%

**Where the gear is lost** (first loss position; drops = object_dropping termination position)

| | shelf1_inside | shelf1_exit | transit | near_shelf2 | total |
|---|---|---|---|---|---|
| first loss, during carry | 10 (26.3%) | 14 (36.8%) | 4 (10.5%) | 10 (26.3%) | 38 |
| first loss, during bridge | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 9 (100.0%) | 9 |
| drop termination | 0 (0.0%) | 43 (42.6%) | 40 (39.6%) | 18 (17.8%) | 101 |

Never lifted (no grasp): 169 (33.0%).

**Shelf contacts** (rising-edge events; % of envs with >= 1 event in that phase; edge = within 1.5 cm of 2+ faces)

| part | group | phase | envs | events | edge share | typical point (x, y, z) |
|---|---|---|---|---|---|---|
| shelf_floor | gripper | before lift | 100.0% | 10252 | 2% | (0.87, 0.34, 0.20) |
| shelf_back_wall | gripper | before lift | 67.0% | 3235 | 2% | (0.95, 0.34, 0.25) |
| shelf_left_wall | gripper | before lift | 66.8% | 4458 | 26% | (0.85, 0.40, 0.24) |
| shelf_back_wall | gear | before lift | 62.5% | 1398 | 69% | (0.95, 0.37, 0.21) |
| shelf_left_wall | gear | before lift | 61.5% | 1307 | 70% | (0.92, 0.40, 0.21) |
| shelf_left_wall | arm | before lift | 31.8% | 704 | 2% | (0.75, 0.40, 0.46) |
| peg_base | gripper | bridge/insert | 24.6% | 131 | 28% | (-0.00, 0.61, 0.35) |
| peg_base | gear | bridge/insert | 21.3% | 109 | 2% | (0.01, 0.61, 0.35) |
| shelf_left_wall | gripper | carry | 7.2% | 39 | 56% | (0.56, 0.41, 0.66) |
| peg_base | gear | before lift | 5.3% | 27 | 7% | (0.01, 0.61, 0.35) |
| shelf2b_floor | gear | after loss | 3.7% | 22 | 18% | (0.04, 0.61, 0.30) |
| shelf_floor | arm | before lift | 2.9% | 24 | 4% | (0.70, 0.19, 0.20) |
| shelf_ceiling | arm | before lift | 2.5% | 13 | 100% | (0.55, 0.09, 0.85) |
| shelf2b_floor | arm | bridge/insert | 2.1% | 11 | 0% | (0.17, 0.69, 0.30) |

**Episodes with vs without shelf-1 contact** (among lifted envs)

| group | envs | in-hand at lift p10/50/90 (°) | handed off | in-hand at hand-off p10/50/90 (°) | in-hand change lift→hand-off p50 (°) | hand-off in-hand <= 15° | lost in carry/bridge | seated |
|---|---|---|---|---|---|---|---|---|
| touched shelf 1 during carry | 44 | 40/67/89 | 68.2% | 41/67/87 | +0 | 3.3% | 27.3% | 15.9% |
| no shelf-1 contact during carry | 299 | 8/54/88 | 76.3% | 8/42/87 | -0 | 25.4% | 11.7% | 33.8% |
|   of which: ceiling touched during carry | 5 | 30/81/87 | 80.0% | 59/84/89 | +1 | 0.0% | 20.0% | 20.0% |
| gripper/arm touched ceiling or walls before lift | 258 | 28/63/89 | 68.2% | 19/57/88 | +0 | 6.8% | 17.1% | 15.1% |
| no gripper/arm ceiling/wall contact before lift | 85 | 4/13/77 | 96.5% | 4/13/74 | -0 | 57.3% | 3.5% | 81.2% |
| gear pushed against a wall before lift | 250 | 28/63/89 | 69.2% | 19/57/88 | -0 | 6.9% | 16.8% | 15.6% |
| gear never touched a wall before lift | 93 | 4/15/84 | 91.4% | 4/13/80 | -0 | 55.3% | 5.4% | 74.2% |

First losses with a shelf-1 contact in the 15 steps before: 10 of 47 (21.3%).

**Ceiling removed (same policy, same seeds)**

| | lifted | handed off | first loss | seated | in-hand at hand-off p50 | seated per seed |
|---|---|---|---|---|---|---|
| with ceiling | 67.0% | 56.6% | 9.2% | 26.0% | 42° | 23.4, 28.5 |
| no ceiling | 73.0% | 58.8% | 8.2% | 25.0% | 41° | 22.3, 27.7 |

## Share of the loss explained by the shelf

| gear | not seated | lost right after a shelf-1 contact | excess failures of carry-contact episodes (vs no-contact rate) | gain from removing the ceiling | excess failures of wall-pushed grasps (vs never-touched rate, upper bound) |
|---|---|---|---|---|---|
| medium | 322 | 59 (18.3%) | 0 (0.0%) | +33 envs (10.2%) | 137 (42.4%) |
| large | 265 | 37 (14.0%) | 0 (0.0%) | +8 envs (3.0%) | 150 (56.7%) |
| small | 379 | 10 (2.6%) | 8 (2.1%) | -5 envs (-1.3%) | 146 (38.7%) |
