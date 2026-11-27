# Final checkpoints and regenerating git-ignored assets (11-27)

Checkpoints (`logs/` is git-ignored) and the USD assets (`**/*.usd` is git-ignored) are not in the repository. This
file lists where the final checkpoints are on the training machine and how to rebuild each ignored asset.

## Final checkpoints

| Use | Task | Checkpoint | Result (doc) |
|---|---|---|---|
| Large gear insertion (low start, 3-axle base) | `Isaac-ShelfRetrieval-Place-LowStart-Large-3Axle-V0` | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_00-50-51_place_large3ax_scratch/model_3200.pt` | 100 % seated on 3 seeds (`2026-11-26_large_3axle.md`) |
| Small gear insertion (low start, 3-axle base) | `Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0` | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_18-11-10_place_small3ax_scratch/model_200.pt` | 100 % on 3 seeds, case c 100 % (`2026-11-26_small_3axle.md`) |
| Large gear grasp + carry | `Isaac-ShelfRetrieval-Place-CarryFix-Large-V0` | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_21-31-57_carryfix_large/model_5700.pt` | full pipeline 46.6 % seated, mean of 3 seeds (`2026-11-27_large_carry.md`) |
| Medium gear grasp + carry | `Isaac-ShelfRetrieval-Place-CarryFix-V0` | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_01-35-39_carryfix_medium/model_4600.pt` | full pipeline 35.5 % seated, mean of 3 seeds (`2026-11-27_large_carry.md`) |
| Small gear grasp + carry | `Isaac-ShelfRetrieval-Place-CarryFix-Small-V0` | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/model_6500.pt` | full pipeline 24.5 % seated, mean of 3 seeds (`2026-11-27_small_carry.md`) |

Related inputs:
- `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_00-00-00_carryfix_init/model_4123.pt`: model_4123 with the first layer
  widened from 41 to 44 inputs (zero columns for the gear-axis observation, Adam moments widened too), made by
  `experiments/large_carry/diag/widen_ckpt.py`. Both CarryFix runs were resumed from it.
- `~/locked_checkpoints/place_carry_holdorig_model_4123/model_4123.pt`: the original medium grasp + carry (41 inputs).
- `~/locked_checkpoints/place_lowstart_medium_model_325/`: medium insertion (single-axle peg).

## Git-ignored assets: how to rebuild

All outputs go to `source/shelf_retrieval/shelf_retrieval/assets/`. Each script runs headless through Isaac Lab
(`python scripts/<script>.py ...` in the Isaac Lab Python environment) and reads the Factory originals from the Isaac
Lab nucleus directory.

| File | Command | Used by |
|---|---|---|
| `factory_gear_large_centered.usd` | `python scripts/make_gear_centered.py --gear large` | large envs (GearBase large, LowStart-Large, Large-3Axle, CarryFix-Large) |
| `factory_gear_medium_centered.usd` | `python scripts/make_gear_centered.py --gear medium` | medium centred GearBase / Place envs |
| `factory_gear_small_centered.usd` | `python scripts/make_gear_centered.py --gear small` | LowStart-Small-3Axle, CarryFix-Small |
| `factory_gear_base_large_only.usd` | `python scripts/make_gear_base_single_axle.py --keep large` | GearBase large-only |
| `factory_gear_base_medium_only.usd` | `python scripts/make_gear_base_single_axle.py --keep medium` | GearBase medium-only; input of the next row |
| `factory_gear_base_medium_chamfer.usd` | `python scripts/make_gear_base_chamfer_peg.py` (defaults: axle r 3.25 mm, tip r 1.5 mm, chamfer 5 mm, top 45 mm) | Place peg (`PLACE_PEG_USD`) for Place-V0, LowStart, CarryTilt, CarryFix |
| `factory_gear_base_3axle_chamfer.usd` | `python scripts/make_gear_base_3axle_chamfer.py` (defaults: large -55.5 mm / small +35.5 mm from the medium axle, same axle as above) | LowStart-3Axle, Large-3Axle, Small-3Axle (`PLACE_3AX_BASE_USD`) |

Order: build `factory_gear_base_medium_only.usd` before `factory_gear_base_medium_chamfer.usd`. The other files are
independent.

The start-pose files (`place_lowstart_*poses.json`) are JSON and are committed. How each was recorded is noted next to
its constant in `config/ur5/joint_pos_env_cfg.py`.
