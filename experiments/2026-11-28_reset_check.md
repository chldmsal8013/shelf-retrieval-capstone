# Reset carry-over check (11-28)

Scripts and outputs: `reset_check/` (`reset_check.py`, `analyze.py`, `outcomes.py`, `outcomes.md`, `runs/`).

## Result

- **The bug.** In envs that start with the gear already in the hand, an episode that ended with the gear still gripped, at
  a different angle from the start pose, leaves PhysX finger–gear contacts behind.
  - Why: the reset writes new joint and gear poses, but the finger–gear contact pairs never separate, so PhysX keeps them
    with their friction anchors. On the first physics step the stale contacts kick the newly placed gear.
  - Measured: after a jammed 60° episode, the next 0° episode has the gear at **51° in the hand by step 5**, and scripted
    insertion falls from 96.9 % to 67.6 % (medium).
  - It is not the PhysX collision-stack overflow; the same happens with a stack large enough that nothing overflows.
  - In the large env the gear also starts 30° off, but scripted insertion still scores 99.6 % because it stands the gear
    back up.
  - Evidence: `runs/seq_*.out`, `runs/tr_*.out`.
- **CarryFix envs (medium, large, small) can't hit it.** Their reset opens the gripper and puts the gear on the shelf-1
  floor 11–14 cm from the fingertips, so no finger–gear contact survives a reset. In 1,700+ later episode starts after
  episodes that ended with the gear in the hand (62–84 % of them), the start state matched the fresh one exactly:
  - gripper joints within 0.00 rad;
  - finger link positions within 0.02 mm;
  - gear tilt 0°.
- **The 3-axle insertion envs (large, small) can hit it, but practically never do in normal running.**

  | run | episodes that ended with the gear in the fingers | affected starts |
  |---|---|---|
  | final models (model_3200, model_200), 3 seeds | 0 of 2,304 | 0 of 3,072 later starts (gear within 0.3° of the start pose at step 3) |
  | early checkpoints, stochastic actions (large model_500, small model_50) | 13 of 860 and 2 of 881 | 0 of 1,531 (max 1.9° in the hand at step 3) |

  - Untrained policies mostly drop the gear or put it down rather than ending jammed with it in the hand.
  - Training's `Latch/none` (29 % large, 63 % small) counts episodes that never *released*, not episodes ending with the
    gear still gripped at an odd angle.
  - **Estimated share of affected training episodes: under 1 %** (upper bound from the 1.5 % gripped endings at model_500).
    Most gripped endings leave the gear in roughly the start-pose grip, so the contacts don't kick.
- **Where it actually hurt.** My robustness test (`insert_robustness`) ran conditions back to back in one process and
  injected 60° tilts, which created many jammed endings. That's why it was rerun with one process per condition.
- **Reported numbers don't change.** Every reported eval already used fresh starts: the 3-axle eval takes one episode per
  env right after start-up, and the pipeline eval runs one episode per process.

## Re-evaluation of the final models, 3 seeds (42, 7, 123), 256 envs

Each run lasts 3 episode lengths with auto-reset as in training. "Fresh" is episode 0 (the reported eval setting);
"later" is every following episode. Details: `outcomes.md`.

| env (final model) | metric | fresh (3 seeds) | later (3 seeds) | later, after a gripped ending | gear > 2° off at step 3 (fresh / later) |
|---|---|---|---|---|---|
| CarryFix medium (4600) | reach (held within 3 cm of the axle) | 62.9 / 69.5 / 64.5 % | 62.5 / 64.9 / 59.8 % | 65.1 / 65.3 / 62.7 % | 0 / 0 % |
| CarryFix large (5700) | reach | 72.7 / 75.0 / 68.0 % | 75.0 / 67.7 / 72.5 % | 75.7 / 68.4 / 71.8 % | 0 / 0 % |
| CarryFix small (6500) | reach | 51.6 / 54.3 / 55.1 % | 49.5 / 53.3 / 54.3 % | 51.2 / 53.0 / 55.3 % | 11–14 % / 11–12 % (the policy tips the gear; same rate fresh and later) |
| 3-axle insertion large (3200) | seated | 100 / 100 / 100 % | 100 / 100 / 100 % | none | 0 / 0 % |
| 3-axle insertion small (200) | seated | 100 / 100 / 100 % | 100 / 100 / 100 % | none | 0 / 0 % |

- Fresh vs later differ by −7 to +5 points with no consistent sign, which is seed-to-seed noise. "Later" episodes slightly
  over-represent short episodes, because episodes still running when a run ends are not counted.
- Episodes that follow a gripped ending are not worse.

## Fix (new option, off by default)

`mdp.reset_held_at_pose(..., refresh_contacts=False)`:
- When `True`, the reset event stores the start state it wrote.
- `LatchedReleaseJointPositionAction.apply_actions` writes that state again (all 12 joints, zero velocity, gear pose and
  velocity) right before the 2nd physics substep of the new episode (decimation 2). By then the first substep has
  rebuilt the contacts from the new poses.
- To turn it on: `cfg.events.reset_held_low.params["refresh_contacts"] = True`.
- Files: `mdp/events.py`, `mdp/actions.py`.

| medium, scripted, collision stack 2**28, seed 42 | fresh 0° | 0° right after a jammed 60° episode |
|---|---|---|
| option off | 96.9 % | 67.6 %, gear at 51° in hand at step 5 |
| option on | 96.9 % | **97.7 %, gear at 0.1°** |
| no option: open the gripper and let the gear go before the reset (`TRANSITION=open`) | | 96.5 % |
| no option: move the gear 1 m away for one physics step before the reset (`far`) | | 96.5 % |
| no option: one physics step, then write the same state again (`rewrite`) | | 94.9 % |

- **Effect on existing results: none.**
  - The option is off by default, and with it off the stored state is never created, so `apply_actions` returns at once.
  - With it on, fresh starts are unchanged (96.9 %). Only starts after a gripped ending change, and those don't occur
    with the final models.
  - Training with it on would differ in under 1 % of episodes (above).
- **Caveat.** The option writes the stored start pose back after the first substep. A test script that changes the gear
  pose right after a reset (my tilt injection) gets that change overwritten and the stale-contact kick recreated (60°
  episode: 47.3 → 68.8 %, gear at 51°). Leave the option off for such tests and use one process per condition.
- **Recommendation.** Keep it off for the existing models. Turn it on in new held-start envs or fine-tunes that inject
  start perturbations through the reset (e.g. the robust insertion fine-tune plan).

## Choices I made

- **"Gear in the fingers at the end":** gear root within 5 cm of the EE point, and root z > 0.25 (CarryFix) or > 0.31
  (insertion: above the axle seat).
- **"Affected start":** gear more than 2° off the gripper axis (held starts) or tilted more than 2° (floor starts) at
  step 3. I also compared gripper joints and finger link positions in the wrist frame at steps 1 and 3 against the fresh
  starts.
- **Seeds and actions:** 3 seeds × 3 episode lengths per env, deterministic actions for the final models. The training
  estimate uses early checkpoints with stochastic actions instead of the logs.
- **CarryFix2 (next task):** the option belongs to the held-start reset event. CarryFix starts from the floor with the
  gripper open and isn't affected, so there is nothing to switch on there. I note this instead of forcing it on.
