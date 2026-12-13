"""12-04 three-gear demo (large -> medium -> small, layout C), one gear stage per call.

scripts/curobo/hybrid_pipe.py (HYB_MODE=hybrid) is run unchanged (read + exec here) with text insertions in it and in the
experiments/reorient/pipe_reorient.py source it loads. Neither file is modified. Use hybrid_pipe's command line (carry / insertion
of THIS gear, BASE3AX=1 BASE3AX_AXLE=<gear>, TASK=<gear's carry env>, GEAR=keep) plus
  SEQ_GEAR   the gear carried in this stage (= BASE3AX_AXLE)
  SEQ_STATE  previous stage's state file (none for the first stage: all three gears start at layout C)
  SEQ_OUT    this stage's state file (read by the next stage and by seq3_report.py)

Scene per stage: the 3-axle base is shifted so this gear's axle is at the carry / insertion target (0, 0.62), as every policy was
trained (same as the 12-02 sequential check, experiments/seq_prep). Gears lying on the base keep their place on the base (they move
with it); gears elsewhere keep their world pose. The robot starts each stage at the carry env's start pose (the move back between
gears is not simulated). Other gears are dynamic rigid objects. A gear that was not seated and at the end of its stage was still
near the gripper or moving (in the hand, falling, dropped mid-air) is taken out of the scene (parked on the ground behind the robot)
for the following stages.

cuRobo: the planner server is experiments/three_gears/plan_v2_obs.py (v2 + the other gears as boxes, live poses at planning time).

Saved to SEQ_OUT (per env, env frame of this stage): pose of each gear at the stage end, on_base / removed flags, base x, per other
gear the largest displacement (mm) and tilt change (deg) during the stage and pushed = displacement >= 30 mm or tilt change >= 30 deg,
seated_stage (this gear seated at any step, pipe's rule) and final_seated (each gear on its own axle at the stage end: xy < 2 mm,
root z < 0.310, tilt < 10 deg)."""
import os, sys
HP = os.path.expanduser("~/shelf_retrieval/scripts/curobo/hybrid_pipe.py")
assert os.environ.get("HYB_MODE", "hybrid") == "hybrid" and os.environ.get("SEQ_GEAR") and os.environ.get("SEQ_OUT")
h = open(HP).read()


def hrepl(old, new):
    global h
    assert h.count(old) == 1, old
    h = h.replace(old, new)


# cuRobo server with obstacles, obstacle boxes in each planning request
hrepl('("hybrid_plan_v2.py" if os.environ.get("HYB_PLANNER") == "v2" else "hybrid_plan.py")', '"../../experiments/three_gears/plan_v2_obs.py"')
hrepl("req = [dict(q=qa[k].cpu().numpy(), ge_pos=ge_p[k].cpu().numpy(), ge_quat=ge_q[k].cpu().numpy()) for k in range(len(ids))]",
      "req = [dict(q=qa[k].cpu().numpy(), ge_pos=ge_p[k].cpu().numpy(), ge_quat=ge_q[k].cpu().numpy(), obs=_sq_obs(int(ids[k]))) for k in range(len(ids))]")
# the pipe source edits run right after hybrid_pipe reads pipe_reorient.py (before its own insertions)
hrepl("s = open(SRC).read()\n", "s = open(SRC).read()\nexec(open(os.path.expanduser('~/shelf_retrieval/experiments/three_gears/seq3_patch.py')).read())\n")
sys.argv[0] = HP
exec(compile(h, HP, "exec"), {"__name__": "__main__", "__file__": HP})
