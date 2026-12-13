"""12-10 regrasp v2 runner: scripts/curobo/hybrid_pipe.py unchanged (read + exec here); its cuRobo server is swapped for
experiments/regrasp/plan_rg2.py (hybrid_plan_v2 + the "pose" request) and regrasp2_patch.py is applied to the pipeline source.
Same command line / environment as hybrid_pipe.py (HYB_PLANNER=v2), plus REGRASP2=1, RG_DEG, RG_FLAT, RG_GZ, RG_PRE, RG_OPEN."""
import os, sys
HP = os.path.expanduser("~/shelf_retrieval/scripts/curobo/hybrid_pipe.py"); PT = os.path.expanduser("~/shelf_retrieval/experiments/regrasp/regrasp2_patch.py")
h = open(HP).read(); anchor = 'sys.argv[0] = SRC\nexec(compile(s, SRC, "exec")'
old = 'os.path.expanduser("~/shelf_retrieval/scripts/curobo/" + ("hybrid_plan_v2.py" if os.environ.get("HYB_PLANNER") == "v2" else "hybrid_plan.py"))'
assert h.count(anchor) == 1 and h.count(old) == 1
h = h.replace(old, 'os.path.expanduser("~/shelf_retrieval/experiments/regrasp/plan_rg2.py")')
h = h.replace(anchor, open(PT).read() + "\n" + anchor)
sys.argv[0] = HP
exec(compile(h, HP, "exec"), {"__name__": "__main__", "__file__": HP})
