"""12-06: all-RL version of the three-gear demo stage (seq3_stage.py is left as it was and is only read here).
Same scene patch (seq3_patch.py: layout C, state hand-over between gears, base shifted per gear, taken-out gears, pushed / seated
records) on hybrid_pipe.py with HYB_MODE=rlonly: per gear carry (CarryFix RL) -> Reorient RL (upright) -> all-RL insertion -> auto
release; no cuRobo (the planner server is not started in rlonly mode). Command line as hpg rlonly (--after reorient_rl --reorient ...)."""
import os
assert os.environ.get("HYB_MODE") == "rlonly", "seq3_stage_rl.py is the all-RL stage: HYB_MODE=rlonly"
P = os.path.expanduser("~/shelf_retrieval/experiments/three_gears/seq3_stage.py"); src = open(P).read()
OLD = 'assert os.environ.get("HYB_MODE", "hybrid") == "hybrid" and os.environ.get("SEQ_GEAR")'
assert src.count(OLD) == 1, "seq3_stage.py changed"
src = src.replace(OLD, 'assert os.environ.get("SEQ_GEAR")')
exec(compile(src, P, "exec"), {"__name__": "__main__", "__file__": P})
