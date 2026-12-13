"""12-09 regrasp v1 runner: scripts/curobo/hybrid_pipe.py unchanged (read + exec here) with experiments/regrasp/regrasp_patch.py applied to
the pipeline source it builds, just before it runs. Same command line and environment as hybrid_pipe.py, plus REGRASP=1 / REGRASP_DEG /
REGRASP_REL / REGRASP_MAX. Without REGRASP=1 it behaves as hybrid_pipe.py."""
import os, sys
HP = os.path.expanduser("~/shelf_retrieval/scripts/curobo/hybrid_pipe.py"); PT = os.path.expanduser("~/shelf_retrieval/experiments/regrasp/regrasp_patch.py")
h = open(HP).read(); anchor = 'sys.argv[0] = SRC\nexec(compile(s, SRC, "exec")'
assert h.count(anchor) == 1
h = h.replace(anchor, open(PT).read() + "\n" + anchor)
sys.argv[0] = HP
exec(compile(h, HP, "exec"), {"__name__": "__main__", "__file__": HP})
