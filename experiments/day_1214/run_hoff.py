"""12-14 hybrid hand-off fix (user: "그래" to the 12-13 plan): scripts/curobo/hybrid_pipe.py unchanged (read + exec here) with its hand-off
rule made stricter. Original: hand off at the first step where the gear is held and 5 cm above its rest height. 12-13 analysis: in some
envs this fires at ~0.3 s while the gear is only flicked up, and it falls out during the brake (cuRobo then moves an empty hand).
New: the same condition must hold for HOFF_K consecutive steps (default 10, the same streak as the pipeline's lifted-grasp stat).
HOFF_K=1 gives the original rule. Same command line and environment as hybrid_pipe.py otherwise."""
import os, sys
HP = os.path.expanduser("~/shelf_retrieval/scripts/curobo/hybrid_pipe.py")
h = open(HP).read()
old = '"        newh = alive & (phase == 0) & held & (g[:, 2] >= _z0 + 0.05)  # 12-02 hybrid hand-off: held, gear 5 cm off the floor\\n"'
new = ('"        _hc = alive & (phase == 0) & held & (g[:, 2] >= _z0 + 0.05); _hs = torch.where(_hc, _hs + 1, torch.zeros_like(_hs)) '
       'if \'_hs\' in globals() else _hc.long(); newh = _hc & (_hs >= int(os.environ.get(\'HOFF_K\', \'10\')))  # 12-14: streak\\n"')
assert h.count(old) == 1, "anchor"
h = h.replace(old, new)
sys.argv[0] = HP
exec(compile(h, HP, "exec"), {"__name__": "__main__", "__file__": HP})
