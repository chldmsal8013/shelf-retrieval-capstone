"""12-03 user item ① (auto-release sweep, eval only): scripts/curobo/hybrid_pipe.py run unchanged (read + exec here), with one text
change in the experiments/reorient/pipe_reorient.py source it loads: the auto-release condition (5 copies of
"(g[:, 2] >= 0.326) & (g[:, 2] <= 0.340) & (tl < 10.0)") takes its z lower bound and tilt limit from the environment:
  REL_ZMIN  root z lower bound of the release band (default 0.326, as before)
  REL_TILT  tilt limit in degrees (default 10.0, as before)
xy < 4 mm, the band top 0.340 and the grace steps are unchanged. With both defaults the run is the same as hybrid_pipe.py.
Same command line and HYB_* variables as hybrid_pipe.py. Neither file is modified."""
import os, sys
HP = os.path.expanduser("~/shelf_retrieval/scripts/curobo/hybrid_pipe.py")
OLD = "(g[:, 2] >= 0.326) & (g[:, 2] <= 0.340) & (tl < 10.0)"
NEW = "(g[:, 2] >= _REL_ZMIN) & (g[:, 2] <= 0.340) & (tl < _REL_TILT)"
HEAD = "_REL_ZMIN = float(os.environ.get('REL_ZMIN', '0.326')); _REL_TILT = float(os.environ.get('REL_TILT', '10.0'))\n"
h = open(HP).read()
anchor = "s = open(SRC).read()\n"
assert h.count(anchor) == 1
h = h.replace(anchor, anchor + f"assert s.count({OLD!r}) == 5, 'release condition copies'\n"
              f"s = s.replace({OLD!r}, {NEW!r})\n"
              f"s = s.replace('with torch.inference_mode():\\n    for t in range(T):', {HEAD!r} + 'with torch.inference_mode():\\n    for t in range(T):', 1)\n"
              "print(f'RELSWEEP REL_ZMIN {os.environ.get(\"REL_ZMIN\", \"0.326\")} REL_TILT {os.environ.get(\"REL_TILT\", \"10.0\")}', flush=True)\n")
sys.argv[0] = HP
exec(compile(h, HP, "exec"), {"__name__": "__main__", "__file__": HP})
