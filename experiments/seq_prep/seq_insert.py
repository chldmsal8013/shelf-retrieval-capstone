"""12-02 sequential-task readiness, step 3: the medium all-RL chain (CarryFix medium -> medium Reorient -> medium InsertFromBridge) on
the 3-axle base with a LARGE gear already seated on the large axle (and, with SEATED=large,medium for the small chain, both).

pipe_reorient.py is run unchanged (read and exec'd here) with three text insertions:
  1. after the BASE3AX block: one rigid object per seated gear (same USD / mass as its env), on its axle at seat height + 3 mm (it settles
     onto the axle in the first steps), dynamic (free to turn on its axle, as on the real base), yaw U(-180, 180) deg per reset;
  2. after each env.step: per env, the seated gears' largest xy offset from their axle, largest rise and tilt while the env is in its
     first episode;
  3. before pipe's own save: those numbers -> <out>_seated.pt.
Same command line as pipe_reorient.py (BASE3AX=1 BASE3AX_AXLE=<gear> required). SEATED=large (default) | large,medium."""
import os, sys, math
SRC = os.path.expanduser("~/shelf_retrieval/experiments/reorient/pipe_reorient.py")
s = open(SRC).read()
A1 = 'print("BASE3AX", bool(os.environ.get("BASE3AX"))'
A2 = "        obs, _, dones, _ = env.step(act)\n"
A3 = "if a.out: torch.save(dict(ro_succ="
for k in (A1, A2, A3): assert s.count(k) == 1, k
INJ1 = r'''
_SEATED = [x for x in os.environ.get("SEATED", "large").split(",") if x]
assert os.environ.get("BASE3AX"), "seq_insert.py needs BASE3AX=1"
from isaaclab.managers import EventTermCfg as _ETC, SceneEntityCfg as _SEC
import copy as _cp, isaaclab.envs.mdp as _emdp
_USD = {"large": ("factory_gear_large_centered.usd", 0.026), "medium": ("factory_gear_medium_centered.usd", 0.012), "small": ("factory_gear_small_centered.usd", 0.0049)}
_bx = cfg.scene.peg.init_state.pos[0] - _jc.PLACE_3AX_BASE_POS[0]  # base shift in x from the medium-at-(0, 0.62) position
_SEAT_XY = {}
for _nm in _SEATED:
    _oc = _cp.deepcopy(cfg.scene.object); _oc.prim_path = "{ENV_REGEX_NS}/Seated_" + _nm
    _oc.spawn.usd_path = _A + _USD[_nm][0]; _oc.spawn.mass_props.mass = _USD[_nm][1]
    _SEAT_XY[_nm] = (_jc.PLACE_3AX_AXLE_XY[_nm][0] + _bx, _jc.PLACE_3AX_AXLE_XY[_nm][1])
    _oc.init_state.pos = (*_SEAT_XY[_nm], _jc.PLACE_Z_SEAT + 0.003); _oc.init_state.rot = (1.0, 0.0, 0.0, 0.0)
    setattr(cfg.scene, "seated_" + _nm, _oc)
    setattr(cfg.events, "reset_seated_" + _nm, _ETC(func=_emdp.reset_root_state_uniform, mode="reset", params={
        "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (-3.14159, 3.14159)}, "velocity_range": {}, "asset_cfg": _SEC("seated_" + _nm)}))
print("SEATED gears", _SEATED, "at", _SEAT_XY, "z", _jc.PLACE_Z_SEAT + 0.003, flush=True)
'''
INJ2 = r'''        if t == 0:
            _SO = {_nm: e.scene["seated_" + _nm] for _nm in _SEATED}; _SXY = {_nm: torch.tensor(_SEAT_XY[_nm], device=dev) for _nm in _SEATED}
            _SM = {_nm: dict(xy=torch.zeros(N, device=dev), rise=torch.zeros(N, device=dev), tilt=torch.zeros(N, device=dev), z0=torch.zeros(N, device=dev), z_end=torch.zeros(N, device=dev)) for _nm in _SEATED}
        for _nm, _o in _SO.items():
            _p = _o.data.root_pos_w - O; _al = alive & ~dones.bool(); _m = _SM[_nm]
            if t == 5: _m["z0"][:] = _p[:, 2]  # settled seat height
            if t >= 5:
                _m["xy"] = torch.where(_al, torch.maximum(_m["xy"], (_p[:, :2] - _SXY[_nm]).norm(dim=1)), _m["xy"])
                _m["rise"] = torch.where(_al, torch.maximum(_m["rise"], _p[:, 2] - _m["z0"]), _m["rise"])
                _m["tilt"] = torch.where(_al, torch.maximum(_m["tilt"], tilt_deg(_o.data.root_quat_w)), _m["tilt"])
                _m["z_end"] = torch.where(_al, _p[:, 2], _m["z_end"])
'''
INJ3 = r'''if a.out:
    torch.save({_nm: {k: v.cpu() for k, v in _m.items()} for _nm, _m in _SM.items()} | dict(seated=_SEATED, seat_xy=_SEAT_XY), a.out[:-3] + "_seated.pt")
    for _nm, _m in _SM.items():
        print(f"SEATED {_nm}: settled z p50 {float(_m['z0'].median()):.4f} | max xy off axle p50/p90/max mm {float(_m['xy'].median())*1e3:.1f}/{float(_m['xy'].quantile(.9))*1e3:.1f}/{float(_m['xy'].max())*1e3:.1f} "
              f"| max rise p90 mm {float(_m['rise'].quantile(.9))*1e3:.1f} (> 10 mm {float((_m['rise'] > 0.01).float().mean())*100:.1f}%) | max tilt p90 {float(_m['tilt'].quantile(.9)):.1f} (> 10 deg {float((_m['tilt'] > 10).float().mean())*100:.1f}%)", flush=True)
'''
s = s.replace(A1, INJ1 + A1).replace(A2, A2 + INJ2).replace(A3, INJ3 + A3)
sys.argv[0] = SRC
exec(compile(s, SRC, "exec"), {"__name__": "__main__", "__file__": SRC})
