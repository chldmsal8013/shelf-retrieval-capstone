"""12-14 experiment 2 (user: "그래" to the 12-13 plan): does a firmer / grippier hand stop the gear slipping out at the start of the
insertion? scripts/curobo/hybrid_pipe.py unchanged (read + exec here); after the scene is built and before the sim loop:
  GRIP_STIFF=<x>  multiply the finger_joint drive stiffness (17 in the env cfg) by x -> about x times the squeeze force at the same target
  GRIP_FRIC=<mu>  set static and dynamic friction of every robot shape and of the gear to mu (PhysX averages the two bodies' values)
Also takes run_hoff.py's HOFF_K (default 1 here = the original hand-off rule). Eval only; no policy was trained with these settings."""
import os, sys
HP = os.path.expanduser("~/shelf_retrieval/scripts/curobo/hybrid_pipe.py")
h = open(HP).read()
old = '"        newh = alive & (phase == 0) & held & (g[:, 2] >= _z0 + 0.05)  # 12-02 hybrid hand-off: held, gear 5 cm off the floor\\n"'
new = ('"        _hc = alive & (phase == 0) & held & (g[:, 2] >= _z0 + 0.05); _hs = torch.where(_hc, _hs + 1, torch.zeros_like(_hs)) '
       'if \'_hs\' in globals() else _hc.long(); newh = _hc & (_hs >= int(os.environ.get(\'HOFF_K\', \'1\')))  # 12-14: streak\\n"')
assert h.count(old) == 1, "hand-off anchor"; h = h.replace(old, new)
GRIP = r'''
_GS = float(os.environ.get("GRIP_STIFF", "1")); _GF = os.environ.get("GRIP_FRIC", "")
if _GS != 1.0:
    _jid = robot.find_joints("finger_joint")[0]; _st = robot.data.joint_stiffness[:, _jid].clone()
    print("GRIP finger_joint stiffness", _st[0].tolist(), "->", (_st[0] * _GS).tolist(), flush=True)
    robot.write_joint_stiffness_to_sim(_st * _GS, joint_ids=_jid)
if _GF:
    for _nm, _as in (("robot", robot), ("gear", obj)):
        _v = _as.root_physx_view; _m = _v.get_material_properties()
        print("GRIP", _nm, "material (static, dynamic, restitution) before", _m[0, 0].tolist(), flush=True)
        _m[..., 0] = float(_GF); _m[..., 1] = float(_GF); _v.set_material_properties(_m, torch.arange(_v.count))
        print("GRIP", _nm, "material after", _v.get_material_properties()[0, 0].tolist(), flush=True)
'''
anchor = 'sys.argv[0] = SRC\nexec(compile(s, SRC, "exec")'
assert h.count(anchor) == 1, "exec anchor"
inj = ('_LOOP = "with torch.inference_mode():\\n    for t in range(T):"\nassert s.count(_LOOP) == 1, "loop anchor"\n'
       's = s.replace(_LOOP, ' + repr(GRIP) + ' + _LOOP)\n')
h = h.replace(anchor, inj + anchor)
sys.argv[0] = HP
exec(compile(h, HP, "exec"), {"__name__": "__main__", "__file__": HP})
