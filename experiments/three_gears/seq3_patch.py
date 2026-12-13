# 12-04 three-gear demo: text insertions into the pipe_reorient.py source `s` (exec'd by seq3_stage.py inside hybrid_pipe.py, right
# after it reads the pipe source). See seq3_stage.py for what the stage does.
_A1 = 'print("BASE3AX", bool(os.environ.get("BASE3AX"))'
_A2 = "        obs, _, dones, _ = env.step(act)\n"
_A3 = "if a.out: torch.save(dict(ro_succ="
for _k in (_A1, _A2, _A3): assert s.count(_k) == 1, _k

_INJ1 = r'''
# ---- seq3: scene with all three gears (layout C or the previous stage's end state) ----
assert os.environ.get("BASE3AX") and os.environ.get("BASE3AX_AXLE") == os.environ["SEQ_GEAR"], "seq3 needs BASE3AX=1 BASE3AX_AXLE=<SEQ_GEAR>"
import copy as _cp, math as _mth
from isaaclab.managers import EventTermCfg as _ETC, SceneEntityCfg as _SEC
_SQ_ORDER = ["large", "medium", "small"]; _SQ_G = os.environ["SEQ_GEAR"]; _SQ_OTH = [x for x in _SQ_ORDER if x != _SQ_G]
_SQ_USD = {"large": ("factory_gear_large_centered.usd", 0.026), "medium": ("factory_gear_medium_centered.usd", 0.012), "small": ("factory_gear_small_centered.usd", 0.0049)}
_SQ_R = {"large": 0.031, "medium": 0.0245, "small": 0.0109}  # outer radius (seq_prep step 1)
_SQ_LAYOUT_C = {"large": (0.725, -0.080), "medium": (0.775, 0.005), "small": (0.725, 0.090)}  # seq_prep layout C (best in the 12-02 check)
_SQ_BX = float(cfg.scene.peg.init_state.pos[0])  # base x of this stage
_SQ_AX = {x: (_jc.PLACE_3AX_AXLE_XY[x][0] + _SQ_BX - _jc.PLACE_3AX_BASE_POS[0], _jc.PLACE_3AX_AXLE_XY[x][1]) for x in _SQ_ORDER}
assert abs(_SQ_AX[_SQ_G][0]) < 1e-6 and abs(_SQ_AX[_SQ_G][1] - 0.62) < 1e-6, _SQ_AX
_SQ_Z0 = float(cfg.scene.object.init_state.pos[2])
_SQ_PARK = {x: torch.tensor([-0.6, -0.6 - 0.1 * k, 0.03, 1.0, 0.0, 0.0, 0.0]) for k, x in enumerate(_SQ_ORDER)}  # taken-out gears: on the ground behind the robot
def _sq_on_base(p, bx):  # (n, 7) env-frame poses -> lying on the 3-axle base plate / axles (plate 150 x 75 mm, top z 0.305)
    return ((p[:, 0] - bx).abs() < 0.075 + 0.01) & ((p[:, 1] - 0.62).abs() < 0.0375 + 0.01) & (p[:, 2] > 0.29)
_n = a.num_envs; _gq = torch.Generator().manual_seed(1000 + a.seed)
def _sq_layout(nm):  # as seq_prep/multi_carry.py: layout centre + U(+-5 mm) xy, yaw U(+-15 deg), drawn for all three in order
    x, y = _SQ_LAYOUT_C[nm]; pos = torch.stack([torch.full((_n,), x), torch.full((_n,), y), torch.full((_n,), _SQ_Z0)], 1)
    pos[:, :2] += (torch.rand(_n, 2, generator=_gq) * 2 - 1) * 0.005; yaw = (torch.rand(_n, generator=_gq) * 2 - 1) * _mth.radians(15.0)
    return torch.cat([pos, torch.stack([torch.cos(yaw / 2), torch.zeros(_n), torch.zeros(_n), torch.sin(yaw / 2)], 1)], 1)
_SQ_START = {nm: _sq_layout(nm) for nm in _SQ_ORDER}
_SQ_REMOVED = {nm: torch.zeros(_n, dtype=torch.bool) for nm in _SQ_ORDER}
_SQ_PREV = None
if os.environ.get("SEQ_STATE"):
    _SQ_PREV = torch.load(os.environ["SEQ_STATE"], weights_only=False); assert _SQ_PREV["num_envs"] == _n, "SEQ_STATE has another num_envs"
    _dx = _SQ_BX - float(_SQ_PREV["base_x"])
    for nm in _SQ_ORDER:
        _p = _SQ_PREV["pose"][nm].clone(); _ob = _SQ_PREV["on_base"][nm]
        _p[_ob, 0] += _dx; _p[_ob, 2] += 0.001  # gears on the base move with it (1 mm up: no start overlap)
        _rm = _SQ_PREV["removed"][nm].clone(); _p[_rm] = _SQ_PARK[nm]; _SQ_START[nm] = _p; _SQ_REMOVED[nm] = _rm
def _sq_set_pose(env, env_ids, asset_cfg, name):  # reset event: the stage's start pose (env frame), zero velocity
    _o = env.scene[asset_cfg.name]; _ids = env_ids.to(env.device)
    _p = _SQ_START[name].to(env.device)[_ids].clone(); _p[:, :3] += env.scene.env_origins[_ids]
    _o.write_root_pose_to_sim(_p, env_ids=_ids); _o.write_root_velocity_to_sim(torch.zeros(len(_ids), 6, device=env.device), env_ids=_ids)
cfg.events.reset_object_position = _ETC(func=_sq_set_pose, mode="reset", params={"asset_cfg": _SEC("object"), "name": _SQ_G})
for nm in _SQ_OTH:
    _oc = _cp.deepcopy(cfg.scene.object); _oc.prim_path = "{ENV_REGEX_NS}/Gear_" + nm
    _oc.spawn.usd_path = _A + _SQ_USD[nm][0]; _oc.spawn.mass_props.mass = _SQ_USD[nm][1]
    _oc.init_state.pos = tuple(float(v) for v in _SQ_START[nm][0, :3]); _oc.init_state.rot = tuple(float(v) for v in _SQ_START[nm][0, 3:])
    setattr(cfg.scene, "gear_" + nm, _oc)
    setattr(cfg.events, "reset_gear_" + nm, _ETC(func=_sq_set_pose, mode="reset", params={"asset_cfg": _SEC("gear_" + nm), "name": nm}))
cfg.sim.physx.gpu_collision_stack_size = max(cfg.sim.physx.gpu_collision_stack_size, 2**29)
print(f"SEQ3 stage {_SQ_G} | state {os.environ.get('SEQ_STATE') or 'layout C'} | base x {_SQ_BX:.4f} | axles {_SQ_AX} | others {_SQ_OTH} "
      f"| taken out at start: {dict((k, int(v.sum())) for k, v in _SQ_REMOVED.items())}", flush=True)
def _sq_tilt(q):
    return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def _sq_obs(i):  # cuRobo boxes of the other gears in env i (live pose; taken-out gears skipped)
    out = []
    for nm in _SQ_OTH:
        if bool(_SQ_REMOVED[nm][i]): continue
        _o = e.scene["gear_" + nm]; p = (_o.data.root_pos_w[i] - O[i]).tolist(); tl = float(_sq_tilt(_o.data.root_quat_w[i:i + 1])[0]); r = _SQ_R[nm]
        ex = r * _mth.sin(_mth.radians(min(tl, 90.0)))  # tilted gear: taller box
        out.append(([p[0] - r, p[1] - r, p[2] - ex], [p[0] + r, p[1] + r, p[2] + 0.030 + ex]))
    return out
'''

_INJ2 = r'''        if t == 0:  # seq3: other gears' state at the stage start
            _SQ_O = {nm: e.scene["gear_" + nm] for nm in _SQ_OTH}
            _sq_pe = lambda o_: torch.cat([o_.data.root_pos_w - O, o_.data.root_quat_w], 1)
            _SQ_P0 = {nm: _sq_pe(o_).clone() for nm, o_ in _SQ_O.items()}; _SQ_T0 = {nm: _sq_tilt(o_.data.root_quat_w).clone() for nm, o_ in _SQ_O.items()}
            _SQ_END = {nm: v.clone() for nm, v in _SQ_P0.items()}; _SQ_MD = {nm: torch.zeros(N, device=dev) for nm in _SQ_OTH}; _SQ_MT = {nm: torch.zeros(N, device=dev) for nm in _SQ_OTH}
            _SQ_CEND = _sq_pe(obj).clone(); _SQ_CEE = torch.zeros(N, device=dev); _SQ_CV = torch.zeros(N, device=dev)
            print("SEQ3 start check: carried gear xy error to the requested start mm max",
                  float(((_SQ_CEND[:, :2] - _SQ_START[_SQ_G][:, :2].to(dev)).norm(dim=1) * 1e3).max()), flush=True)
        _sqa = alive.clone()  # sampled before the step (a done env is reset inside env.step)
        for nm, o_ in _SQ_O.items():
            _pe = _sq_pe(o_); _SQ_END[nm][_sqa] = _pe[_sqa]
            _SQ_MD[nm] = torch.where(_sqa, torch.maximum(_SQ_MD[nm], (_pe[:, :2] - _SQ_P0[nm][:, :2]).norm(dim=1)), _SQ_MD[nm])
            _SQ_MT[nm] = torch.where(_sqa, torch.maximum(_SQ_MT[nm], (_sq_tilt(_pe[:, 3:]) - _SQ_T0[nm]).abs()), _SQ_MT[nm])
        _pc = _sq_pe(obj); _SQ_CEND[_sqa] = _pc[_sqa]
        _SQ_CEE = torch.where(_sqa, (_pc[:, :3] - (eef.data.target_pos_w[:, 0, :] - O)).norm(dim=1), _SQ_CEE)
        _SQ_CV = torch.where(_sqa, obj.data.root_lin_vel_w.norm(dim=1), _SQ_CV)
'''

_INJ3 = r'''if os.environ.get("SEQ_OUT"):  # seq3: stage state for the next stage and the report
    _pose = {nm: _SQ_END[nm].cpu() for nm in _SQ_OTH}; _pose[_SQ_G] = _SQ_CEND.cpu()
    _onb = {nm: _sq_on_base(_pose[nm], _SQ_BX) for nm in _SQ_ORDER}
    _rem = {nm: _SQ_REMOVED[nm].clone() for nm in _SQ_ORDER}
    _st = seated_any.cpu()
    _rem[_SQ_G] = ~_st & ~_onb[_SQ_G] & ((_SQ_CEE.cpu() < 0.06) | (_SQ_CV.cpu() > 0.05))
    for nm in _SQ_ORDER: _onb[nm] &= ~_rem[nm]
    _fin = {}
    for nm in _SQ_ORDER:
        _p = _pose[nm]; _axy = torch.tensor(_SQ_AX[nm])
        _fin[nm] = ~_rem[nm] & ((_p[:, :2] - _axy).norm(dim=1) < 0.002) & (_p[:, 2] < 0.310) & (_sq_tilt(_p[:, 3:]) < 10.0)
    _md = {nm: (_SQ_MD[nm] * 1e3).cpu() for nm in _SQ_OTH}; _mt = {nm: _SQ_MT[nm].cpu() for nm in _SQ_OTH}
    _push = {nm: (~_SQ_REMOVED[nm]) & ((_md[nm] >= 30.0) | (_mt[nm] >= 30.0)) for nm in _SQ_OTH}
    torch.save(dict(gear=_SQ_G, num_envs=N, seed=a.seed, base_x=_SQ_BX, axles=_SQ_AX, pose=_pose, on_base=_onb, removed=_rem, start_pose={k: v.cpu() for k, v in _SQ_START.items()},
                    removed_at_start=_SQ_REMOVED, max_disp_mm=_md, max_tilt_change=_mt, pushed=_push, seated_stage=_st, final_seated=_fin,
                    term=term.cpu(), t_hand=t_hand.cpu(), t_rel=t_rel.cpu(), prev=os.environ.get("SEQ_STATE")), os.environ["SEQ_OUT"])
    print(f"SEQ3 RESULT {_SQ_G} | seated in stage {100 * float(_st.float().mean()):.1f}% | on axle at stage end: "
          + " ".join(f"{nm} {100 * float(_fin[nm].float().mean()):.1f}%" for nm in _SQ_ORDER)
          + " | pushed: " + " ".join(f"{nm} {100 * float(_push[nm].float().mean()):.1f}%" for nm in _SQ_OTH)
          + " | taken out: " + " ".join(f"{nm} {int(_rem[nm].sum())}" for nm in _SQ_ORDER), flush=True)
'''
s = s.replace(_A1, _INJ1 + _A1).replace(_A2, _INJ2 + _A2).replace(_A3, _INJ3 + _A3)
