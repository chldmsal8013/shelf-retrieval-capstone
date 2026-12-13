# 12-10 regrasp v2 (user: "2차 버전 코드 작성하고 실행해줘"; design 2026-12-09_regrasp_design.md): text insertions into the source built by
# scripts/curobo/hybrid_pipe.py (hybrid mode, REGRASP2=1). When the brake ends after a carry hand-off and the in-hand angle at that
# hand-off is >= RG_DEG (60), instead of the cuRobo move:
#   rot    (12-10 fix: a gear released on edge stayed standing, tilt 98 deg) cuRobo path (gear attached at its in-hand pose) to an EE
#          pose with the gear axis vertical, gear root at rest height + RG_ROTZ (6 cm) at one of 3 spots (current xy clipped, (0.75, 0), (0.72, 0.15)) x 8 yaws; always right side up
#   down   straight down to rest height + RG_REL_Z (10 mm), EE orientation kept
#   open   gripper opens, arm holds (RG_OPEN 15 steps)          up   EE 8 cm back along -EE z and 2 cm up (lower finger slides out)
#   check  gear flat (tilt < RG_FLAT 20 deg) and on the floor (z < rest + 2 cm) -> cuRobo request (plan_rg2.py "pose"): EE pointing
#          down, tilted RG_TILT (12 deg; exactly vertical has no IK at the axle goal), 24 yaws, gear root 40 mm along EE z, backed off 8 cm
#   desc   8 cm along +EE z; regrasp cuRobo paths at RG_SPEED (1.0)
#   move   cuRobo path (HYB_SPEED as the main path), gripper open    desc   EE 8 cm straight down     close  gripper closes (20 steps)
#   lift   EE 5 cm up; gear >= rest + 3 cm -> a new hand-off (t_hand, hand_state, brake) -> the normal hybrid cuRobo move + insertion
# 12-10 v2b (user: "1번 고쳐서 5시드 다시"): the rotation is split in two cuRobo moves: low (gear as held, to one of 4 spots, gear root at
# rest + RG_LOWZ 12 cm, 6 yaws each) then rot at that spot (gear axis vertical, 2 heights x 12 yaws). v2a: regrasp2_patch_v2a.py.
# Any failed step (IK, not flat, plan, not lifted) -> back to the carry policy (as regrasp v1). At most one regrasp per env.
# Output <out>_rg2.pt: per env stage reached, failure reason, gear tilt after the put-down, in-hand angle after the new grasp.
ins_before("with torch.inference_mode():\n    for t in range(T):", r'''import math
_RG2 = os.environ.get("REGRASP2") == "1" and MODE == "hybrid"
_RG_DEG = float(os.environ.get("RG_DEG", "60")); _RG_FLAT = float(os.environ.get("RG_FLAT", "20")); _RG_OPEN = int(os.environ.get("RG_OPEN", "15"))
_RG_GZ = float(os.environ.get("RG_GZ", "0.040")); _RG_PRE = float(os.environ.get("RG_PRE", "0.08")); _RG_R = {"large": 0.031, "medium": 0.021, "small": 0.011}[os.environ.get("HYB_GEAR", "small")]
_RG_ROTZ = float(os.environ.get("RG_ROTZ", "0.06")); _RG_ROTN = int(os.environ.get("RG_ROTN", "40")); _RG_REL_Z = float(os.environ.get("RG_REL_Z", "0.010"))
_RG_SPEED = float(os.environ.get("RG_SPEED", "1.0")); _RG_LOWZ = float(os.environ.get("RG_LOWZ", "0.12")); _RG_TILT = math.radians(float(os.environ.get("RG_TILT", "12")))
_rg2 = {}; _rg2_n = torch.zeros(N, dtype=torch.long, device=dev); _RG2_LOG = {}
_STAGES = ["low", "rot", "down", "open", "up", "move", "desc", "close", "lift"]
def _cos_path(q_a, q_b, n):
    u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, max(2, n))); return q_a[None] + (q_b - q_a)[None] * u[:, None]
def _ik_rel(q, dz, n, d=None):
    p_, R_ = fk_ee(q); dv = np.array([0, 0, dz]) if d is None else d(R_); qb = ik_full(q, p_ + dv, R_, iters=25); p2, _ = fk_ee(qb)
    if np.linalg.norm(p2 - (p_ + dv)) > 0.004: return None
    return _cos_path(q, qb, n)
def _r2q(Rm):
    tr = Rm.trace()
    if tr > 0:
        w = math.sqrt(1 + tr) / 2; return [w, (Rm[2, 1] - Rm[1, 2]) / (4 * w), (Rm[0, 2] - Rm[2, 0]) / (4 * w), (Rm[1, 0] - Rm[0, 1]) / (4 * w)]
    i_ = int(np.argmax(np.diag(Rm))); j_, k_ = (i_ + 1) % 3, (i_ + 2) % 3; r_ = math.sqrt(max(1e-12, 1 + Rm[i_, i_] - Rm[j_, j_] - Rm[k_, k_]))
    v = [0.0, 0.0, 0.0]; v[i_] = r_ / 2; v[j_] = (Rm[j_, i_] + Rm[i_, j_]) / (2 * r_); v[k_] = (Rm[k_, i_] + Rm[i_, k_]) / (2 * r_)
    return [(Rm[k_, j_] - Rm[j_, k_]) / (2 * r_)] + v
def _q2r(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
def _plan_traj(q, P, Q, ge_p, ge_q):
    _conn.send([dict(kind="pose", q=np.asarray(q, np.float32), P=np.asarray(P, np.float32), Q=np.asarray(Q, np.float32), ge_pos=np.asarray(ge_p, np.float32), ge_quat=np.asarray(ge_q, np.float32))])
    r = _conn.recv()[0]
    if not r["ok"]: return None, r
    T_ = np.asarray(r.pop("traj"), np.float64)
    if _RG_SPEED != 1.0:
        n2 = int(round((len(T_) - 1) / _RG_SPEED)) + 1; x_ = np.linspace(0, len(T_) - 1, n2); i0 = np.clip(np.floor(x_).astype(int), 0, len(T_) - 2); f_ = (x_ - i0)[:, None]
        T_ = T_[i0] * (1 - f_) + T_[i0 + 1] * f_
    return T_, r
def _topdown(gr):
    P_, Q_ = [], []; cb, sb = math.cos(_RG_TILT), math.sin(_RG_TILT)
    R0 = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]); Rx = np.array([[1.0, 0, 0], [0, cb, -sb], [0, sb, cb]])
    for k in range(24):
        ps = 2 * math.pi * k / 24; Rz = np.array([[math.cos(ps), -math.sin(ps), 0], [math.sin(ps), math.cos(ps), 0], [0, 0, 1.0]])
        Rm = Rz @ R0 @ Rx; pg = gr - Rm @ np.array([-0.003, 0, _RG_GZ]); P_.append(pg - _RG_PRE * Rm[:, 2]); Q_.append(_r2q(Rm))
    return np.array(P_, np.float32), np.array(Q_, np.float32)
def _rg2_fail(i, why, t):
    _RG2_LOG.setdefault(i, {})["fail"] = why; _RG2_LOG[i]["t_fail"] = t; _rg2.pop(i, None)
    phase[i] = 0; t_hand[i] = -1; bstep[i] = 0; _brk[i] = False; _TL[i] = 0; _off[i] = 0; hand_state[i] = float("nan")
if _RG2: print(f"REGRASP2 on: gate {_RG_DEG} deg, flat < {_RG_FLAT} deg, gear {_RG_GZ * 1e3:.0f} mm along EE z, pre-grasp +{_RG_PRE * 1e2:.0f} cm", flush=True)
''')
repl('            elif MODE == "hybrid": _hyb_plan(torch.nonzero(_rdy).flatten(), t)\n', '''            elif MODE == "hybrid":
                if _RG2:
                    _rgn = _rdy & (hand_state[:, 3] >= _RG_DEG) & (_rg2_n < 1)
                    for _i in torch.nonzero(_rgn).flatten().tolist():
                        _rg2_n[_i] += 1; _q = robot.data.joint_pos[_i, arm_ids].cpu().numpy().astype(np.float64)
                        _RG2_LOG[_i] = dict(t0=t, ih0=float(hand_state[_i, 3]), stage="rot")
                        _RG2_LOG[_i]["gate"] = (round(float(tl[_i]), 1), round(float(inhand_deg()[_i]), 1), round((float(g[_i, 2]) - float(_z0[_i])) * 1e3, 1), round(float(robot.data.joint_pos[_i, FJ]), 3))
                        _ps = (eef.data.target_pos_w[_i, 0] - O[_i]).cpu().numpy(); _qs = eef.data.target_quat_w[_i, 0].cpu().numpy()
                        _pf0, _Rf0 = fk_ee(_q); print("RG2DBG", _i, "sim ee", np.round(_ps, 4), "fk ee", np.round(_pf0, 4), "sim q", np.round(_qs, 4), "fk R", np.round(_Rf0, 3).tolist(), flush=True)
                        _Rs = _q2r(_qs.astype(np.float64)); _gw = g[_i].cpu().numpy().astype(np.float64); _v = _Rs.T @ (_gw - _ps)  # gear root in the EE frame
                        _qg = obj.data.root_quat_w[_i].cpu().numpy().astype(np.float64); _Rg = _q2r(_qg); _ax = _Rg[:, 2]
                        _b = np.array([0, 0, 1.0]); _c = np.cross(_ax, _b); _sn = np.linalg.norm(_c); _cs = float(np.dot(_ax, _b))  # always right side up (a flipped gear cannot be inserted)
                        if _sn < 1e-6: _Ra = np.eye(3) if _cs > 0 else np.diag([1.0, -1.0, -1.0])
                        else:
                            _kx = _c / _sn; _K = np.array([[0, -_kx[2], _kx[1]], [_kx[2], 0, -_kx[0]], [-_kx[1], _kx[0], 0]]); _Ra = np.eye(3) + _sn * _K + (1 - _cs) * _K @ _K
                        _RG2_LOG[_i]["rot_deg"] = math.degrees(math.acos(max(-1, min(1, _cs))))
                        _RG2_LOG[_i]["Ra"] = _Ra.tolist(); _P, _Q = [], []
                        _spots = [(min(max(_gw[0], 0.66), 0.84), min(max(_gw[1], -0.28), 0.28)), (0.75, 0.0), (0.72, 0.15), (0.72, -0.15)]
                        for _sx, _sy in _spots:  # 12-10 v2b step 1: lower the gear (in-hand pose as it is) to a spot, gear root at rest + RG_LOWZ
                            for _k in range(6):
                                _ps_ = 2 * math.pi * _k / 6; _Rz = np.array([[math.cos(_ps_), -math.sin(_ps_), 0], [math.sin(_ps_), math.cos(_ps_), 0], [0, 0, 1.0]])
                                _Rt = _Rz @ _Rs; _P.append(np.array([_sx, _sy, float(_z0[_i]) + _RG_LOWZ]) - _Rt @ _v); _Q.append(_r2q(_Rt))
                        _T, _r = _plan_traj(_q, _P, _Q, _v, _r2q(_Rs.T @ _Rg)); _RG2_LOG[_i]["plan_low"] = _r
                        if _T is None: _rg2_fail(_i, "plan lower: " + str(_r["reason"]), t); continue
                        _rg2[_i] = dict(stage="low", k=0, path=_T, grip=1.0, hold=5)
                    _rdy = _rdy & ~_rgn
                if _rdy.any(): _hyb_plan(torch.nonzero(_rdy).flatten(), t)
''')
ins_after("            b2 = b & False\n", '''            if _RG2 and _rg2:
                for _i, _st in list(_rg2.items()):
                    if not bool(alive[_i]): _rg2.pop(_i); continue
                    _p = _st["path"]; _tg = _p[min(_st["k"], len(_p) - 1)]
                    act[_i, :6] = (torch.tensor(_tg, device=dev, dtype=torch.float32) - q0p_arm[_i if q0p_arm.dim() > 1 else slice(None)]) / arm_scale; act[_i, 6] = _st["grip"]
                    _st["k"] += 1
                    if _st["k"] < len(_p) + _st["hold"]: continue
                    _q = robot.data.joint_pos[_i, arm_ids].cpu().numpy().astype(np.float64); _s = _st["stage"]; _qe = _p[-1]
                    _RG2_LOG[_i]["end_" + _s] = (round(float(tl[_i]), 1), round(float(inhand_deg()[_i]), 1), round((float(g[_i, 2]) - float(_z0[_i])) * 1e3, 1), round(float(robot.data.joint_pos[_i, FJ]), 3))
                    if _s == "low":
                        _ps2 = (eef.data.target_pos_w[_i, 0] - O[_i]).cpu().numpy().astype(np.float64); _Rs2 = _q2r(eef.data.target_quat_w[_i, 0].cpu().numpy().astype(np.float64))
                        _gw2 = g[_i].cpu().numpy().astype(np.float64); _Rg2 = _q2r(obj.data.root_quat_w[_i].cpu().numpy().astype(np.float64)); _v2 = _Rs2.T @ (_gw2 - _ps2)
                        _ax2 = _Rg2[:, 2]; _c2 = np.cross(_ax2, [0, 0, 1.0]); _sn2 = np.linalg.norm(_c2); _cs2 = float(_ax2[2])
                        if _sn2 < 1e-6: _Ra2 = np.eye(3) if _cs2 > 0 else np.diag([1.0, -1.0, -1.0])
                        else:
                            _kx = _c2 / _sn2; _K = np.array([[0, -_kx[2], _kx[1]], [_kx[2], 0, -_kx[0]], [-_kx[1], _kx[0], 0]]); _Ra2 = np.eye(3) + _sn2 * _K + (1 - _cs2) * _K @ _K
                        _P, _Q = [], []
                        for _zz in (_RG_ROTZ, _RG_ROTZ + 0.04):
                            for _k in range(12):
                                _ps_ = 2 * math.pi * _k / 12; _Rz = np.array([[math.cos(_ps_), -math.sin(_ps_), 0], [math.sin(_ps_), math.cos(_ps_), 0], [0, 0, 1.0]])
                                _Rt = _Rz @ _Ra2 @ _Rs2; _P.append(np.array([_gw2[0], _gw2[1], float(_z0[_i]) + _zz]) - _Rt @ _v2); _Q.append(_r2q(_Rt))
                        _T, _r = _plan_traj(_q, _P, _Q, _v2, _r2q(_Rs2.T @ _Rg2)); _RG2_LOG[_i]["plan_rot"] = _r
                        if _T is None: _rg2_fail(_i, "plan rotate: " + str(_r["reason"]), t); continue
                        _rg2[_i] = dict(stage="rot", k=0, path=_T, grip=1.0, hold=8)
                    elif _s == "rot":
                        _pth = _ik_rel(_qe, min(0.0, float(_z0[_i]) + _RG_REL_Z - float(g[_i, 2])), 20)
                        if _pth is None: _rg2_fail(_i, "IK down", t); continue
                        _rg2[_i] = dict(stage="down", k=0, path=_pth, grip=1.0, hold=3)
                    elif _s == "down": _rg2[_i] = dict(stage="open", k=0, path=_qe[None], grip=-1.0, hold=_RG_OPEN)
                    elif _s == "open":
                        _pth = _ik_rel(_qe, 0, 20, d=lambda R_: -0.08 * R_[:, 2] + np.array([0, 0, 0.02]))
                        if _pth is None: _rg2_fail(_i, "IK back", t); continue
                        _rg2[_i] = dict(stage="up", k=0, path=_pth, grip=-1.0, hold=10)
                    elif _s == "up":
                        _gt = float(tl[_i]); _gz = float(g[_i, 2]); _RG2_LOG[_i]["tilt_down"] = _gt; _RG2_LOG[_i]["gz_down"] = _gz - float(_z0[_i])
                        if _gt > 180 - _RG_FLAT: _rg2_fail(_i, "flipped", t); continue
                        if _gt >= _RG_FLAT: _rg2_fail(_i, "not flat", t); continue
                        if _gz > float(_z0[_i]) + 0.02: _rg2_fail(_i, "not on the floor", t); continue
                        _P, _Q = _topdown(g[_i].cpu().numpy().astype(np.float64))
                        _T, _r = _plan_traj(_qe, _P, _Q, [0, 0, 0.04], [0, 1, 0, 0]); _RG2_LOG[_i]["plan"] = _r
                        if _T is None: _rg2_fail(_i, "plan: " + str(_r["reason"]), t); continue
                        _rg2[_i] = dict(stage="move", k=0, path=_T, grip=-1.0, hold=8)
                    elif _s == "move":
                        _pth = _ik_rel(_qe, 0, 25, d=lambda R_: _RG_PRE * R_[:, 2])
                        if _pth is None: _rg2_fail(_i, "IK descend", t); continue
                        _rg2[_i] = dict(stage="desc", k=0, path=_pth, grip=-1.0, hold=5)
                    elif _s == "desc": _rg2[_i] = dict(stage="close", k=0, path=_qe[None], grip=1.0, hold=15)
                    elif _s == "close":
                        _pth = _ik_rel(_qe, 0.05, 20)
                        if _pth is None: _rg2_fail(_i, "IK lift", t); continue
                        _rg2[_i] = dict(stage="lift", k=0, path=_pth, grip=1.0, hold=5)
                    elif _s == "lift":
                        _gz = float(g[_i, 2]); _ih = float(inhand_deg()[_i]); _RG2_LOG[_i]["ih_new"] = _ih; _RG2_LOG[_i]["gz_lift"] = _gz - float(_z0[_i])
                        if _gz < float(_z0[_i]) + 0.03: _rg2_fail(_i, "not lifted", t); continue
                        _rg2.pop(_i); _RG2_LOG[_i]["ok"] = True; _RG2_LOG[_i]["t_ok"] = t
                        t_hand[_i] = t; hand_state[_i] = torch.stack([g[_i, 2], xy[_i] * 1e3, tl[_i], inhand_deg()[_i]])
                        _TR[_i] = robot.data.joint_pos[_i, arm_ids][None]; _TL[_i] = 1; _off[_i] = 0; _brk[_i] = True
                    if _i in _rg2: _RG2_LOG[_i]["stage"] = _rg2[_i]["stage"]
''')
ins_before("if a.out: torch.save(dict(ro_succ=", '''if _RG2:
    from collections import Counter as _C2
    _tri = list(_RG2_LOG); _ok = [i for i in _tri if _RG2_LOG[i].get("ok")]
    _ihn = [_RG2_LOG[i]["ih_new"] for i in _ok]; _td = [_RG2_LOG[i]["tilt_down"] for i in _tri if "tilt_down" in _RG2_LOG[i]]
    print(f"REGRASP2 tried {len(_tri)} | regrasped {len(_ok)} | fails {dict(_C2(_RG2_LOG[i].get('fail', 'in progress') for i in _tri if not _RG2_LOG[i].get('ok')))} "
          f"| tilt after put-down p50 {np.median(_td) if _td else float('nan'):.1f} (<{_RG_FLAT}: {sum(x < _RG_FLAT for x in _td)}/{len(_td)}) "
          f"| in-hand after regrasp p50 {np.median(_ihn) if _ihn else float('nan'):.1f} (<15: {sum(x < 15 for x in _ihn)}) "
          f"| seated among tried {int(sum(bool(seated_any[i]) for i in _tri))} among regrasped {int(sum(bool(seated_any[i]) for i in _ok))}", flush=True)
    if a.out: torch.save(dict(log=_RG2_LOG, deg=_RG_DEG), a.out[:-3] + "_rg2.pt")
''')
