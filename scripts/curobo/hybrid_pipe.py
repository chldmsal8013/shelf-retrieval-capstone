"""12-02 cuRobo hybrid (large) in Isaac Lab: carry [RL, model_8800] -> move + upright [cuRobo] -> insertion [RL, InsertFromBridge
model_5700] -> release [auto rule, as pipe_reorient.py].

experiments/reorient/pipe_reorient.py is run unchanged (read + exec here) with text insertions. Use its command line with
--after bridge_rl --joint_steps 0 (the scripted bridge's slot is taken by the cuRobo trajectory) and one of
  HYB_MODE=record  hand-off = first step with the env grasp mask set and the gear root >= 5 cm above its rest height on the floor
                   (rest height = gear z at step 3); each env stops there; RECORD_HANDOFF=<f.pt> saves the states (pipe's own recorder)
  HYB_MODE=hybrid  same hand-off; at that step the arm joints and the gear pose in the EE frame (sim values) go to a cuRobo planning
                   server (hybrid_plan.py --serve, separate process: cuRobo is not imported into Isaac); the returned joint path
                   (0.02 s steps) is sent through the carry env's arm action (gripper closed), then held HYB_SETTLE steps (10), then
                   InsertFromBridge as pipe's bridge_rl. A failed plan ends the env (counted as a failure). HYB_SPEED < 1 slows the path.
  12-02 brake: at the hand-off the arm moves at ~3 rad/s; the hand-off joints are held (gripper closed) until max |qd| < HYB_BRAKE_V
                   (0.1 rad/s) or HYB_BRAKE_MAX (25) steps, then the state goes to cuRobo (record mode: HYB_REC=<f.pt> saves it).
  HYB_MODE=rlonly  no change to pipe's logic (use pipe's --after reorient_rl arguments); only the extra metrics below.
12-03: HYB_PLANNER=v2 uses hybrid_plan_v2.py (floor margin, yaw candidates, escape; HYB_GEAR=medium|small for the other gears,
passed to the server through the environment); default hybrid_plan.py unchanged.
Extra metrics -> <out>_hyb.pt: first seated step, end of the middle segment (cuRobo path + settle, or the Reorient switch), executed
arm jerk in the middle segment (third difference of the joint positions / dt^3), plan results per env."""
import os, sys
SRC = os.path.expanduser("~/shelf_retrieval/experiments/reorient/pipe_reorient.py")
MODE = os.environ.get("HYB_MODE", "hybrid"); assert MODE in ("record", "hybrid", "rlonly")
s = open(SRC).read()
def ins_before(anchor, text):
    global s; assert s.count(anchor) == 1, anchor; s = s.replace(anchor, text + anchor)
def ins_after(anchor, text):
    global s; assert s.count(anchor) == 1, anchor; s = s.replace(anchor, anchor + text)
def repl(old, new):
    global s; assert s.count(old) == 1, old; s = s.replace(old, new)

# 1. state before the loop
ins_before("with torch.inference_mode():\n    for t in range(T):", r'''_HYB = MODE != "rlonly"; _REC_ONLY = MODE == "record"
_z0 = torch.full((N,), 9.0, device=dev); _tseat = torch.full((N,), -1, device=dev); _tseg = torch.full((N,), -1, device=dev)
_QH = torch.zeros(N, 3, 6, device=dev); _segn = torch.zeros(N, dtype=torch.long, device=dev)
_jmax = torch.zeros(N, device=dev); _jss = torch.zeros(N, device=dev); _jn = torch.zeros(N, device=dev); _DT = float(e.step_dt)
_PLAN = {}; _PLANFAIL = {}; _SETTLE = int(os.environ.get("HYB_SETTLE", "10")); _SPEED = float(os.environ.get("HYB_SPEED", "1.0"))
_TR = torch.zeros(N, 1, 6, device=dev); _TL = torch.zeros(N, dtype=torch.long, device=dev)
_brk = torch.zeros(N, dtype=torch.bool, device=dev); _off = torch.zeros(N, dtype=torch.long, device=dev); _tplan = torch.full((N,), -1, device=dev)
_BRK_V = float(os.environ.get("HYB_BRAKE_V", "0.1")); _BRK_MAX = int(os.environ.get("HYB_BRAKE_MAX", "25")); _BREC = []
if _HYB: a.bridge_steps = torch.full((N,), 10 ** 6, device=dev, dtype=torch.long)
if MODE == "hybrid":
    import subprocess, time as _time, random as _rnd
    from multiprocessing.connection import Client
    _port = 20000 + (a.seed * 7919 + os.getpid()) % 20000
    _srv = subprocess.Popen([sys.executable, "-u", os.path.expanduser("~/shelf_retrieval/scripts/curobo/" + ("hybrid_plan_v2.py" if os.environ.get("HYB_PLANNER") == "v2" else "hybrid_plan.py")), "--serve", str(_port)] + (["--no_diag"] if os.environ.get("HYB_NO_DIAG", "1") == "1" else []),
                            env=dict(os.environ, PYTHONPATH=os.path.expanduser("~/curobo_pydeps")), stdout=open((a.out or "/tmp/hyb.pt")[:-3] + "_server.log", "w"), stderr=subprocess.STDOUT)
    for _k in range(240):
        try: _conn = Client(("localhost", _port), authkey=b"hybrid"); break
        except (ConnectionRefusedError, OSError): _time.sleep(1.0)
    else: raise RuntimeError("cuRobo server did not start")
    print("HYBRID cuRobo server port", _port, "| speed", _SPEED, "| settle", _SETTLE, flush=True)
def _qm(a_, b_):
    w1, x1, y1, z1 = a_.unbind(-1); w2, x2, y2, z2 = b_.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)
def _qc(a_): return a_ * torch.tensor([1.0, -1, -1, -1], device=a_.device)
def _qr(q_, v_): return _qm(_qm(q_, torch.cat([torch.zeros_like(v_[..., :1]), v_], -1)), _qc(q_))[..., 1:]
def _hyb_plan(ids, t):
    global _TR
    pe = eef.data.target_pos_w[ids, 0, :] - O[ids]; qe = eef.data.target_quat_w[ids, 0, :]
    gp = obj.data.root_pos_w[ids] - O[ids]; gq = obj.data.root_quat_w[ids]
    ge_p = _qr(_qc(qe), gp - pe); ge_q = _qm(_qc(qe), gq); qa = robot.data.joint_pos[ids][:, arm_ids]
    req = [dict(q=qa[k].cpu().numpy(), ge_pos=ge_p[k].cpu().numpy(), ge_quat=ge_q[k].cpu().numpy()) for k in range(len(ids))]
    _conn.send(req); res = _conn.recv()
    for k, i in enumerate(ids.tolist()):
        r = res[k]; tr = r.pop("traj", None); _PLAN[i] = dict(r, t=t)
        if "start_ee_pos" in r:  # cuRobo FK of the start joints vs the sim EE frame
            _PLAN[i]["ee_err_mm"] = float((torch.tensor(r["start_ee_pos"], device=dev) - pe[k]).norm()) * 1e3
            _PLAN[i]["ee_err_deg"] = float(torch.rad2deg(2 * torch.acos((torch.tensor(r["start_ee_quat"], device=dev) * qe[k]).sum().abs().clamp(max=1))))
        if not r["ok"]:
            _PLANFAIL[i] = r["reason"]; alive[i] = False; continue
        P = torch.tensor(tr, device=dev)
        if _SPEED != 1.0:  # slower: linear resampling in time
            n2 = int(round((len(P) - 1) / _SPEED)) + 1; x = torch.linspace(0, len(P) - 1, n2, device=dev); i0 = x.floor().long().clamp(max=len(P) - 2); f_ = (x - i0)[:, None]
            P = P[i0] * (1 - f_) + P[i0 + 1] * f_
        if len(P) > _TR.shape[1]:
            _TR = torch.cat([_TR, _TR[:, -1:].expand(-1, len(P) - _TR.shape[1], -1).clone()], 1)
        _TR[i, :len(P)] = P; _TR[i, len(P):] = P[-1]; _TL[i] = len(P); _off[i] = bstep[i]; a.bridge_steps[i] = int(bstep[i]) + len(P) + _SETTLE
''')

# 2. gear rest height (step 3) and the hand-off trigger (held + 5 cm up)
ins_after("        g_pre = g.clone()\n", '''        if t == 3: _z0 = g[:, 2].clone()
''')
if MODE != "rlonly":
    repl("        newh = alive & (phase == 0) & held & (xy < a.handoff_xy) & (g[:, 2] < a.handoff_zmax)\n",
         "        newh = alive & (phase == 0) & held & (g[:, 2] >= _z0 + 0.05)  # 12-02 hybrid hand-off: held, gear 5 cm off the floor\n")
    # 3. plan at the hand-off (record mode: stop the env there)
    ins_before("        b = alive & (phase == 1) & (bstep < a.bridge_steps)\n", '''        if newh.any():  # 12-02 brake: the arm is at ~3 rad/s at the hand-off; hold the hand-off joints (gripper closed) until it stops
            _qa0 = robot.data.joint_pos[:, arm_ids]; _TR[newh] = _qa0[newh][:, None, :]; _TL[newh] = 1; _off[newh] = 0; _brk |= newh
        _rdy = alive & _brk & (phase == 1) & ((robot.data.joint_vel[:, arm_ids].abs().max(1).values < _BRK_V) | (t - t_hand >= _BRK_MAX))
        if _rdy.any():
            _brk &= ~_rdy; _tplan[_rdy] = t
            if _REC_ONLY:
                _BREC.append(dict(env=torch.nonzero(_rdy).flatten().cpu(), t=torch.full((int(_rdy.sum()),), t), t_hand=t_hand[_rdy].cpu(), q=robot.data.joint_pos[_rdy].cpu(),
                                  qd=robot.data.joint_vel[_rdy].cpu(), gear=g[_rdy].cpu(), gear_quat=obj.data.root_quat_w[_rdy].cpu(), gear_vel=obj.data.root_vel_w[_rdy].cpu(),
                                  ee=(eef.data.target_pos_w[:, 0, :] - O)[_rdy].cpu(), ee_quat=eef.data.target_quat_w[:, 0, :][_rdy].cpu(), inhand=inhand_deg()[_rdy].cpu(),
                                  inhand_handoff=hand_state[_rdy, 3].cpu(), tilt=tl[_rdy].cpu(), held=held[_rdy].cpu()))
                alive &= ~_rdy
            elif MODE == "hybrid": _hyb_plan(torch.nonzero(_rdy).flatten(), t)
''')
    # 4. cuRobo path in the bridge slot (scripted IK bridge disabled)
    repl("        b2 = b & ~bj  # stage 2: closed-loop IK, gear axis -> vertical, gear -> (peg xy, bridge_z)\n", '''        b2 = b & ~bj
        if _HYB:
            if b.any():
                _k = torch.minimum((bstep - _off).clamp(min=0), (_TL - 1).clamp(min=0)).clamp(max=_TR.shape[1] - 1)
                _tgt = _TR[torch.arange(N, device=dev), _k]
                act[b, :6] = ((_tgt - q0p_arm) / arm_scale)[b]; act[b, 6] = 1.0
            b2 = b & False
''')
# 5. after the step: seated time, segment end, executed jerk
ins_after("        seated_any |= seat & alive\n", '''        _tseat = torch.where(seat & alive & (_tseat < 0), torch.full_like(_tseat, t), _tseat)
        if _HYB: _seg = alive & ~d & (phase == 1) & (bstep < a.bridge_steps); _tseg = torch.where((phase == 1) & (bstep == a.bridge_steps) & (_tseg < 0), torch.full_like(_tseg, t), _tseg)
        else: _seg = alive & ~d & (phase == 1) & (rphase == 0); _tseg = torch.where((rphase == 1) & (_tseg < 0), torch.full_like(_tseg, t), _tseg)
        _qa = robot.data.joint_pos[:, arm_ids]
        _segn = torch.where(_seg, _segn + 1, torch.zeros_like(_segn))
        _j = (_qa - 3 * _QH[:, 0] + 3 * _QH[:, 1] - _QH[:, 2]) / _DT ** 3; _jv = _seg & (_segn >= 4)
        _jmax = torch.where(_jv, torch.maximum(_jmax, _j.abs().max(1).values), _jmax); _jss = _jss + torch.where(_jv, (_j ** 2).mean(1), torch.zeros_like(_jss)); _jn = _jn + _jv.float()
        _QH = torch.stack([_qa, _QH[:, 0], _QH[:, 1]], 1)
''')
# 6. after the loop: pipe's prints expect an int bridge_steps
ins_before("H = t_hand >= 0; R = t_rel >= 0\n", '''if _HYB: _BST = a.bridge_steps.clone(); a.bridge_steps = 0
if _REC_ONLY and _BREC and os.environ.get("HYB_REC"):
    torch.save({k: torch.cat([r_[k] for r_ in _BREC]) for k in _BREC[0]} | dict(seed=a.seed, joint_names=list(names)), os.environ["HYB_REC"]); print("HYBRID recorded", sum(len(r_["env"]) for r_ in _BREC), "post-brake states ->", os.environ["HYB_REC"], flush=True)
if MODE == "hybrid":
    try: _conn.send("bye")
    except Exception: pass
_nf = len(_PLANFAIL); _np = len(_PLAN)
from collections import Counter as _Ctr
_ee = [v.get("ee_err_mm", 0) for v in _PLAN.values()]; _ed = [v.get("ee_err_deg", 0) for v in _PLAN.values()]
if _ee: print(f"HYBRID EE frame check (cuRobo FK vs sim): max {max(_ee):.2f} mm {max(_ed):.2f} deg", flush=True)
print(f"HYBRID mode {MODE} | planned {_np} | plan failures {_nf} {dict(_Ctr(_PLANFAIL.values()))} | seated time p50 s {float(_tseat[_tseat >= 0].float().median()) * _DT if (_tseat >= 0).any() else float('nan'):.2f} "
      f"| segment jerk max p50 {float(_jmax[_jn > 0].median()) if (_jn > 0).any() else float('nan'):.0f} rad/s3", flush=True)
''')
ins_before("if a.out: torch.save(dict(ro_succ=", '''if a.out:
    torch.save(dict(mode=MODE, t_seat=_tseat.cpu(), t_seg=_tseg.cpu(), z0=_z0.cpu(), jerk_max=_jmax.cpu(), jerk_rms=(_jss / _jn.clamp(min=1)).sqrt().cpu(), jerk_n=_jn.cpu(),
                    plan=_PLAN, plan_fail=_PLANFAIL, t_plan=_tplan.cpu(), bridge_steps=(_BST.cpu() if _HYB else None), traj_len=_TL.cpu(), speed=_SPEED, settle=_SETTLE, dt=_DT), a.out[:-3] + "_hyb.pt")
''')
# 7. video (--video_allrl writer): hybrid stage labels, close-up only in the insertion, failure texts
if MODE == "hybrid":
    repl("int(phase[i]) == 1  # 12-01", "int(phase[i]) == 1 and int(bstep[i]) >= int(a.bridge_steps[i])  # 12-01")
    repl('''st = "에피소드 종료" if not al2[i] else ("[1] 집기+carry [RL]" if ph2[i] == 0 else ("[2] 세우기 [RL]" if rp2[i] == 0 else ("[3] 삽입 [RL] - 자동 놓기" if la2[i] else "[3] 삽입 [RL]")))''',
         '''st = "에피소드 종료" if not al2[i] else ("[1] 집기 [RL]" if ph2[i] == 0 else ("[2] 이동+세우기 [cuRobo]" if bs2[i] < int(_BST[i]) else ("[3] 삽입 [RL] - 자동 놓기" if la2[i] else "[3] 삽입 [RL]")))''')
    repl("    is_fail = lambda i: bool(Hn[i] and swn[i] and ihn[i] >= 30 and stn[i, 2] <= 12 and stn[i, 1] > 20 and not sen[i] and trn[i] != 2)\n",
         "    is_fail = lambda i: bool(Hn[i] and not sen[i])  # hybrid: any failure after the hand-off\n")
    repl('''        elif is_fail(i): why[i] = (f"실패: {ihn[i]:.0f}° 쥠 → 세움(기울기 {stn[i, 2]:.0f}°), 축에서 {stn[i, 1]:.0f} mm 떨어져 넘김", (255, 140, 120))''',
         '''        elif i in _PLANFAIL: why[i] = (f"실패: cuRobo 계획 실패 ({_PLANFAIL[i]}), 손 안 {ihn[i]:.0f}°", (255, 140, 120))
        elif trn[i] == 2: why[i] = (f"실패: 떨어뜨림 (손 안 {ihn[i]:.0f}°)", (255, 140, 120))
        elif is_fail(i): why[i] = (f"실패: 삽입 못 함 (손 안 {ihn[i]:.0f}°)", (255, 140, 120))''')
    repl('''        elif not Hn[i]: why[i] = ("실패: 축 근처까지 못 옮김", (255, 140, 120))''', '''        elif not Hn[i]: why[i] = ("실패: 들어 올리지 못함", (255, 140, 120))''')
sys.argv[0] = SRC
exec(compile(s, SRC, "exec"), {"__name__": "__main__", "__file__": SRC, "MODE": MODE})
