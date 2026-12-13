# 12-09 regrasp v1 (user: "코드 작성하고 다음 실행해줘"; design experiments/2026-12-09_regrasp_design.md, simplified): text insertions into the
# source that scripts/curobo/hybrid_pipe.py builds (variable s, with its ins_before / ins_after / repl). Hybrid mode only, REGRASP=1:
# when the brake ends after a carry hand-off and the in-hand angle at that hand-off is >= REGRASP_DEG (60), the cuRobo plan is not
# requested; instead the arm holds the hand-off joints and the gripper opens for REGRASP_REL steps (25 = 0.5 s, the gear drops back
# onto the shelf floor), then the env goes back to the carry phase: the same carry RL policy grasps the gear again and makes a new
# hand-off (at most REGRASP_MAX = 1 regrasp per env). Version 1 re-grasps with the carry policy (no scripted top-down grasp), so no new
# cuRobo goal is needed to measure how often a second grasp comes out straighter.
# Output <out>_rg.pt: per env regrasp count, in-hand at the first hand-off, release step, back-to-carry step; hand_state in the main
# output then holds the LAST hand-off (the regrasp's one for regrasped envs).
ins_before("with torch.inference_mode():\n    for t in range(T):", r'''_RG = os.environ.get("REGRASP") == "1" and MODE == "hybrid"
_RG_DEG = float(os.environ.get("REGRASP_DEG", "60")); _RG_MAX = int(os.environ.get("REGRASP_MAX", "1")); _RG_REL = int(os.environ.get("REGRASP_REL", "25"))
_rg_rel = torch.zeros(N, dtype=torch.bool, device=dev); _rg_t0 = torch.full((N,), -1, device=dev); _rg_n = torch.zeros(N, dtype=torch.long, device=dev)
_rg_ih0 = torch.full((N,), float("nan"), device=dev); _rg_back = torch.full((N,), -1, device=dev); _rg_th0 = torch.full((N,), -1, device=dev)
if _RG: print(f"REGRASP on: gate in-hand >= {_RG_DEG} deg, release {_RG_REL} steps, max {_RG_MAX} per env", flush=True)
''')
repl('            elif MODE == "hybrid": _hyb_plan(torch.nonzero(_rdy).flatten(), t)\n', '''            elif MODE == "hybrid":
                if _RG:
                    _rgn = _rdy & (hand_state[:, 3] >= _RG_DEG) & (_rg_n < _RG_MAX)
                    if _rgn.any():
                        _rg_rel |= _rgn; _rg_t0[_rgn] = t; _rg_n[_rgn] += 1
                        _rg_ih0 = torch.where(_rgn & torch.isnan(_rg_ih0), hand_state[:, 3], _rg_ih0); _rg_th0 = torch.where(_rgn & (_rg_th0 < 0), t_hand, _rg_th0)
                    _rdy = _rdy & ~_rgn
                if _rdy.any(): _hyb_plan(torch.nonzero(_rdy).flatten(), t)
''')
ins_after("            b2 = b & False\n", '''            if _RG: act[_rg_rel & b, 6] = -1.0  # regrasp: open the gripper, arm holds the hand-off joints
''')
ins_after("        seated_any |= seat & alive\n", '''        if _RG and _rg_rel.any():
            _rgd = _rg_rel & (t - _rg_t0 >= _RG_REL)
            if _rgd.any():  # back to the carry policy
                _rg_rel &= ~_rgd; phase[_rgd] = 0; t_hand[_rgd] = -1; bstep[_rgd] = 0; _brk &= ~_rgd; _TL[_rgd] = 0; _off[_rgd] = 0
                hand_state[_rgd] = float("nan"); _rg_back[_rgd] = t
''')
ins_before("if a.out: torch.save(dict(ro_succ=", '''if _RG:
    _tr = _rg_n > 0; _rh = _tr & (t_hand >= 0) & (_rg_back >= 0) & (t_hand > _rg_back); _ih = hand_state[:, 3]
    _qq = lambda v: [round(float(x), 1) for x in torch.quantile(v.float(), torch.tensor([0.1, 0.5, 0.9], device=v.device))] if len(v) else []
    print(f"REGRASP tried {int(_tr.sum())} | re-handed {int(_rh.sum())} | in-hand before p10/50/90 {_qq(_rg_ih0[_tr])} | after {_qq(_ih[_rh])} "
          f"| after < 60: {int((_rh & (_ih < 60)).sum())} | seated among tried {int((_tr & seated_any).sum())} | drop-terminated among tried {int((_tr & (term == 2)).sum())}", flush=True)
    if a.out: torch.save(dict(rg_n=_rg_n.cpu(), rg_ih0=_rg_ih0.cpu(), rg_th0=_rg_th0.cpu(), rg_t0=_rg_t0.cpu(), rg_back=_rg_back.cpu(), deg=_RG_DEG, rel=_RG_REL), a.out[:-3] + "_rg.pt")
''')
