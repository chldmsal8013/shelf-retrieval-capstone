"""Geometric shelf-contact monitor (11-27, test only: reads the scene, changes nothing).

Shelf parts are axis-aligned cuboids (cfg.scene entries with a CuboidCfg spawn) plus the peg base (USD, as its AABB).
Robot bodies and the gear are represented by points sampled from their render meshes (USD, instance proxies), moved
with the body poses every step. A group touches a part when any of its points is within MARGIN of the box (signed
distance; < 0 = inside). Groups: gripper (wrist_3 + all gripper bodies), arm (upper arm, forearm, wrist 1-2), gear.
Render meshes approximate the collision shapes, so a contact here means "within ~3 mm", not a PhysX contact report.
Edge contact: the closest point is within EDGE of two or more box faces (box edge / corner, e.g. the shelf front lip)."""
import numpy as np, torch
from pxr import Usd, UsdGeom
import omni.usd
import isaaclab.sim as sim_utils

MARGIN, EDGE = 0.003, 0.015
ARM_BODIES = ("upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link")
SKIP_BODIES = ("base_link_inertia", "base_link", "shoulder_link", "world", "base")


def _mesh_points(stage, root_prim, max_pts):
    xc = UsdGeom.XformCache(0); acc = []
    for p_ in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        if p_.IsA(UsdGeom.Mesh):
            pts = UsdGeom.Mesh(p_).GetPointsAttr().Get()
            if pts is None or len(pts) == 0: continue
            M = np.array(xc.ComputeRelativeTransform(p_, root_prim)[0]); PP = np.array(pts, float)
            acc.append(PP @ M[:3, :3] + M[3, :3])
    if not acc: return None
    P = np.concatenate(acc)
    if len(P) > max_pts: P = P[np.random.default_rng(0).choice(len(P), max_pts, replace=False)]
    return P


def _qrot(q, v):  # q (N,4) wxyz, v (N,P,3)
    w, x, y, z = q[:, 0:1, None], q[:, 1:2, None], q[:, 2:3, None], q[:, 3:4, None]
    u = torch.cat([x, y, z], -1)  # (N,1,3)
    t = 2 * torch.cross(u.expand_as(v), v, dim=-1)
    return v + w * t + torch.cross(u.expand_as(v), t, dim=-1)


class ShelfMonitor:
    def __init__(self, env, cfg):
        e = self.e = env; self.dev = e.device; self.N = e.num_envs; self.O = e.scene.env_origins
        stage = omni.usd.get_context().get_stage()
        names, lo, hi = [], [], []
        for k, v in vars(cfg.scene).items():
            sp = getattr(v, "spawn", None)
            if isinstance(sp, sim_utils.CuboidCfg) and getattr(v, "init_state", None) is not None:
                c = np.array(v.init_state.pos, float); h = np.array(sp.size, float) / 2
                names.append(k); lo.append(c - h); hi.append(c + h)
        peg = stage.GetPrimAtPath("/World/envs/env_0/Peg")
        if peg.IsValid():
            bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(peg).ComputeAlignedRange()
            o0 = self.O[0].cpu().numpy(); names.append("peg_base"); lo.append(np.array(bb.GetMin()) - o0); hi.append(np.array(bb.GetMax()) - o0)
        self.box_names = names
        self.c = torch.tensor((np.array(lo) + np.array(hi)) / 2, device=self.dev, dtype=torch.float32)
        self.h = torch.tensor((np.array(hi) - np.array(lo)) / 2, device=self.dev, dtype=torch.float32)
        print("MONITOR boxes", {n: (np.round(l, 3).tolist(), np.round(u, 3).tolist()) for n, l, u in zip(names, lo, hi)}, flush=True)
        robot = e.scene["robot"]; self.robot = robot; self.obj = e.scene["object"]
        rroot = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        self.bodies, pts, grp = [], [], []
        for bi, bn in enumerate(robot.body_names):
            if bn in SKIP_BODIES: continue
            if bn in ARM_BODIES: g = 1
            elif bn == "wrist_3_link" or any(k in bn.lower() for k in ("finger", "knuckle", "robotiq", "gripper", "pad", "tool", "flange")): g = 0
            else: continue
            prs = [p_ for p_ in Usd.PrimRange(rroot, Usd.TraverseInstanceProxies()) if p_.GetName() == bn]
            if not prs: continue
            P = _mesh_points(stage, prs[0], 400 if g == 1 else 200)
            if P is None: continue
            self.bodies.append(bi); pts.append(torch.tensor(P, device=self.dev, dtype=torch.float32)); grp.append(g)
        self.body_pts, self.body_grp = pts, grp
        gp = _mesh_points(stage, stage.GetPrimAtPath("/World/envs/env_0/Object"), 400)
        self.gear_pts = torch.tensor(gp, device=self.dev, dtype=torch.float32)
        print("MONITOR gripper bodies", [robot.body_names[b] for b, g in zip(self.bodies, grp) if g == 0],
              "| arm bodies", [robot.body_names[b] for b, g in zip(self.bodies, grp) if g == 1], "| gear pts", len(gp), flush=True)
        self.GROUPS = ("gripper", "arm", "gear"); B = len(names)
        self.prev = torch.zeros(self.N, 3, B, dtype=torch.bool, device=self.dev)
        self.count = torch.zeros(self.N, 3, B, dtype=torch.long, device=self.dev)
        self.steps = torch.zeros(self.N, 3, B, dtype=torch.long, device=self.dev)
        self.first_t = torch.full((self.N, 3, B), -1, dtype=torch.long, device=self.dev)
        self.events = []  # (env, group, box, t, phase code, x, y, z, edge)
        self.floor_idx = names.index("shelf_floor") if "shelf_floor" in names else -1

    def _sdf(self, P):  # P (N,M,3) env frame -> (N,B) min signed distance, (N,B,3) closest point
        q = (P[:, :, None, :] - self.c[None, None]).abs() - self.h[None, None]  # (N,M,B,3)
        d = q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0)
        dm, im = d.min(dim=1)  # (N,B)
        cp = torch.gather(P, 1, im[..., None].expand(-1, -1, 3))
        qc = torch.gather(q, 1, im[:, None, :, None].expand(-1, 1, -1, 3))[:, 0]  # (N,B,3)
        edge = ((qc.abs() < EDGE).sum(-1) >= 2)
        return dm, cp, edge

    def update(self, t, alive, phase_code, gear_lifted_ever):
        """phase_code (N,) long: 0 before the first lifted grasp, 1 carrying, 2 bridge / insertion, 3 after a loss."""
        rb = self.robot.data; O = self.O[:, None, :]
        dmin = []; cps = []; edges = []
        for g in (0, 1):
            Ps = [(_qrot(rb.body_quat_w[:, b], P[None].expand(self.N, -1, -1)) + rb.body_pos_w[:, b][:, None, :] - O)
                  for b, P, gg in zip(self.bodies, self.body_pts, self.body_grp) if gg == g]
            d, cp, ed = self._sdf(torch.cat(Ps, 1)); dmin.append(d); cps.append(cp); edges.append(ed)
        Pg = _qrot(self.obj.data.root_quat_w, self.gear_pts[None].expand(self.N, -1, -1)) + self.obj.data.root_pos_w[:, None, :] - O
        d, cp, ed = self._sdf(Pg); dmin.append(d); cps.append(cp); edges.append(ed)
        D = torch.stack(dmin, 1); CP = torch.stack(cps, 1); ED = torch.stack(edges, 1)  # (N,3,B[,3])
        on = (D < MARGIN) & alive[:, None, None]
        if self.floor_idx >= 0:  # gear resting on the shelf-1 floor before it was ever lifted is not a contact
            on[:, 2, self.floor_idx] &= gear_lifted_ever
        new = on & ~self.prev
        self.count += new.long(); self.steps += on.long()
        self.first_t = torch.where(new & (self.first_t < 0), torch.full_like(self.first_t, t), self.first_t)
        if new.any():
            idx = torch.nonzero(new)
            cp = CP[idx[:, 0], idx[:, 1], idx[:, 2]]; ed = ED[idx[:, 0], idx[:, 1], idx[:, 2]]
            ph = phase_code[idx[:, 0]]
            self.events.append(torch.cat([idx.float(), torch.full((len(idx), 1), float(t), device=self.dev), ph[:, None].float(), cp, ed[:, None].float()], 1).cpu())
        self.prev = on
        return D

    def dump(self):
        ev = torch.cat(self.events) if self.events else torch.zeros(0, 9)
        return dict(box_names=self.box_names, groups=self.GROUPS, count=self.count.cpu(), steps=self.steps.cpu(), first_t=self.first_t.cpu(),
                    events=ev, event_cols=["env", "group", "box", "t", "phase", "x", "y", "z", "edge"])
