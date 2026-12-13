"""Merge recorded hand-off states: python merge.py <out.pt> <rec files...>"""
import sys, torch
D = [torch.load(f, weights_only=False) for f in sys.argv[2:]]; D = [d for d in D if d]
K = [k for k, v in D[0].items() if torch.is_tensor(v) and v.dim() >= 1 and k != "peg_xy"]
out = {k: torch.cat([d[k] for d in D]) for k in K}
out["seed"] = torch.cat([torch.full((len(d["q"]),), int(d["seed"])) for d in D]); out["joint_names"] = D[0]["joint_names"]
torch.save(out, sys.argv[1]); print("merged", len(out["q"]), "states from", len(D), "files ->", sys.argv[1])
