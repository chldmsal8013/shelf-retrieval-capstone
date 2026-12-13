"""Compare end-to-end pipeline runs (pipeline/<tag>_s<seed>.pt from run_pipe.sh) per seed and per in-hand angle bin
at hand-off (<=15, 15-30, 30-60, 60+ deg). Seated % is over all 256 envs; per-bin % is over hand-offs in that bin.
usage: python compare.py <tag> [<tag> ...] [--seeds 42 7 123 1001 2002] [--md out.md]"""
import argparse, os, torch

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")
p = argparse.ArgumentParser(); p.add_argument("tags", nargs="+"); p.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123, 1001, 2002])
p.add_argument("--md", default=None); a = p.parse_args()
BINS = ((0, 15), (15, 30), (30, 60), (60, 181))
lines = []
def out(s): print(s); lines.append(s)

out("| run | seed | handed off | seated (all) | seated / handed off | " + " | ".join(f"in-hand {lo}-{hi if hi < 181 else ''}" for lo, hi in BINS) + " |")
out("|---|---|---|---|---|" + "---|" * len(BINS))
for tag in a.tags:
    agg = dict(N=0, H=0, S=0, bins=[[0, 0] for _ in BINS])
    for groups in ((s,) for s in a.seeds):
        s = groups[0]; f = os.path.join(D, f"{tag}_s{s}.pt")
        if not os.path.exists(f): out(f"| {tag} | {s} | missing | | | " + " | " * len(BINS)); continue
        d = torch.load(f, weights_only=False); H = d["t_hand"] >= 0; S = d["seated"].bool(); ang = d["hand"][:, 3]
        N = len(S); agg["N"] += N; agg["H"] += int(H.sum()); agg["S"] += int(S.sum())
        cells = []
        for i, (lo, hi) in enumerate(BINS):
            m = H & (ang >= lo) & (ang < hi); n, k = int(m.sum()), int((S & m).sum())
            agg["bins"][i][0] += n; agg["bins"][i][1] += k
            cells.append(f"{100 * k / max(n, 1):.1f}% ({k}/{n})")
        out(f"| {tag} | {s} | {100 * H.float().mean():.1f}% | {100 * S.float().mean():.1f}% | {100 * int(S.sum()) / max(int(H.sum()), 1):.1f}% | " + " | ".join(cells) + " |")
    if agg["N"]:
        cells = [f"{100 * k / max(n, 1):.1f}% ({k}/{n})" for n, k in agg["bins"]]
        out(f"| **{tag}** | all | {100 * agg['H'] / agg['N']:.1f}% | **{100 * agg['S'] / agg['N']:.1f}%** | {100 * agg['S'] / max(agg['H'], 1):.1f}% | " + " | ".join(cells) + " |")
if a.md: open(a.md, "w").write("\n".join(lines) + "\n")
