"""12-07 deck v3 data (user request 12-06): numbers for build_v3.js from the 12-07 final table (experiments/day_1207/F), the 12-06 one
(experiments/day_1206/F, = v2), the 12-07 queue stages (J_large / J_medium / I_small / J_small) and the all-RL three-gear demo (R3).
usage: python make_data_v3.py <out.json>   (run with the isaac venv: torch for the e2e result files)"""
import os, sys, json, glob, re, torch
R = os.path.expanduser("~/shelf_retrieval"); os.chdir(R); Q7 = "experiments/day_1207"; G = ("large", "medium", "small")
rd = lambda f: open(f).read().strip() if os.path.exists(f) else ""
def F(d): return {g: json.load(open(f"{d}/F/{g}.json")) for g in G if os.path.exists(f"{d}/F/{g}.json")}
def sv(pre, s):
    f = f"{pre}_s{s}.pt"; return 100 * float(torch.load(f, weights_only=False)["seated"].float().mean()) if os.path.exists(f) else None
def mean(pre, seeds):
    v = [sv(pre, s) for s in seeds]; return None if not pre or any(x is None for x in v) else sum(v) / len(v)
st = {}
for tag, g, m in (("J_large", "large", "hybrid"), ("J_medium", "medium", "hybrid"), ("I_small", "small", "rlonly"), ("J_small", "small", "hybrid")):
    O = f"{Q7}/{tag}"; s = rd(f"{O}/status.txt"); a = rd(f"{O}/start.txt").split() + ["", "", "", ""]
    pre0 = a[2] if a[2] not in ("", "-") else None
    best = rd(f"{O}/best_real.txt") or rd(f"{O}/best.txt"); k = re.search(r"model_(\d+)", best).group(1) if best else None
    cands = {}
    for f in glob.glob(f"{O}/e2e/ft*_s123.pt"):
        kk = re.search(r"ft(\d+)_s123", f).group(1); cands[kk] = mean(f"{O}/e2e/ft{kk}", (42, 7, 123))
    cj = json.load(open(f"{O}/compare.json")) if os.path.exists(f"{O}/compare.json") else {}
    rows = list(cj.values())
    k0 = re.search(r"model_(\d+)", a[1]).group(1) if re.search(r"model_(\d+)", a[1]) else None
    st[tag] = dict(gear=g, mode=m, k0=k0, status=s, ran=bool(s), adopted=s.startswith("adopted"), skipped=s.startswith("생략"), notrun=s.startswith("미실행"),
                   best=k, cands=cands, m5_before=mean(pre0, (42, 7, 123, 1001, 2002)), conf_before=mean(pre0, (1001, 2002)),
                   m5_after=mean(f"{O}/e2e/ft{k}" if k else None, (42, 7, 123, 1001, 2002)), conf_after=mean(f"{O}/e2e/ft{k}" if k else None, (1001, 2002)),
                   bins_after=[b[0] for b in rows[0]["bins"]] if len(rows) > 1 else None, bins_before=[b[0] for b in rows[1]["bins"]] if len(rows) > 1 else None,
                   drop_after=rows[0]["drop"] if len(rows) > 1 else None, drop_before=rows[1]["drop"] if len(rows) > 1 else None)
ck = {}
for g in G:
    h = rd(f"{Q7}/adopted_{g}.txt").split(); ck[g] = {"hybrid": h[2] if len(h) > 2 else ""}
    r = rd(f"{Q7}/adopted_allrl_{g}.txt").split(); ck[g]["allrl"] = r[1] if len(r) > 1 else ""
SO = f"{Q7}/S_grasp"; sst = rd(f"{SO}/status.txt"); sa = rd(f"{SO}/start.txt").split() + [""] * 7
def f60(pre, seeds=(42, 7, 123, 1001, 2002)):
    fs = [f"{pre}_s{s}.pt" for s in seeds]
    if not pre or not all(os.path.exists(f) for f in fs): return None
    H = torch.cat([torch.load(f, weights_only=False)["t_hand"] >= 0 for f in fs]); ih = torch.cat([torch.load(f, weights_only=False)["hand"][:, 3] for f in fs])
    return 100 * float((H & (ih >= 60)).sum()) / max(int(H.sum()), 1)
chains = {}
for ln in rd(f"{SO}/best.txt").splitlines():
    ch, k = ln.split(); p0 = sa[1] if ch == "hybrid" else sa[4]; p = f"{SO}/e2e/{ch}_c{k}"
    chains[ch] = dict(best=k, adopted=f"{ch}: adopted" in sst, m5_before=mean(p0, (42, 7, 123, 1001, 2002)), m5_after=mean(p, (42, 7, 123, 1001, 2002)),
                      conf_before=mean(p0, (1001, 2002)), conf_after=mean(p, (1001, 2002)), f60_before=f60(p0), f60_after=f60(p))
S = dict(status=sst, ran=bool(sst), chains=chains)
r3 = json.load(open(f"{Q7}/R3/summary.json")) if os.path.exists(f"{Q7}/R3/summary.json") else None
v3vid = {g: os.path.exists(f"final_videos/final_1207_v3/{g}_allrl_vs_hybrid.mp4") and f"{g}: J_large" not in rd("final_videos/final_1207_v3/NOTE.txt") for g in G}
out = dict(S=S, F=F(Q7), F2=F("experiments/day_1206"), stages=st, ckpt=ck, R3=r3, R3_status=rd(f"{Q7}/R3/status.txt"), R3_video=rd(f"{Q7}/R3/video.txt"), v3video=v3vid)
json.dump(out, open(sys.argv[1], "w"), indent=1); print(sys.argv[1])
