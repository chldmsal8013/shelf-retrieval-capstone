"""12-01: checkpoint selection for insert_mix. Reads evals/ev_{br,ro}_<k>_s<seed>.json.
mode 'top': top 4 iterations by seed-42 hand-over (ro) seated among those with bridge-end (br) seated >= BR_MIN -> prints them.
mode 'best': among the given iterations, the best 3-seed (42/7/123) ro mean with 3-seed br mean >= BR_MIN; prints the table and the pick.
BR_MIN = 48 (model_5700 on br: 52-55 on seed 42; keep the bridge path from regressing by more than ~ seed noise)."""
import glob, json, os, re, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evals"); BR_MIN = 48.0
def get(tag, k, s):
    f = os.path.join(D, f"ev_{tag}_{k}_s{s}.json")
    return json.load(open(f))["seated"] if os.path.exists(f) else None
if sys.argv[1] == "top":
    ks = sorted({int(re.search(r"ev_ro_(\d+)_s42", f).group(1)) for f in glob.glob(os.path.join(D, "ev_ro_*_s42.json"))})
    ok = [k for k in ks if (get("br", k, 42) or 0) >= BR_MIN] or ks
    print(" ".join(str(k) for k in sorted(ok, key=lambda k: -get("ro", k, 42))[:4]))
else:
    rows = []
    for k in map(int, sys.argv[2:]):
        ro = [get("ro", k, s) for s in (42, 7, 123)]; br = [get("br", k, s) for s in (42, 7, 123)]
        if None in ro or None in br: continue
        rows.append((k, sum(ro) / 3, sum(br) / 3, ro, br))
        print(f"{k} ro {[round(x, 1) for x in ro]} mean {sum(ro)/3:.1f} | br {[round(x, 1) for x in br]} mean {sum(br)/3:.1f}", file=sys.stderr)
    ok = [r for r in rows if r[2] >= BR_MIN] or rows
    print(max(ok, key=lambda r: r[1])[0])
