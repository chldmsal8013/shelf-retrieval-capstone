"""Monitor for the CarryFix3-Large fine-tune (11-28, resumed from CarryFix2-Large model_8200; copy of carryfix2_large/monitor.py).

Every 100 iterations: full pipeline eval of model_<k>.pt with experiments/shelf_diag/pipeline_shelf.py (carry policy ->
bridge -> scripted insertion, 256 envs, seed 42, shelf-contact monitor) and logs
  grasp (physical), lifted grasp, hand-off <= 15 deg (of hand-offs / of all), reach (held within 3 cm of the axle),
  seated end to end, drop, blowup, + wall push (gear touched a shelf-1 side / back wall before the lift, % of lifted
  grasps) and in-hand angle at the grasp (when the lifted grasp starts: p50, <= 15 deg share).
Stop rules (training killed by PID): NaN / inf in the training log; training robot_blowup > 2 % averaged over the last 100
iterations (repeated blow-ups); training exits; wall clock > max hours (4 h).
usage: python monitor.py <train_pid> <train_log> <run_name> <max_hours>"""
import os, re, signal, subprocess, sys, time
import numpy as np, torch

REPO = os.path.expanduser("~/shelf_retrieval")
TASK = "Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0"
PID, TRAIN_LOG, RUN_NAME, MAX_H = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
OUT = os.path.join(REPO, "experiments", "carryfix3_large")
os.makedirs(os.path.join(OUT, "evals"), exist_ok=True)
PROG = open(os.path.join(OUT, "progress.log"), "a")
T0 = time.time()


def log(msg):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    PROG.write(line + "\n"); PROG.flush(); print(line, flush=True)


def alive():
    try:
        os.kill(PID, 0); return True
    except OSError:
        return False


def parse_train():
    txt = re.sub(r"\x1b\[[0-9;]*m", "", open(TRAIN_LOG, errors="ignore").read())
    parts = re.split(r"Learning iteration\s+(\d+)/\d+", txt)
    its = {}
    for i in range(1, len(parts) - 1, 2):
        body = parts[i + 1]; d = {}
        for k in ("Mean reward", "Mean action std", "Episode_Reward/gear_wall", "Episode_Reward/vertical_approach",
                  "Episode_Reward/ceiling_lip", "Episode_Reward/inhand_angle", "Episode_Termination/object_dropping",
                  "Episode_Termination/robot_blowup"):
            m = re.search(re.escape(k) + r":\s*(\S+)", body)
            if m: d[k] = m.group(1)
        its[int(parts[i])] = d
    return its, txt


def num(s):
    try: return float(s)
    except (TypeError, ValueError): return float("nan")


def run_dir():
    c = [d for d in os.listdir(os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5")) if d.endswith("_" + RUN_NAME)]
    return os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5", sorted(c)[-1]) if c else None


def metrics(pt, txt):
    """Numbers from one pipeline_shelf run (.pt + stdout)."""
    d = torch.load(pt, weights_only=False)
    g = lambda pat: num(re.search(pat, txt).group(1)) if re.search(pat, txt) else float("nan")
    N = len(d["seated"]); L = d["lift_ever"].numpy().astype(bool); H = d["t_hand"].numpy() >= 0
    ha = d["hand"][:, 3].numpy(); il = d["inhand_lift"].numpy(); term = d["term"].numpy()
    mon = d["mon"]; names = mon["box_names"]; ev = mon["events"].numpy()
    walls = [names.index(b) for b in ("shelf_left_wall", "shelf_right_wall", "shelf_back_wall")]
    pushed = np.zeros(N, bool)
    m = (ev[:, 1] == 2) & (ev[:, 4] == 0) & np.isin(ev[:, 2], walls)
    pushed[np.unique(ev[m, 0]).astype(int)] = True
    return dict(grasp=100 * d["phys_ever"].float().mean().item(), lifted=100 * L.mean(), ho=100 * H.mean(),
                le15=100 * (H & (ha <= 15)).sum() / max(H.sum(), 1), le15_all=100 * (H & (ha <= 15)).mean(),
                reach=g(r"within 3 cm \(xy\) of the peg ([0-9.]+)%"), seated=100 * d["seated"].float().mean().item(),
                drop=100 * (term == 2).mean(), blow=100 * (term == 3).mean(),
                wall=100 * (pushed & L).sum() / max(L.sum(), 1), grasp_tilt=float(np.nanmedian(il[L])) if L.any() else float("nan"),
                grasp_le15=100 * (L & (il <= 15)).sum() / max(L.sum(), 1))


def evaluate(k, seed=42, ck=None):
    if ck is None:
        for _ in range(60):
            rd = run_dir()
            if rd and os.path.exists(os.path.join(rd, f"model_{k}.pt")):
                ck = os.path.join(rd, f"model_{k}.pt"); break
            time.sleep(5)
        if ck is None: return None
        time.sleep(5)
    out = os.path.join(OUT, "evals", f"eval_{k}_s{seed}")
    env = dict(os.environ, TASK=TASK, GEAR="keep")
    with open(out + ".out", "w") as f:
        subprocess.run(["timeout", "3000", "python", "-u", "experiments/shelf_diag/pipeline_shelf.py", "--fk_dir", "scripts/pipeline",
                        "--seed", str(seed), "--num_envs", "256", "--carry", ck, "--out", out + ".pt"], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
    if not os.path.exists(out + ".pt"): return None
    return metrics(out + ".pt", open(out + ".out", errors="ignore").read())


def fmt(k, r, d):
    return (f"it {k:5d} | grasp {r['grasp']:5.1f}% lifted {r['lifted']:5.1f}% handoff {r['ho']:5.1f}% <=15 {r['le15']:5.1f}% of hand-offs ({r['le15_all']:4.1f}% all) "
            f"| reach3cm {r['reach']:5.1f}% SEATED {r['seated']:5.1f}% drop {r['drop']:5.1f}% blowup {r['blow']:4.1f}% "
            f"| wall push {r['wall']:5.1f}% grasp tilt p50 {r['grasp_tilt']:5.1f} (<=15 {r['grasp_le15']:5.1f}%) "
            f"| train: reward {d.get('Mean reward')} std {d.get('Mean action std')} wall {d.get('Episode_Reward/gear_wall')} "
            f"vert {d.get('Episode_Reward/vertical_approach')} lip {d.get('Episode_Reward/ceiling_lip')} drop {d.get('Episode_Termination/object_dropping')}")


def kill(reason):
    log(f"STOP: {reason}; killing training pid {PID}")
    try: os.kill(PID, signal.SIGTERM)
    except OSError: pass
    for _ in range(60):
        if not alive(): break
        time.sleep(2)
    if alive(): os.kill(PID, signal.SIGKILL)


if __name__ == "__main__":
    log(f"monitor start: pid {PID} run {RUN_NAME} task {TASK} max {MAX_H} h log {TRAIN_LOG}")
    done_evals, reason, start_it = set(), None, None
    while True:
        its, txt = parse_train()
        if its and start_it is None: start_it = min(its)
        last = max(its) if its else -1
        bad = [k for k, d in its.items() for v in d.values() if v.lower() in ("nan", "inf", "-inf")]
        if bad or re.search(r"(?i)nan detected|contains nan|non-finite", txt):
            reason = f"NaN/inf in training log (iterations {sorted(set(bad))[:5]})"; kill(reason); break
        recent = [num(its[i].get("Episode_Termination/robot_blowup")) for i in range(max(0, last - 99), last + 1) if i in its]
        if len(recent) >= 50 and sum(recent) / len(recent) > 0.02:
            reason = f"repeated blow-ups: training robot_blowup mean {sum(recent) / len(recent):.3f} over iterations {last - 99}-{last}"; kill(reason); break
        if start_it is not None:
            for k in range((start_it // 100 + 1) * 100, last + 1, 100):
                if k in done_evals: continue
                r = evaluate(k); done_evals.add(k)
                log(f"it {k}: eval failed / checkpoint missing" if r is None else fmt(k, r, its.get(k, {})))
                break  # re-check the stop rules between evals
        if not alive():
            reason = f"training process exited (last iteration {last})"; log(reason); break
        if time.time() - T0 > MAX_H * 3600:
            reason = f"wall-clock limit {MAX_H} h reached at iteration {last}"; kill(reason); break
        time.sleep(30)
    rd = run_dir()
    if rd:
        saved = sorted(int(f[6:-3]) for f in os.listdir(rd) if f.startswith("model_") and f.endswith(".pt"))
        its, _ = parse_train()
        for k in [s for s in saved if s % 100 == 0 and s not in done_evals] + ([saved[-1]] if saved and saved[-1] not in done_evals else []):
            r = evaluate(k); done_evals.add(k)
            if r: log(fmt(k, r, its.get(k, {})) + " (post-run eval)")
    log(f"MONITOR DONE: {reason}")
