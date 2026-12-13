"""Monitor for Grasp-FromPregrasp-Large-V0 (11-30). Adapted from insert_bridge/monitor_bridge.py (same stop rules: NaN / inf in the
training log, training robot_blowup > 2 % over the last 100 iterations, training exits, wall clock > max hours; kill by PID).
Every 100 iterations: eval_grasp.py on model_<k>.pt (256 envs, seed 42, rules on, one episode per env) -> success, in-hand angle at
the lift (p50, share <= 15 deg), pre-lift gear displacement (p50), drop, push / tip terminations.
usage: python monitor_grasp.py <train_pid> <train_log> <run_name> <max_hours> [<out subdir>]"""
import json, os, re, signal, subprocess, sys, time

REPO = os.path.expanduser("~/shelf_retrieval")
PID, TRAIN_LOG, RUN_NAME, MAX_H = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
OUT = os.path.join(REPO, "experiments", "grasp_pregrasp", sys.argv[5] if len(sys.argv) > 5 else "scratch")
os.makedirs(os.path.join(OUT, "evals"), exist_ok=True)
PROG = open(os.path.join(OUT, "progress.log"), "a")
T0 = time.time()
KEYS = ("Mean reward", "Mean action std", "Mean episode length", "Episode_Reward/success_bonus", "Episode_Reward/grasp_hold",
        "Episode_Termination/gp_success", "Episode_Termination/gp_pushed", "Episode_Termination/gp_tipped",
        "Episode_Termination/object_dropping", "Episode_Termination/robot_blowup", "Episode_Termination/time_out")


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
    parts = re.split(r"Learning iteration\s+(\d+)/\d+", txt); its = {}
    for i in range(1, len(parts) - 1, 2):
        d = {}
        for k in KEYS:
            m = re.search(re.escape(k) + r":\s*(\S+)", parts[i + 1])
            if m: d[k] = m.group(1)
        its[int(parts[i])] = d
    return its, txt


def num(s):
    try: return float(s)
    except (TypeError, ValueError): return float("nan")


def run_dir():
    c = [d for d in os.listdir(os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5")) if d.endswith("_" + RUN_NAME)]
    return os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5", sorted(c)[-1]) if c else None


def evaluate(k, seed=42, ck=None, tag=None):
    if ck is None:
        for _ in range(60):
            rd = run_dir()
            if rd and os.path.exists(os.path.join(rd, f"model_{k}.pt")):
                ck = os.path.join(rd, f"model_{k}.pt"); break
            time.sleep(5)
        if ck is None: return None
        time.sleep(5)
    out = os.path.join(OUT, "evals", f"ev_{tag or k}_s{seed}")
    with open(out + ".out", "w") as f:
        subprocess.run(["timeout", "1800", "python", "-u", "experiments/grasp_pregrasp/eval_grasp.py", "--policy", ck, "--seed", str(seed),
                        "--num_envs", "256", "--rules", "on", "--out", out + ".json"], cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    return json.load(open(out + ".json")) if os.path.exists(out + ".json") else None


def fmt(k, r, d):
    ih = r["inhand_at_success_p10_50_90"] or [None] * 3
    return (f"it {k:5d} | SUCCESS {r['success']:5.1f}% (in-hand <=15: {r['success_inhand_le15']:5.1f}% of all) | in-hand at lift p50 {ih[1]} "
            f"(<=15 deg {r['inhand_le15_of_success']}% of successes) | pre-lift push mm p50 all {r['push_mm_all_p10_50_90'][1]} / success "
            f"{(r['push_mm_success_p10_50_90'] or [None] * 3)[1]} | drop {r['drop']:4.1f}% | term push {r['term_push']:4.1f}% tip {r['term_tip']:4.1f}% "
            f"timeout {r['timeout']:5.1f}% blowup {r['blowup']:4.1f}% | success step p50 {(r['success_step_p10_50_90'] or [None] * 3)[1]} | "
            f"train: reward {d.get('Mean reward')} std {d.get('Mean action std')} len {d.get('Mean episode length')} succ {d.get('Episode_Termination/gp_success')} "
            f"push {d.get('Episode_Termination/gp_pushed')} tip {d.get('Episode_Termination/gp_tipped')} blowup {d.get('Episode_Termination/robot_blowup')}")


def kill(reason):
    log(f"STOP: {reason}; killing training pid {PID}")
    try: os.kill(PID, signal.SIGTERM)
    except OSError: pass
    for _ in range(60):
        if not alive(): break
        time.sleep(2)
    if alive(): os.kill(PID, signal.SIGKILL)


if __name__ == "__main__":
    log(f"monitor start: pid {PID} run {RUN_NAME} max {MAX_H} h log {TRAIN_LOG}")
    done, reason, start_it = set(), None, None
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
                if k in done: continue
                r = evaluate(k); done.add(k)
                log(f"it {k}: eval failed / checkpoint missing" if r is None else fmt(k, r, its.get(k, {})))
                break
        if not alive():
            reason = f"training process exited (last iteration {last})"; log(reason); break
        if time.time() - T0 > MAX_H * 3600:
            reason = f"wall-clock limit {MAX_H} h reached at iteration {last}"; kill(reason); break
        time.sleep(30)
    rd = run_dir()
    if rd:
        saved = sorted(int(f[6:-3]) for f in os.listdir(rd) if f.startswith("model_") and f.endswith(".pt"))
        its, _ = parse_train()
        for k in [s for s in saved if s % 100 == 0 and s not in done] + ([saved[-1]] if saved and saved[-1] not in done else []):
            r = evaluate(k); done.add(k)
            if r: log(fmt(k, r, its.get(k, {})) + " (post-run eval)")
    log(f"MONITOR DONE: {reason}")
