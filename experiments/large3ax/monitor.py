"""Overnight monitor for the large-gear 3-axle low-start run (11-26).

Every 100 iterations: deterministic eval of model_<k>.pt on normal starts (band 0), seed 42, 256 envs
(scratchpad place_rollout_3ax.py) -> inserted / drop / blowup / reached xy < 3 cm, plus the training-log numbers at k.
Stop rules (training killed by PID):
  - NaN / inf in the training log, or the training process exits early
  - repeated blow-ups: training robot_blowup termination > 2% averaged over the last 100 iterations, or eval blowup > 2%
    in two consecutive evals
  - k >= 300 with eval inserted 0% and reached-3cm not above the first eval (+1 pt)
  - wall clock > max hours
usage: python monitor.py <train_pid> <train_log> <run_name> <max_hours> <max_iterations>
"""
import os
import re
import signal
import subprocess
import sys
import time

REPO = os.path.expanduser("~/shelf_retrieval")
S = "/tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad"
OUT = os.path.join(REPO, "experiments", "large3ax")
TASK = "Isaac-ShelfRetrieval-Place-LowStart-Large-3Axle-V0"
PID, TRAIN_LOG, RUN_NAME, MAX_H, MAX_IT = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
os.makedirs(os.path.join(OUT, "evals"), exist_ok=True)
PROG = open(os.path.join(OUT, "progress.log"), "a")
T0 = time.time()


def log(msg):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    PROG.write(line + "\n"); PROG.flush(); print(line, flush=True)


def alive():
    try:
        os.kill(PID, 0)
        return True
    except OSError:
        return False


def parse_train():
    txt = open(TRAIN_LOG, errors="ignore").read()
    parts = re.split(r"Learning iteration\s+(\d+)/\d+", txt)
    its = {}
    for i in range(1, len(parts) - 1, 2):
        body = parts[i + 1]; d = {}
        for k in ("Mean reward", "Mean value loss", "Mean surrogate loss", "Mean action std", "Latch/seated",
                  "Episode_Termination/object_dropping", "Episode_Termination/robot_blowup", "Mean episode length"):
            m = re.search(re.escape(k) + r":\s*(\S+)", body)
            if m:
                d[k] = m.group(1)
        its[int(parts[i])] = d
    return its, txt


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def evaluate(k):
    ck = None
    for _ in range(60):
        cands = [d for d in os.listdir(os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5")) if d.endswith("_" + RUN_NAME)]
        if cands:
            ck = os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5", sorted(cands)[-1], f"model_{k}.pt")
            if os.path.exists(ck):
                break
        time.sleep(5)
    if ck is None or not os.path.exists(ck):
        return None
    time.sleep(5)  # let the save finish
    out = os.path.join(OUT, "evals", f"eval_{k}_s42.out")
    env = dict(os.environ, SHELF_PLACE_LOWSTART_BAND_FRAC="0")
    with open(out, "w") as f:
        subprocess.run(["timeout", "1500", "python", "-u", os.path.join(S, "place_rollout_3ax.py"), "--task", TASK,
                        "--checkpoint", ck, "--seed", "42"], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
    t = open(out, errors="ignore").read()
    g = lambda pat: (re.search(pat, t).group(1) if re.search(pat, t) else "nan")
    return dict(inserted=num(g(r"inserted\s+([0-9.]+)%")), drop=num(g(r"drop\s+([0-9.]+)%")),
                blowup=num(g(r"blowup\s+([0-9.]+)%")), reach3=num(g(r"reached xy<3cm\s+([0-9.]+)%")),
                reach4mm=num(g(r"xy<4mm\s+([0-9.]+)%")))


def kill(reason):
    log(f"STOP: {reason}; killing training pid {PID}")
    try:
        os.kill(PID, signal.SIGTERM)
    except OSError:
        pass
    for _ in range(60):
        if not alive():
            break
        time.sleep(2)
    if alive():
        os.kill(PID, signal.SIGKILL)


log(f"monitor start: pid {PID} run {RUN_NAME} max {MAX_H} h max_it {MAX_IT} log {TRAIN_LOG}")
log("columns: it | eval(det, normal starts, s42, 256): inserted drop blowup reach<3cm reach<4mm | train@it: reward std Latch/seated drop blowup(mean last 100 it)")
done_evals, evals, reason, bad_blow = set(), [], None, 0
while True:
    its, txt = parse_train()
    last = max(its) if its else -1
    # NaN / inf in the logged numbers or rsl_rl's NaN check
    bad = [k for k, d in its.items() for v in d.values() if v.lower() in ("nan", "inf", "-inf")]
    if bad or re.search(r"(?i)nan detected|contains nan|non-finite", txt):
        reason = f"NaN/inf in training log (iterations {sorted(set(bad))[:5]})"; kill(reason); break
    recent = [num(its[i].get("Episode_Termination/robot_blowup")) for i in range(max(0, last - 99), last + 1) if i in its]
    if len(recent) >= 50 and sum(recent) / len(recent) > 0.02:
        reason = f"repeated blow-ups: training robot_blowup mean {sum(recent) / len(recent):.3f} over iterations {last - 99}-{last}"
        kill(reason); break
    # evals every 100 iterations (checkpoint saved every 25)
    for k in range(100, last + 1, 100):
        if k in done_evals:
            continue
        r = evaluate(k); done_evals.add(k)
        if r is None:
            log(f"it {k}: checkpoint missing, eval skipped"); continue
        d = its.get(k, {}); rb = [num(its[i].get("Episode_Termination/robot_blowup")) for i in range(k - 99, k + 1) if i in its]
        log(f"it {k:5d} | inserted {r['inserted']:5.1f}% drop {r['drop']:5.1f}% blowup {r['blowup']:4.1f}% reach<3cm {r['reach3']:5.1f}% reach<4mm {r['reach4mm']:5.1f}% "
            f"| reward {d.get('Mean reward')} std {d.get('Mean action std')} seated {d.get('Latch/seated')} drop {d.get('Episode_Termination/object_dropping')} "
            f"blowup {sum(rb) / max(1, len(rb)):.4f}")
        evals.append((k, r))
        bad_blow = bad_blow + 1 if r["blowup"] > 2.0 else 0
        if bad_blow >= 2:
            reason = f"repeated blow-ups in eval (>2% at two consecutive checks, last it {k})"; break
        if k >= 300 and r["inserted"] == 0.0 and r["reach3"] <= evals[0][1]["reach3"] + 1.0:
            reason = (f"no progress: it {k} inserted 0%, reach<3cm {r['reach3']:.1f}% vs {evals[0][1]['reach3']:.1f}% at it "
                      f"{evals[0][0]}")
            break
    if reason:
        if alive():
            kill(reason)
        break
    if not alive():
        its, txt = parse_train(); last = max(its) if its else -1
        if last >= MAX_IT - 1:
            reason = f"training finished (last iteration {last})"
        else:
            tb = txt[txt.rfind("Traceback"):][:1500] if "Traceback" in txt else txt[-1500:]
            reason = f"training process exited early at iteration {last}; log tail:\n{tb}"
        log(reason); break
    if time.time() - T0 > MAX_H * 3600:
        reason = f"wall-clock limit {MAX_H} h reached at iteration {last}"; kill(reason); break
    time.sleep(30)

# final evals for the remaining 100-multiples and the last checkpoint
its, _ = parse_train(); last = max(its) if its else -1
cands = [d for d in os.listdir(os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5")) if d.endswith("_" + RUN_NAME)]
if cands:
    rd = os.path.join(REPO, "logs/rsl_rl/shelf_retrieval_ur5", sorted(cands)[-1])
    saved = sorted(int(f[6:-3]) for f in os.listdir(rd) if f.startswith("model_") and f.endswith(".pt"))
    for k in [s for s in saved if s % 100 == 0 and s not in done_evals and s > 0] + ([saved[-1]] if saved and saved[-1] not in done_evals else []):
        r = evaluate(k); done_evals.add(k)
        if r:
            log(f"it {k:5d} | inserted {r['inserted']:5.1f}% drop {r['drop']:5.1f}% blowup {r['blowup']:4.1f}% reach<3cm {r['reach3']:5.1f}% reach<4mm {r['reach4mm']:5.1f}% | (post-run eval)")
log(f"MONITOR DONE: {reason}")
