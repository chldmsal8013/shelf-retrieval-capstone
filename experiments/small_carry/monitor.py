"""Monitor for the small-gear carry fine-tune (11-27, Place-CarryFix-Small-V0, resumed from medium CarryFix model_4600).
Copy of experiments/large_carry/monitor.py + strict grasp metric (lifted: root z > 0.25) and release ramp (env RAMP=25).

Every 100 iterations: full pipeline eval of model_<k>.pt (scratchpad pipeline_gear.py: carry policy -> bridge -> scripted
insertion; TASK=CarryFix-Large, GEAR=keep, 256 envs, seed 42) -> physical grasp, reach (held within 3 cm of the peg),
in-hand angle at hand-off (share <= 15 deg), seated end to end, drop; plus training numbers.
Stop rules (training killed by PID): NaN / inf in the training log; training robot_blowup > 2 % averaged over the last 100
iterations; training exits; wall clock > max hours (user rule: 4 h; at the end the user criterion "end-to-end < ~20 % and
<= 15 deg share not rising" is judged in the summary).
usage: python monitor.py <train_pid> <train_log> <run_name> <max_hours> <task> <out_subdir>"""
import os
import re
import signal
import subprocess
import sys
import time

REPO = os.path.expanduser("~/shelf_retrieval")
S = "/tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad"
PID, TRAIN_LOG, RUN_NAME, MAX_H, TASK, SUB = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6]
OUT = os.path.join(REPO, "experiments", SUB)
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
        for k in ("Mean reward", "Mean action std", "Episode_Reward/inhand_angle", "Episode_Reward/approach_speed",
                  "Episode_Termination/object_dropping", "Episode_Termination/robot_blowup"):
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


def evaluate(k):
    ck = None
    for _ in range(60):
        rd = run_dir()
        if rd:
            ck = os.path.join(rd, f"model_{k}.pt")
            if os.path.exists(ck): break
        time.sleep(5)
    if ck is None or not os.path.exists(ck): return None
    time.sleep(5)
    out = os.path.join(OUT, "evals", f"eval_{k}_s42.out")
    env = dict(os.environ, TASK=TASK, GEAR="keep", RAMP=os.environ.get("RAMP", "25"))
    with open(out, "w") as f:
        subprocess.run(["timeout", "2400", "python", "-u", os.path.join(S, "pipeline_gear.py"), "--fk_dir", os.path.join(S, "pipe_fk"),
                        "--seed", "42", "--carry", ck], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
    t = open(out, errors="ignore").read()
    g = lambda pat: num(re.search(pat, t).group(1)) if re.search(pat, t) else float("nan")
    return dict(lift=g(r"lifted grasp \(.*?\) ([0-9.]+)%"), grasp=g(r"physical grasp \(.*?\) ([0-9.]+)%"), reach=g(r"within 3 cm \(xy\) of the peg ([0-9.]+)%"),
                ho=g(r"handed off \(env mask\) ([0-9.]+)%"), le15=g(r"<=15 deg ([0-9.]+)%"), le15_all=g(r"of all envs <=15: ([0-9.]+)%"),
                p50=g(r"\| p50 ([0-9.na]+)"), seated=g(r"seated ([0-9.]+)% \| drop"), drop=g(r"\| drop ([0-9.]+)% blowup"),
                blow=g(r"% blowup ([0-9.]+)%"))


def kill(reason):
    log(f"STOP: {reason}; killing training pid {PID}")
    try: os.kill(PID, signal.SIGTERM)
    except OSError: pass
    for _ in range(60):
        if not alive(): break
        time.sleep(2)
    if alive(): os.kill(PID, signal.SIGKILL)


def fmt(k, r, d):
    return (f"it {k:5d} | lifted grasp {r['lift']:5.1f}% (z>0.215: {r['grasp']:5.1f}%) reach3cm {r['reach']:5.1f}% handoff {r['ho']:5.1f}% | in-hand<=15 {r['le15']:5.1f}% of hand-offs "
            f"({r['le15_all']:4.1f}% of all) p50 {r['p50']:5.1f} | SEATED {r['seated']:5.1f}% drop {r['drop']:5.1f}% blowup {r['blow']:4.1f}% "
            f"| train: reward {d.get('Mean reward')} std {d.get('Mean action std')} inhand {d.get('Episode_Reward/inhand_angle')} "
            f"speed {d.get('Episode_Reward/approach_speed')} drop {d.get('Episode_Termination/object_dropping')}")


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
            log(f"it {k}: checkpoint missing, eval skipped" if r is None else fmt(k, r, its.get(k, {})))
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
