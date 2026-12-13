"""12-01 night COPY of insert_mix/monitor_mix.py: OUT / TASK / held-out sets from env INS_OUT, INS_TASK, INS_TESTS ("tag=file,...").
12-01 COPY for Place-InsertFromBridge-Large-V2 (insert_mix): every 100 iterations evaluates BOTH held-out sets (bridge-end test.pt
= "br", reorient hand-over ro_test.pt = "ro"), seed 42, V1 task; logs one line per set. Original: Monitor for the InsertFromBridge-Large-V0 fine-tune (11-29, from model_3200, init_bridge.py). Copy of insert_handoff_v1/monitor_v1.py
with insert_bridge/eval_release.py (bridge task, held-out bridge-end states record/test.pt); logs the gear state at release (xy, tilt,
speed) for seated and failed releases. Originally: copy of
insert_handoff/monitor.py with eval_release.py (V1 task): also logs the release step (steps after hand-off) and drops
before / after release, overall and per in-hand bin.
Every 100 iterations: eval_insert.py on model_<k>.pt (held-out hand-off states record/test.pt, 256 envs, seed 42, one
episode per env) -> seated overall and per in-hand angle bin of the start state (<=15, 15-30, 30-60, 60+ deg), released,
drop, blowup, timeout. Stop rules (training killed by PID): NaN / inf in the training log; training robot_blowup > 2 %
averaged over the last 100 iterations (repeated blow-ups); training exits; wall clock > max hours.
usage: python monitor.py <train_pid> <train_log> <run_name> <max_hours>"""
import json, os, re, signal, subprocess, sys, time

REPO = os.path.expanduser("~/shelf_retrieval")
PID, TRAIN_LOG, RUN_NAME, MAX_H = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
OUT = os.environ["INS_OUT"]
TASK = os.environ["INS_TASK"]
TEST = dict(x.split("=", 1) for x in os.environ["INS_TESTS"].split(","))  # tag=states.pt,...
os.makedirs(os.path.join(OUT, "evals"), exist_ok=True)
PROG = open(os.path.join(OUT, "progress.log"), "a")
T0 = time.time()
KEYS = ("Mean reward", "Mean action std", "Episode_Reward/gear_upright", "Episode_Reward/inserted", "Episode_Reward/descend", "Episode_Reward/release_on_axle",
        "Episode_Termination/object_dropping", "Episode_Termination/robot_blowup", "Episode_Termination/time_out", "Latch/seated")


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


def evaluate(k, seed=42, ck=None, states=None, tag=None):
    if ck is None:
        for _ in range(60):
            rd = run_dir()
            if rd and os.path.exists(os.path.join(rd, f"model_{k}.pt")):
                ck = os.path.join(rd, f"model_{k}.pt"); break
            time.sleep(5)
        if ck is None: return None
        time.sleep(5)
    out = os.path.join(OUT, "evals", f"ev_{tag or k}_s{seed}")
    env = dict(os.environ)
    if states: env["SHELF_BRIDGE_STATES"] = states
    with open(out + ".out", "w") as f:
        subprocess.run(["timeout", "2400", "python", "-u", "experiments/insert_bridge/eval_release.py", "--task", TASK, "--ckpt", ck, "--seed", str(seed),
                        "--num_envs", "256", "--out", out + ".json"], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
    return json.load(open(out + ".json")) if os.path.exists(out + ".json") else None


def fmt(k, r, d):
    b = r["bins"]; rs = r.get("release_step") or [None] * 3
    bins = " ".join(f"{n} {b[key]['seated']:5.1f}% (n {b[key]['n']}, rel@{b[key]['release_step_p50']}, drops {b[key]['drops']})"
                    for n, key in (("<=15", "0-15"), ("15-30", "15-30"), ("30-60", "30-60"), ("60+", "60-181")))
    return (f"it {k:5d} | SEATED {r['seated']:5.1f}% | by in-hand: {bins} | released {r['released']:5.1f}% "
            f"(seated|released {r['seated_given_released'] if r['seated_given_released'] is None else round(r['seated_given_released'], 1)}%) release step p10/50/90 {rs} | "
            f"drops {r['drop_before_release']} before / {r['drop_after_release']} after release | blowup {r['blowup']:4.1f}% timeout {r['timeout']:5.1f}% | "
            f"at release: seated xy {r['rel_seated']['xy_mm']} tilt {r['rel_seated']['tilt']} v {r['rel_seated']['lin_speed']} / failed xy {r['rel_failed']['xy_mm']} tilt {r['rel_failed']['tilt']} v {r['rel_failed']['lin_speed']} | "
            f"train: reward {d.get('Mean reward')} std {d.get('Mean action std')} upright {d.get('Episode_Reward/gear_upright')} "
            f"relaxle {d.get('Episode_Reward/release_on_axle')} inserted {d.get('Episode_Reward/inserted')} drop {d.get('Episode_Termination/object_dropping')} "
            f"blowup {d.get('Episode_Termination/robot_blowup')} latch_seated {d.get('Latch/seated')}")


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
                done.add(k)
                for tg, st in TEST.items():
                    r = evaluate(k, states=st, tag=f"{tg}_{k}")
                    log(f"it {k} [{tg}]: eval failed / checkpoint missing" if r is None else f"[{tg}] " + fmt(k, r, its.get(k, {})))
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
            done.add(k)
            for tg, st in TEST.items():
                r = evaluate(k, states=st, tag=f"{tg}_{k}")
                if r: log(f"[{tg}] " + fmt(k, r, its.get(k, {})) + " (post-run eval)")
    log(f"MONITOR DONE: {reason}")
