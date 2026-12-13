"""s17: large, in-hand tilt 30 deg, scripted vs RL (model_3200) insertion, same seed / start state / env / camera (robust_vid.py, separate
fresh processes so the reset carry-over bug can't touch them). Also the reset-bug clip (medium, scripted, 60 deg episode then 0 deg in one process)."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(__file__)); import vtool as V
D = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/")
w = sys.argv[1]
if w == "tilt":
    ms, mr = np.load(D + "raw/s17_ep1_scripted_t30_meta.npy"), np.load(D + "raw/s17_ep1_rl_t30_meta.npy")
    ok = [i for i in range(4) if ms[:, i, 0].any() and not mr[:, i, 0].any()]
    env = ok[0] if ok else 0; print("envs scripted-seated & RL-not:", ok, "-> env", env)
    a, fa = V.read(D + f"raw/s17_ep1_scripted_t30_env{env}.mp4"); b, fb = V.read(D + f"raw/s17_ep1_rl_t30_env{env}.mp4")
    L = int(min(len(a), len(b), 6.0 * fa)); a, b = V.resample(a[:L], fa), V.resample(b[:L], fb)
    sa = "꽂힘" if ms[:, env, 0].any() else "실패"; sb = "꽂힘" if mr[:, env, 0].any() else "실패 (기운 채 남음)"
    out = V.panels([a, b], ["삽입  [스크립트]", "삽입  [RL]  model_3200"], [f"{sa} · 30°에서 99.6%", f"{sb} · 30°에서 0.0%"], title_sz=30)
    out = [V.label(f, None, None, f"large · 손 안 기울기 30° · 같은 seed·시작 상태(env {env})·카메라 · 개방은 둘 다 [규칙: 자동 release]") for f in out]
    V.write(V.hold(out), D + "s17_tilt30_scripted_vs_rl.mp4")
if w == "reset":
    m0, m1 = np.load(D + "raw/s17reset2_ep1_scripted_t60_meta.npy"), np.load(D + "raw/s17reset2_ep2_scripted_t0_meta.npy")
    tl = m1[:, :, 2]; env = 0; print("0-deg episode tilt at step 5 per env:", tl[5].round(1), "-> env", env)
    a, fa = V.read(D + f"raw/s17reset2_ep1_scripted_t60_env{env}.mp4"); b, fb = V.read(D + f"raw/s17reset2_ep2_scripted_t0_env{env}.mp4")
    a = a[-int(1.0 * fa):]; b = b[:int(2.0 * fa)]  # last 1 s of the 60 deg episode, first 2 s of the next (0 deg) episode
    sa = [V.label(f, "이전 episode: 60° 기울여 시작  [스크립트]", "gear를 쥔 채 끝남 · 0.5배속") for f in V.resample(a, fa, 0.5)]
    sb = [V.label(f, "다음 episode: 0°로 리셋  [스크립트]", f"step 5에 gear 기울기 {tl[5, env]:.0f}° · 0.5배속",
                  "리셋 직후 남은 손가락-gear 접촉이 새 gear를 걷어참 (refresh_contacts 옵션으로 수정)" if j > 5 else None) for j, f in enumerate(V.resample(b, fb, 0.5))]
    V.write(V.hold(sa + sb), D + "s17_reset_bug.mp4")
