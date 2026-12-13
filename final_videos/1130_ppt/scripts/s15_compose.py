"""s15: RL grasp (CarryFix3 model_8800, pipe_vid TRAJ run) vs scripted vertical grasp (vg_vid), same seed 42 / 256 envs / same env index
(start gear positions checked equal). Side-by-side clip + top-down plot of gear floor trajectories (before lift-off)."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(__file__)); import vtool as V
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
D = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/")
m = np.load(D + "raw/s15_rl_meta.npz", allow_pickle=True); TR = m["traj"]          # (T, N, 3) RL gear pos (env frame)
TV = np.load(D + "raw/s15_vg_traj.npy")                                            # (T, N, 3) scripted
n = min(TR.shape[1], TV.shape[1]); d0 = np.linalg.norm(TR[0, :, :2] - TV[0, :, :2], axis=1) * 1000
print("start gear xy difference RL vs scripted (mm): max", d0.max().round(2), "median", np.median(d0).round(2))
def floor_path(T):  # until the gear first leaves the floor (z > 0.26)
    out = []
    for i in range(T.shape[1]):
        z = T[:, i, 2]; k = np.argmax(z > 0.26) if (z > 0.26).any() else len(z); out.append(T[:k + 1, i, :2])
    return out
PR, PV = floor_path(TR), floor_path(TV)
push = np.array([np.linalg.norm(p[-1] - p[0]) for p in PR]) * 100; pv = np.array([np.linalg.norm(p[-1] - p[0]) for p in PV]) * 100
print("RL push cm median", np.median(push).round(1), "scripted push cm median", np.median(pv).round(2))
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 18})
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fig, ax = plt.subplots(figsize=(10, 9.5))
# robot's view: depth x upward (entrance at the bottom), +y (left wall) on the left
ax.add_patch(plt.Rectangle((-0.415, 0.55), 0.83, 0.42, fill=False, lw=3, ec="#444"))
ax.text(0.0, 0.535, "입구 (로봇 쪽)", ha="center", va="top", fontsize=16, color="#444")
ax.text(0.0, 0.985, "뒤 벽", ha="center", va="bottom", fontsize=16, color="#444")
ax.text(0.43, 0.76, "왼쪽 벽", ha="right", va="center", rotation=90, fontsize=16, color="#444")
ax.text(-0.43, 0.76, "오른쪽 벽", ha="left", va="center", rotation=90, fontsize=16, color="#444")
K = 64
for i in range(K): ax.plot(PR[i][:, 1], PR[i][:, 0], color="#2F6FD6", lw=1.6, alpha=0.75); ax.plot(PR[i][-1, 1], PR[i][-1, 0], "o", color="#2F6FD6", ms=5)
for i in range(K): ax.plot(PV[i][:, 1], PV[i][:, 0], color="#8C8C8C", lw=2.5); ax.plot(PV[i][0, 1], PV[i][0, 0], "s", color="#8C8C8C", ms=6)
ax.plot([], [], color="#2F6FD6", lw=3, marker="o", label=f"RL 집기 (model_8800): 집기 전 이동 중앙값 {np.median(push[:K]):.0f} cm (점 = 들어 올린 위치)")
ax.plot([], [], color="#8C8C8C", lw=3, marker="s", label=f"스크립트 수직 집기: 중앙값 {np.median(pv[:K]):.1f} cm")
ax.set_xlim(0.47, -0.47); ax.set_ylim(0.50, 1.02); ax.set_aspect("equal")
ax.set_xlabel("y (m)"); ax.set_ylabel("x (m), 선반 깊이"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=14)
ax.set_title(f"선반 1 바닥을 위에서 본 gear 궤적 (들어 올리기 전까지, seed 42, env {K}개)", fontsize=17, loc="left")
fig.savefig(D + "s15_gear_trajectories_topdown.png", dpi=300, bbox_inches="tight", facecolor="white"); print("WROTE plot")
env = int(sys.argv[1]) if len(sys.argv) > 1 else int(np.argmax(push[:4]))
print("video env", env, "RL push cm", push[env].round(1), "scripted", pv[env].round(2))
a, fa = V.read(D + f"raw/s15b_rl_env{env}.mp4"); b, fb = V.read(D + f"raw/s15b_vg_env{env}.mp4")
L = int(min(len(a), len(b), float(os.environ.get("S15_SEC", "1.8")) * fa)); SPD = float(os.environ.get("S15_SPEED", "0.25")); a = V.resample(a[:L], fa, SPD); b = V.resample(b[:L], fb, SPD)
out = V.panels([a, b], ["집기  [RL]  model_8800", "수직 집기  [스크립트]  IK"], [f"gear를 {push[env]:.0f} cm 밀어 벽으로", f"제자리에서 잡음 ({pv[env]:.1f} cm)"], title_sz=30)
out = [V.label(f, None, None, f"같은 seed 42 · 같은 gear 시작 위치 (env {env}) · 같은 카메라 · {SPD:g}배속 · 오른쪽 벽은 보이도록 숨김(렌더만)") for f in out]
V.write(V.hold(out), D + "s15_rl_vs_vertical_grasp.mp4")
