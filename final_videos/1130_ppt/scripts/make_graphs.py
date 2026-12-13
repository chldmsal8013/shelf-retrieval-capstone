"""11/30 PPT graphs and diagrams (matplotlib, white background, 300 dpi). All numbers are copied from experiments/ docs
(source noted per figure) or computed from saved pipeline files (insert_handoff/pipeline/*.pt)."""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch
FP = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"; FPB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
fm.fontManager.addfont(FP); fm.fontManager.addfont(FPB)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 18, "axes.labelsize": 20, "axes.titlesize": 22, "xtick.labelsize": 18,
                     "ytick.labelsize": 18, "legend.fontsize": 17, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "axes.unicode_minus": False})
OUT = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt")
RL, SC, RU, CU = "#2F6FD6", "#8C8C8C", "#F28C28", "#2E9E4F"
RL2, RL3 = "#7FA8E8", "#163E86"
def save(fig, name): fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); print("WROTE", name)
def barlabels(ax, bars, fmt="{:.1f}%", texts=None, sz=16):
    for i, b in enumerate(bars):
        h = b.get_height(); t = texts[i] if texts else fmt.format(h)
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, t, ha="center", va="bottom", fontsize=sz)
def block(ax, x, y, w, h, txt, col, sz=20, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="none"))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=sz, color=tc, fontweight="bold", linespacing=1.4)
def arrow(ax, x0, x1, y): ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", lw=3, color="#444", mutation_scale=28))

def s01():  # pipeline blocks. Source: PPT_OUTLINE slide 1, 2026-11-28_carryfix3_large.md, 2026-11-28_insert_handoff.md
    fig, ax = plt.subplots(figsize=(16, 4.6)); ax.set_xlim(0, 16); ax.set_ylim(0, 4.6); ax.axis("off")
    B = [("① 집기 + carry\n[RL]\nCarryFix3 model_8800", RL), ("② bridge\n[스크립트]\ngear 축 수직, 축 위 0.48 m", SC), ("③ 삽입\n[스크립트]\n정렬 → 하강", SC), ("개방\n[규칙]\n자동 release", RU)]
    xs = [0.2, 4.4, 8.6, 12.5]; ws = [3.7, 3.7, 3.4, 3.3]
    for (t, c), x, w in zip(B, xs, ws): block(ax, x, 1.3, w, 2.4, t, c, sz=17)
    for i in range(3): arrow(ax, xs[i] + ws[i] + 0.05, xs[i + 1] - 0.05, 2.5)
    ax.text(8, 0.75, "end-to-end (large, 3축 base, 5 seed): 58.1%", ha="center", fontsize=20, color="#222")
    ax.text(8, 4.15, "선반 1 바닥의 gear → 선반 2의 축", ha="center", fontsize=19, color="#444")
    save(fig, "s01_pipeline_blocks.png")

def s10():  # Source: PPT_OUTLINE slide 10 / 12 (2026-11-26..27 docs)
    g = ["medium (12 g)", "large (26 g)", "small (4.9 g)"]
    A = [98, 100, 100]; Bv = [21.9, 1.6, 0.8]; C = [35.5, 46.6, 24.5]
    x = np.arange(3); w = 0.26; fig, ax = plt.subplots(figsize=(13, 6.5))
    b1 = ax.bar(x - w, A, w, color=RL3, label="삽입만 (쥔 채 시작, RL)")
    b2 = ax.bar(x, Bv, w, color=SC, label="medium 집기 정책 전이 (end-to-end)")
    b3 = ax.bar(x + w, C, w, color=RL, label="CarryFix 후 (end-to-end)")
    for b in (b1, b2, b3): barlabels(ax, b, fmt="{:g}%")
    ax.set_xticks(x, g); ax.set_ylabel("성공률 (%)"); ax.set_ylim(0, 112); ax.legend(loc="upper center", frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=15)
    ax.set_title("삽입은 쉽고, 집기+carry가 어렵다", loc="left", pad=14); save(fig, "s10_size_comparison_bars.png")

def s05():  # Source: PPT_OUTLINE slide 5 (notes sections 83-88)
    st = ["83\nrecentring", "84\ngrace 30", "85\n4 mm 안만\nrelease", "86\ngrace 18", "87\n자동 release", "88\n+300 it\n(model_325)"]
    lo = [40, 41, None, 32, 81, 97.7]; hi = [44, 44, None, 41, 91, 98.4]; txt = ["40~44%\n(바로 놓음)", "41~44%", "hover 함정\n(놓지 않음)", "32~41%", "81~91%", "97.7~98.4%"]
    fig, ax = plt.subplots(figsize=(14, 6.5)); x = np.arange(len(st))
    for i in range(len(st)):
        if lo[i] is None: ax.text(x[i], 6, txt[i], ha="center", va="bottom", fontsize=16, color=RU); continue
        c = RU if i >= 4 else RL
        ax.bar(x[i], hi[i] - lo[i] if hi[i] - lo[i] > 1.5 else 1.5, 0.6, bottom=lo[i], color=c)
        ax.bar(x[i], lo[i], 0.6, color=c, alpha=0.25)
        ax.text(x[i], hi[i] + 1.5, txt[i], ha="center", va="bottom", fontsize=16)
    ax.set_xticks(x, st, fontsize=15); ax.set_ylabel("삽입 성공률 (%)"); ax.set_ylim(0, 118)
    ax.text(0.01, 0.97, "진한 부분 = seed 간 범위.  파란색: 정책이 release 결정 / 주황색: 자동 release(규칙)", transform=ax.transAxes, fontsize=14, color="#555", va="top")
    ax.set_title("medium 삽입: 정책 release → 자동 release", loc="left", pad=14); save(fig, "s05_medium_stage_success.png")

def s13():  # Source: PPT_OUTLINE slide 13 (2026-11-28_carryfix2_large.md, carryfix3_large.md)
    m = ["CarryFix\nmodel_5700", "CarryFix2\nmodel_8200", "CarryFix3\nmodel_8800"]
    e2e = [45.7, 51.7, 56.0]; e2e_t = ["44.8~46.6%", "51.7%", "56.0%"]; ho = [None, 49.6, 55.1]; wall = [80.8, 77.1, 88.6]
    x = np.arange(3); fig, ax = plt.subplots(figsize=(13, 6.5)); w = 0.34
    b = ax.bar(x - w / 2, e2e, w, color=RL, label="end-to-end, seed 42/7/123"); barlabels(ax, b, texts=e2e_t)
    b2 = ax.bar(x[1:] + w / 2, ho[1:], w, color=RL2, label="end-to-end, held-out 1001/2002"); barlabels(ax, b2)
    ax.plot(x, wall, "-o", color="#B03A2E", lw=3, ms=11, label="벽 밀기 비율 (집은 것 중)")
    for xi, v in zip(x, wall): ax.text(xi + 0.05, v + 2.5, f"{v:.1f}%", color="#B03A2E", fontsize=16, ha="center")
    ax.set_xticks(x, m); ax.set_ylabel("%"); ax.set_ylim(0, 128); ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=15)
    ax.set_title("성공률은 올랐지만 벽 밀기는 줄지 않았다", loc="left", pad=14); save(fig, "s13_carryfix123_success_wallpush.png")

def s17():  # Source: 2026-11-27_insert_robustness.md
    T = [0, 10, 20, 30, 45, 60]; E = [1, 2, 3, 5]
    D = {"medium (model_325)": ([99.2, 99.2, 100, 100, 99.4, 45.9], [97.5, 68.0, 45.5, 49.2, 29.1, 0.4], [99.2, 97.1, 87.1, 12.5], [96.5, 92.0, 63.7, 10.9]),
         "large (model_3200)": ([99.6, 99.6, 100, 99.6, 99.6, 48.0], [100, 44.5, 1.0, 0.0, 0.0, 0.0], [99.4, 98.8, 98.4, 15.2], [99.8, 98.6, 94.5, 13.9]),
         "small (model_200)": ([100, 100, 99.2, 100, 97.1, 48.2], [100, 47.5, 48.2, 47.9, 45.5, 31.8], [99.8, 100, 99.2, 1.2], [99.0, 79.3, 54.3, 32.6])}
    for name, (ts, tr, es, er) in D.items():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
        a1.plot(T, ts, "-o", color=SC, lw=3.5, ms=10, label="스크립트 삽입"); a1.plot(T, tr, "-o", color=RL, lw=3.5, ms=10, label="RL 삽입")
        for x_, v in zip(T, ts): a1.text(x_, v + 3, f"{v:g}", ha="center", fontsize=14, color="#555")
        for x_, v in zip(T, tr): a1.text(x_, v - 8, f"{v:g}", ha="center", fontsize=14, color=RL)
        a1.set_xlabel("손 안 기울기 (°)"); a1.set_ylabel("꽂힘 (%)"); a1.set_ylim(-12, 112); a1.set_xticks(T); a1.legend(loc="lower left", frameon=False)
        a2.plot(E, es, "-o", color=SC, lw=3.5, ms=10); a2.plot(E, er, "-o", color=RL, lw=3.5, ms=10)
        for x_, v in zip(E, es): a2.text(x_, v + 3, f"{v:g}", ha="center", fontsize=14, color="#555")
        for x_, v in zip(E, er): a2.text(x_ + 0.15, v - 8, f"{v:g}", ha="center", fontsize=14, color=RL)
        a2.set_xlabel("축 위치 오차 (mm)"); a2.set_ylim(-12, 112); a2.set_xticks(E)
        fig.suptitle(f"{name}: 삽입 강건성 (seed 42/7 평균)", x=0.02, ha="left", fontsize=22); fig.tight_layout()
        save(fig, f"s17_robustness_{name.split()[0]}.png")

def pipe():
    import torch
    P = os.path.expanduser("~/shelf_retrieval/experiments/insert_handoff/pipeline")
    out = {}
    for tag in ("scripted", "allrl", "allrl_v1"):
        xs, ts, rs, ss = [], [], [], []
        for s in (42, 7, 123, 1001, 2002):
            d = torch.load(f"{P}/{tag}_s{s}.pt", weights_only=False); H = d["t_hand"] >= 0; R = d["t_rel"] >= 0
            xs.append(d["rel"][H & R][:, 1]); ts.append(d["rel"][H & R][:, 2]); ss.append(d["seated"][H & R].bool())
        out[tag] = (torch.cat(xs).numpy(), torch.cat(ts).numpy(), torch.cat(ss).numpy())
    return out

def s18():  # Source: insert_handoff_v1/compare_v1_v0_scripted.md (2026-11-29_insert_handoff_v1.md)
    bins = ["≤15°", "15~30°", "30~60°", "60°+", "전체"]
    S = [96.5, 91.1, 32.5, 3.9, 58.1]; V0 = [23.8, 18.1, 14.1, 0.0, 14.3]; V1 = [27.5, 29.7, 11.5, 2.5, 18.4]
    x = np.arange(5); w = 0.26; fig, ax = plt.subplots(figsize=(14, 6.5))
    for off, v, c, l in ((-w, S, SC, "스크립트 (bridge + 스크립트 삽입)"), (0, V0, RL2, "all-RL V0 (model_5800)"), (w, V1, RL, "all-RL V1 (model_5900)")):
        b = ax.bar(x + off, v, w, color=c, label=l); barlabels(ax, b, sz=15)
    ax.axvline(3.5, color="#ccc", lw=1.5); ax.set_xticks(x, bins); ax.set_xlabel("hand-off 때 손 안 기울기"); ax.set_ylabel("end-to-end 꽂힘 (%)")
    ax.set_ylim(0, 112); ax.legend(loc="upper right", frameon=False); ax.set_title("all-RL 삽입: 손 안 기울기 구간별 (5 seed, 같은 시드)", loc="left", pad=14)
    save(fig, "s18_allrl_bins_scripted_v0_v1.png")

def s19(D):  # Source: pipeline files (rel_pipe_stats.py), 2026-11-29_insert_handoff_v1.md
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.2))
    for tag, c, l in (("scripted", SC, "스크립트"), ("allrl_v1", RL, "all-RL V1")):
        xy, tl, _ = D[tag]; wts = np.ones_like(xy) / len(xy) * 100
        a1.hist(xy, bins=np.linspace(0, 4, 33), weights=wts, color=c, alpha=0.75, label=f"{l} (n={len(xy)}, 중앙값 {np.median(xy):.2f} mm)")
        a2.hist(tl, bins=np.linspace(0, 10, 41), weights=wts, color=c, alpha=0.75, label=f"{l} (중앙값 {np.median(tl):.1f}°)")
    a1.set_xlabel("release 순간 축까지 xy 거리 (mm)"); a1.set_ylabel("release 중 비율 (%)"); a1.legend(frameon=False, fontsize=15)
    a2.set_xlabel("release 순간 gear 기울기 (°)"); a2.legend(frameon=False, fontsize=15)
    a1.axvline(4, color=RU, ls="--", lw=2); a2.axvline(10, color=RU, ls="--", lw=2)
    a1.text(3.95, a1.get_ylim()[1] * 0.92, "자동 release\n한계 4 mm", color=RU, ha="right", fontsize=14)
    a2.text(9.9, a2.get_ylim()[1] * 0.92, "한계 10°", color=RU, ha="right", fontsize=14)
    fig.suptitle("release 순간 상태: 스크립트는 중심·수직, RL은 창 가장자리 (5 seed 파이프라인)", x=0.02, ha="left", fontsize=21); fig.tight_layout()
    save(fig, "s19_release_xy_tilt_hist.png")

def s21():  # Source: PPT_OUTLINE slide 21 (user wording)
    fig, ax = plt.subplots(figsize=(16, 6)); ax.set_xlim(0, 16); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(0.2, 5.3, "RL-only", fontsize=24, fontweight="bold", color="#222")
    block(ax, 2.6, 4.4, 5.6, 1.4, "집기 + carry  [RL]", RL); arrow(ax, 8.3, 9.0, 5.1); block(ax, 9.1, 4.4, 5.6, 1.4, "세우기 + 삽입  [RL]", RL)
    ax.text(0.2, 2.2, "하이브리드", fontsize=24, fontweight="bold", color="#222")
    block(ax, 2.6, 1.3, 3.4, 1.4, "집기  [RL]", RL); arrow(ax, 6.1, 6.7, 2.0); block(ax, 6.8, 1.3, 4.2, 1.4, "이동 + 세우기\n[cuRobo]", CU)
    arrow(ax, 11.1, 11.7, 2.0); block(ax, 11.8, 1.3, 3.4, 1.4, "삽입  [RL]", RL)
    ax.text(15.8, 0.35, "개방은 두 방식 모두 [규칙: 자동 release]", ha="right", fontsize=17, color=RU)
    save(fig, "s21_rlonly_vs_hybrid_blocks.png")

def c6():  # Source: 2026-11-28_curobo_prep.md ("Kinematics match the simulation")
    rows = [["리셋 자세 (선반 1, pre-grasp 높이)", "(0.7499, 0.0000, 0.3002)", "(0.75, 0.00, 0.30)", "0.2"],
            ["large 축 release 자세", "(−0.0556, 0.6194, 0.3484)", "(−0.0555, 0.620, ~0.348)*", "~0.6"]]
    fig, ax = plt.subplots(figsize=(15, 3.6)); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["자세", "cuRobo FK 끝단 (m)", "sim 끝단 (m)", "오차 (mm)"], loc="center", cellLoc="center", colWidths=[0.32, 0.27, 0.27, 0.14])
    t.auto_set_font_size(False); t.set_fontsize(18); t.scale(1, 3.0)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#bbb")
        if r == 0: cell.set_facecolor(CU); cell.set_text_props(color="white", fontweight="bold")
    ax.text(0, -0.02, "* sim gear root (−0.0555, 0.62, ~0.335) + 끝단은 root 위 13 mm.  두 자세 모두 그리퍼 수직 아래 방향 일치.", transform=ax.transAxes, fontsize=14, color="#555")
    ax.set_title("cuRobo 기구학 = sim 기구학 (sim USD에서 URDF 생성)", loc="left", fontsize=22, pad=6)
    save(fig, "c6_curobo_fk_vs_sim.png")

if __name__ == "__main__":
    which = sys.argv[1:] or ["s01", "s05", "s10", "s13", "s17", "s18", "s19", "s21", "c6"]
    D = pipe() if "s19" in which else None
    for w in which: (globals()[w](D) if w == "s19" else globals()[w]())
