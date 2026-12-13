"""12-03 side-by-side video for the multi-env grid videos (pipe_reorient VIDEO_GRID): left = all-RL, right = hybrid, same header layout
as make_sbs.py (title, method + 5-seed rate over each half). Each half is scaled so the whole frame is at most --max_w wide (default 3840,
so 16-env 4x4 halves stay playable); headers are drawn at native size after scaling. Frames are streamed (not held in memory).
usage: python make_sbs_grid.py <left.mp4> <right.mp4> <out.mp4> "<left header>" "<right header>" "<title>" [--max_w 3840]"""
import argparse, numpy as np, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("L", "R", "O", "HL", "HR", "T")]; ap.add_argument("--max_w", type=int, default=3840); a = ap.parse_args()
KF = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"; f1, f2 = ImageFont.truetype(KF, 30), ImageFont.truetype(KF, 24)
rl, rr = iio.get_reader(a.L), iio.get_reader(a.R); fps = rl.get_meta_data().get("fps", 25)
A, B = iter(rl), iter(rr); la = lb = None; HDR, GAP = 96, 8; w = None; n = 0
while True:
    fa, fb = next(A, None), next(B, None)
    if fa is None and fb is None: break
    la = fa if fa is not None else la; lb = fb if fb is not None else lb
    s = min(1.0, (a.max_w - GAP) / (la.shape[1] + lb.shape[1])); sz = lambda f: (int(f.shape[1] * s) // 2 * 2, int(f.shape[0] * s) // 2 * 2)
    ia, ib = Image.fromarray(la).resize(sz(la), Image.LANCZOS), Image.fromarray(lb).resize(sz(lb), Image.LANCZOS)
    h = max(ia.height, ib.height); W = (ia.width + ib.width + GAP + 7) // 8 * 8; H = (h + HDR + 7) // 8 * 8
    img = Image.new("RGB", (W, H), (20, 20, 24)); img.paste(ia, (0, HDR)); img.paste(ib, (ia.width + GAP, HDR))
    d = ImageDraw.Draw(img); d.text((16, 8), a.T, font=f1, fill=(255, 255, 255))
    d.text((16, 52), a.HL, font=f2, fill=(255, 200, 120)); d.text((ia.width + GAP + 16, 52), a.HR, font=f2, fill=(140, 220, 255))
    if w is None: w = iio.get_writer(a.O, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    w.append_data(np.asarray(img)); n += 1
w.close(); print("SBS_GRID", a.O, n, "frames", img.size, "scale", round(s, 3), flush=True)
