"""12-03 side-by-side video: left = all-RL, right = hybrid (same gear, same seed, same 4 envs; each pipe video already carries its
stage labels per tile). Adds a header over each half with the method and its 5-seed success rate.
usage: python make_sbs.py <left.mp4> <right.mp4> <out.mp4> "<left header>" "<right header>" "<title>"
Frames are matched by index; the shorter video holds its last frame."""
import sys, numpy as np, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
L, R, O, HL, HR, T = sys.argv[1:7]
KF = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"; f1, f2 = ImageFont.truetype(KF, 30), ImageFont.truetype(KF, 24)
A = [f for f in iio.get_reader(L)]; B = [f for f in iio.get_reader(R)]; fps = iio.get_reader(L).get_meta_data().get("fps", 25)
n = max(len(A), len(B)); h = max(A[0].shape[0], B[0].shape[0]); HDR = 96
def pad(f): return np.pad(f, ((0, h - f.shape[0]), (0, 0), (0, 0)))
w = iio.get_writer(O, fps=fps, codec="libx264", quality=8, macro_block_size=8)
for i in range(n):
    a = pad(A[min(i, len(A) - 1)]); b = pad(B[min(i, len(B) - 1)])
    img = Image.new("RGB", (a.shape[1] + b.shape[1] + 8, h + HDR), (20, 20, 24)); img.paste(Image.fromarray(a), (0, HDR)); img.paste(Image.fromarray(b), (a.shape[1] + 8, HDR))
    d = ImageDraw.Draw(img); d.text((16, 8), T, font=f1, fill=(255, 255, 255))
    d.text((16, 52), HL, font=f2, fill=(255, 200, 120)); d.text((a.shape[1] + 24, 52), HR, font=f2, fill=(140, 220, 255))
    w.append_data(np.asarray(img))
w.close(); print("SBS", O, n, "frames", img.size, flush=True)
