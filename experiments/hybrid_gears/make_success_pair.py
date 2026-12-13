"""12-03 presentation "success example": one env, both methods successful, large side by side (left all-RL, right cuRobo + RL).
Inputs are pipe_reorient videos made with VIDEO_GRID=1 VIDEO_FULL=1 --show <env> (one 1280x720 tile + its stage labels) and their
<video>.frames.json sidecar (per frame: step, alive, seated of the shown env), plus each run's _hyb.pt (t_seat, jerk_max per env).
Each side plays until it is done = 1 s after its first seated frame (or its episode end if earlier), then holds that frame until the
other side is done too; the video ends 1 s after both are done (the pipeline episodes run the full 12 s, so without this both
sides would idle for seconds after seating).
Header: title, per side the method name, insertion time (shown once that side is seated) and the episode's arm jerk max
(middle segment: cuRobo path + settle for the hybrid, Reorient for all-RL; same definition as the final comparison table).
usage: python make_success_pair.py <env> <out.mp4> <title> <L.mp4> <L_hyb.pt> <L name> <R.mp4> <R_hyb.pt> <R name>"""
import sys, json, numpy as np, torch, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
env, O, T = int(sys.argv[1]), sys.argv[2], sys.argv[3]
SIDES = [sys.argv[4:7], sys.argv[7:10]]
KF = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
f1, f2, f3 = ImageFont.truetype(KF, 46), ImageFont.truetype(KF, 38), ImageFont.truetype(KF, 32)
S = []
for mp4, hyb, name in SIDES:
    fr = [f for f in iio.get_reader(mp4)]; meta = json.load(open(mp4 + ".frames.json"))[str(env)]
    assert len(meta) == len(fr), (mp4, len(meta), len(fr))
    alive = [m[1] for m in meta]; end = max(k for k, a in enumerate(alive) if a) if any(alive) else len(fr) - 1
    fps_ = iio.get_reader(mp4).get_meta_data().get("fps", 25); sk = next((k for k, m in enumerate(meta) if m[2]), None)
    if sk is not None: end = min(end, sk + int(round(fps_)))
    h = torch.load(hyb, weights_only=False); dt = float(h.get("dt", 0.02))
    ts = float(h["t_seat"][env]); jm = float(h["jerk_max"][env])
    S.append(dict(fr=fr, meta=meta, end=end, name=name, tseat=ts * dt if ts >= 0 else None, step_seat=ts, jerk=jm,
                  fps=iio.get_reader(mp4).get_meta_data().get("fps", 25)))
fps = S[0]["fps"]; n = min(max(len(s["fr"]) for s in S), max(s["end"] for s in S) + 1 + int(round(fps)))
W, H = S[0]["fr"][0].shape[1], S[0]["fr"][0].shape[0]; GAP = 16; HDR = 232
w = iio.get_writer(O, fps=fps, codec="libx264", quality=9, macro_block_size=8)
COL = [(255, 200, 120), (140, 220, 255)]
for k in range(n):
    img = Image.new("RGB", (2 * W + GAP, H + HDR), (20, 20, 24)); d = ImageDraw.Draw(img)
    d.text((24, 14), T, font=f1, fill=(255, 255, 255))
    for j, s in enumerate(S):
        x0 = j * (W + GAP); kk = min(k, s["end"]); img.paste(Image.fromarray(s["fr"][kk]), (x0, HDR))
        d.text((x0 + 24, 82), s["name"], font=f2, fill=COL[j])
        seated_now = s["meta"][kk][2]
        ins = f"삽입 완료 {s['tseat']:.2f} s" if (seated_now and s["tseat"] is not None) else "삽입 완료 –"
        d.text((x0 + 24, 138), f"{ins}   |   arm jerk 최대 {s['jerk']:,.0f} rad/s³ (이동·세우기 구간)", font=f3, fill=(235, 235, 235))
        if k > s["end"]: d.text((x0 + 24, 182), "완료 – 마지막 프레임에서 정지", font=f3, fill=(170, 170, 170))
    w.append_data(np.asarray(img))
w.close()
print("PAIR", O, n, "frames", img.size, "| ends", [s["end"] for s in S], "| t_seat", [s["tseat"] for s in S], "| jerk", [round(s["jerk"]) for s in S], flush=True)
