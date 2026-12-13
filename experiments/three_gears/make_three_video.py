"""12-04 three-gear demo video: the three stage videos of one env (pipe_reorient VIDEO_GRID=1 VIDEO_FULL=1 --show <env>, with the
<video>.frames.json sidecar: per frame step, alive, seated of that env) played one after another under a header:
title, current stage [k/3] gear, and the count of gears on their axle (previous stages' end + this gear once seated).
The last frame is held 2 s with the result. usage: python make_three_video.py <env> <out.mp4> <title> <dir> <seed>"""
import sys, json, numpy as np, torch, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
env, O, T, D, sd = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
G = ["large", "medium", "small"]; NAME = {"large": "large 기어", "medium": "medium 기어", "small": "small 기어"}
KF = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"; f1, f2 = ImageFont.truetype(KF, 44), ImageFont.truetype(KF, 34)
HDR = 150; w = None; last = None
for k, g in enumerate(G):
    mp4 = f"{D}/{g}_s{sd}_video.mp4"; meta = json.load(open(mp4 + ".frames.json"))[str(env)]
    S = torch.load(f"{D}/{g}_s{sd}_video.state.pt", weights_only=False)
    prev_end = torch.load(f"{D}/{G[k - 1]}_s{sd}_video.state.pt", weights_only=False)["final_seated"] if k else None
    before = sum(int(prev_end[h][env]) for h in G[:k]) if k else 0
    rd = iio.get_reader(mp4); fps = rd.get_meta_data().get("fps", 25)
    for j, fr in enumerate(rd):
        if w is None: w = iio.get_writer(O, fps=fps, codec="libx264", quality=9, macro_block_size=8)
        seat = bool(meta[j][2]) if j < len(meta) else False
        img = Image.new("RGB", (fr.shape[1], fr.shape[0] + HDR), (20, 20, 24)); img.paste(Image.fromarray(fr), (0, HDR)); d = ImageDraw.Draw(img)
        d.text((24, 12), T, font=f1, fill=(255, 255, 255))
        d.text((24, 84), f"[{k + 1}/3] {NAME[g]} 옮기기   |   꽂은 개수 {before + int(seat)}/3", font=f2, fill=(140, 220, 255))
        w.append_data(np.asarray(img)); last = img
    final = sum(int(S["final_seated"][h][env]) for h in G)
for _ in range(int(2 * fps)):
    img = last.copy(); d = ImageDraw.Draw(img); d.rectangle([0, 80, img.size[0], HDR - 4], fill=(20, 20, 24))
    d.text((24, 84), f"결과: {final}/3 꽂음 (" + ", ".join(f"{h} {'성공' if bool(S['final_seated'][h][env]) else '실패'}" for h in G) + ")", font=f2, fill=(255, 220, 140))
    w.append_data(np.asarray(img))
w.close(); print("THREE VIDEO", O, "env", env, "final", final, flush=True)
