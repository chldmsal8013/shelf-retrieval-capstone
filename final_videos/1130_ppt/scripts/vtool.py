"""Video helpers for the 11/30 PPT media: read, resample to 30 fps, fit into 1920x1080, labels (left: section, right: one line),
0.5 s still frames at start/end, side-by-side / 3-way / grid layouts, H.264 (libx264, yuv420p) writer."""
import numpy as np, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
W, H, FPS = 1920, 1080, 30
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def font(sz): return ImageFont.truetype(FB, sz, index=1)  # index 1 = KR
BG = (245, 245, 245)
def read(path):
    r = iio.get_reader(path); fps = r.get_meta_data().get("fps", 50); fr = [np.asarray(f) for f in r]; r.close(); return fr, fps
def resample(frames, fps_in, speed=1.0, fps_out=FPS):
    """speed < 1 = slow motion. Picks the nearest source frame for each output time."""
    dur = len(frames) / fps_in / speed; n = max(1, int(round(dur * fps_out)))
    idx = np.minimum((np.arange(n) / fps_out * speed * fps_in).astype(int), len(frames) - 1)
    return [frames[i] for i in idx]
def fit(img, w=W, h=H, bg=(0, 0, 0)):
    im = Image.fromarray(img) if not isinstance(img, Image.Image) else img
    s = min(w / im.width, h / im.height); im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (w, h), bg); out.paste(im, ((w - im.width) // 2, (h - im.height) // 2)); return out
def crop(img, box):  # box = (x0, y0, x1, y1) in source pixels
    return np.asarray(img)[box[1]:box[3], box[0]:box[2]]
def text(d, xy, s, sz, fill=(255, 255, 255), anchor="la", box=True):
    f = font(sz)
    if box:
        b = d.textbbox(xy, s, font=f, anchor=anchor); pad = int(sz * 0.3)
        d.rectangle((b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad), fill=(0, 0, 0, 170))
    d.text(xy, s, font=f, fill=fill, anchor=anchor)
SEC_COL = {"RL": (90, 170, 255), "Script": (210, 210, 210), "Rule": (255, 170, 60)}
def label(img, left=None, right=None, bottom=None, sz=40, left_col=None):
    im = (Image.fromarray(img) if not isinstance(img, Image.Image) else img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov); m = int(sz * 0.8)
    if left:
        col = left_col or next((c for k, c in SEC_COL.items() if f"[{k}]" in left or left == k), (255, 255, 255))
        text(d, (m, m), left, sz, fill=col)
    if right: text(d, (im.width - m, m), right, int(sz * 0.8), anchor="ra")
    if bottom: text(d, (im.width // 2, im.height - m), bottom, int(sz * 0.7), anchor="ms")
    return Image.alpha_composite(im, ov).convert("RGB")
def hold(frames, sec=0.5):
    n = int(round(sec * FPS)); return [frames[0]] * n + list(frames) + [frames[-1]] * n
def write(frames, path, crf=18):
    w = iio.get_writer(path, fps=FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=8, ffmpeg_params=["-crf", str(crf), "-preset", "medium"])
    for f in frames:
        f = np.asarray(f)
        if f.shape[:2] != (H, W): f = np.asarray(fit(f))
        w.append_data(f[..., :3])
    w.close(); print("WROTE", path, len(frames), "frames", f"{len(frames) / FPS:.1f}s", flush=True)
def pad_len(seqs):
    n = max(len(s) for s in seqs); return [list(s) + [s[-1]] * (n - len(s)) for s in seqs]
def panels(seqs, titles=None, rights=None, cols=None, gap=12, bg=(20, 20, 20), title_sz=34):
    """Lay out k synchronised clips side by side (k <= 3 in one row; 4 -> 2x2; 9 -> 3x3). Each panel gets its own labels."""
    k = len(seqs); cols = cols or (k if k <= 3 else int(np.ceil(np.sqrt(k)))); rows = int(np.ceil(k / cols))
    pw = (W - gap * (cols + 1)) // cols; ph = (H - gap * (rows + 1)) // rows
    seqs = pad_len(seqs); out = []
    for t in range(len(seqs[0])):
        canvas = Image.new("RGB", (W, H), bg)
        for i, s in enumerate(seqs):
            p = fit(s[t], pw, ph, bg)
            p = label(p, titles[i] if titles else None, rights[i] if rights else None, sz=title_sz)
            r, c = divmod(i, cols); canvas.paste(p, (gap + c * (pw + gap), gap + r * (ph + gap) + (H - rows * ph - gap * (rows + 1)) // 2))
        out.append(canvas)
    return out
def still(path, img):
    Image.fromarray(np.asarray(img)).save(path); print("WROTE", path)
