"""s07: label the static renders (render_static.py) and build the axle side-by-side image."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__)); import vtool as V
from PIL import Image
D = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/")
r = lambda n: Image.open(D + "raw/" + n + ".png").convert("RGB")
cap = "3축 base: large / medium / small (축 간격 55.5 / 35.5 mm)"
V.still(D + "s07_3axle_front.png", V.label(r("s07_3axle_front"), None, "정면", cap))
V.still(D + "s07_3axle_top.png", V.label(r("s07_3axle_top"), None, "위에서", cap))
V.still(D + "s07_3axle_oblique.png", V.label(r("s07_3axle_oblique"), None, "비스듬히", cap))
V.still(D + "s07_3axle_tooth_gap_closeup.png", V.label(r("s07_3axle_tooth_gap_closeup"), None, "위에서 확대: large(왼쪽) · medium(오른쪽)", "톱니 사이 간격 3.5 mm (Factory 맞물림 배치보다 5 mm 넓힘)"))
a = V.fit(r("s07_axle_orig"), 950, 1080, (255, 255, 255)); b = V.fit(r("s07_axle_chamfer"), 950, 1080, (255, 255, 255))
c = Image.new("RGB", (1920, 1080), (255, 255, 255)); c.paste(a, (0, 0)); c.paste(b, (970, 0))
c = V.label(c, None, None, None)
from PIL import ImageDraw
ov = c.convert("RGBA"); d = ImageDraw.Draw(ov)
V.text(d, (475, 60), "원래 Factory 축", 44, anchor="ma"); V.text(d, (475, 130), "r 4.75 mm · 높이 20 mm · 반경 틈 0.25 mm", 30, anchor="ma")
V.text(d, (1445, 60), "가는 모따기 축 (3축 base)", 44, anchor="ma"); V.text(d, (1445, 130), "r 3.25 mm · 5 mm 원뿔 (끝 r 1.5 mm) · 높이 45 mm", 30, anchor="ma")
V.text(d, (960, 1030), "같은 카메라 각도·거리", 28, anchor="ms")
V.still(D + "s07_axle_original_vs_chamfer.png", ov.convert("RGB"))
