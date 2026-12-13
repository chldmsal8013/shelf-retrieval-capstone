"""c4 / c5 / c1-c3: labels for the cuRobo replays (raw/c4_raw_<k>.mp4, curobo_vid.py) and stills; 3x3 grid of the 9 paths."""
import sys, os, json; sys.path.insert(0, os.path.dirname(__file__)); import vtool as V
from PIL import Image
D = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/")
NAME = {0: ("pre-grasp(중앙) → home", "c4_path_pregrasp_center_to_home"), 1: ("home → pre-insert", "c4_path_home_to_preinsert"),
        2: ("pre-insert → home", "c4_path_preinsert_to_home"), 3: ("home → pre-grasp (중앙)", "c4_path_home_to_pregrasp_center"),
        4: ("home → pre-grasp (0.78, +0.10)", "c4_path_home_to_pregrasp_078_p010"), 5: ("home → pre-grasp (0.78, −0.10)", "c4_path_home_to_pregrasp_078_m010"),
        6: ("home → pre-grasp (0.72, +0.10)", "c4_path_home_to_pregrasp_072_p010"), 7: ("home → pre-grasp (0.72, −0.10)", "c4_path_home_to_pregrasp_072_m010"),
        8: ("pre-grasp(중앙) → pre-insert", "c4_path_pregrasp_to_preinsert")}
C = json.load(open(D + "raw/c4_clearance.json")) if os.path.exists(D + "raw/c4_clearance.json") else {}
def contact_txt(k):
    r = next((v for t, v in C.items() if isinstance(v, dict) and v.get("idx") == k), None)
    if r is None: return ""
    t = r.get("touch_lt3mm", []); cl = r["min_clearance_mm"][r["closest"]]
    return f"선반/base 최소 거리 {cl:.0f} mm (접촉 없음)" if not t else "접촉(3 mm 이내): " + ", ".join(t)[:60]
SEQ = {}
for k, (nm, fn) in NAME.items():
    p = D + f"raw/c4_raw_{k}.mp4"
    if not os.path.exists(p): continue
    fr, fps = V.read(p); fr = V.resample(fr, fps, 0.5); SEQ[k] = fr
    out = [V.label(f, "이동  [cuRobo]", f"{nm} · 0.5배속", f"계획 경로 (빈손, gear 미부착) · {contact_txt(k)}") for f in fr]
    V.write(V.hold(out), D + fn + ".mp4")
if len(SEQ) == 9:
    seqs = [SEQ[k] for k in range(9)]
    g = V.panels(seqs, [NAME[k][0] for k in range(9)], None, cols=3, gap=8, title_sz=20)
    g = [V.label(f, None, None, "계획 경로 (빈손, gear 미부착) · cuRobo 9개 경로 · 0.5배속", sz=36) for f in g]
    V.write(V.hold(g), D + "c5_paths_3x3.mp4")
STILL = {"c3_pose_pregrasp": "pre-grasp (gear 위 10 cm)", "c3_pose_home": "home (두 선반 사이)", "c3_pose_preinsert": "pre-insert (large 축 위 5 cm)"}
for n, t in STILL.items():
    if os.path.exists(D + f"raw/{n}.png"): V.still(D + n + ".png", V.label(Image.open(D + f"raw/{n}.png").convert("RGB"), "[cuRobo] 계획 자세", t, "빈손 · 그리퍼 열림"))
for n, t, b in (("c1_spheres_front", "충돌 구 88개 + 메시 (정면)", "home 자세 · 초록 구 = cuRobo 충돌 구 (MorphIt, 16개 링크)"),
                ("c1_spheres_oblique", "충돌 구 88개 + 메시 (비스듬히)", "home 자세"), ("c1_spheres_only", "충돌 구만", "home 자세 · 로봇 메시 숨김"),
                ("c2_world_boxes", "cuRobo world 박스", "파랑 = 선반 1 · 초록 = 선반 2 · 주황 = 3축 base (실제 환경 위에 반투명)")):
    if os.path.exists(D + f"raw/{n}.png"): V.still(D + n + ".png", V.label(Image.open(D + f"raw/{n}.png").convert("RGB"), "[cuRobo]", t, b))
