"""Builds the 11/30 deck (16:9, white, 맑은 고딕) from final_videos/1130_ppt/ media. Missing media -> grey box
"자료 없음: <file>" so the file can be inserted later. Videos are embedded (play inside PowerPoint).
usage: python build_ppt.py <out.pptx>"""
import os, sys, subprocess
from pptx import Presentation
from pptx.util import Emu, Pt, Inches
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import imageio.v2 as iio
from PIL import Image

D = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/")
POST = D + "raw/posters/"; os.makedirs(POST, exist_ok=True)
FONT = "맑은 고딕"
BLUE, GRAY, ORANGE, GREEN, DARK, MID = RGBColor(0x2F, 0x6F, 0xD6), RGBColor(0x8C, 0x8C, 0x8C), RGBColor(0xF2, 0x8C, 0x28), RGBColor(0x2E, 0x9E, 0x4F), RGBColor(0x22, 0x22, 0x22), RGBColor(0x55, 0x55, 0x55)
prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]
MISSING = []

def font(run, size, bold=False, color=DARK):
    f = run.font; f.size = Pt(size); f.bold = bold; f.color.rgb = color; f.name = FONT
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None: el = rPr.makeelement(qn(tag), {}); rPr.append(el)
        el.set("typeface", FONT)

def textbox(s, x, y, w, h, lines, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        segs = ln if isinstance(ln, list) else [(ln, color, bold)]
        for txt, c, b in segs:
            r = p.add_run(); r.text = txt; font(r, size, b, c)
    return tb

def header(s, title, msg, tag=None):
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(0.12)); bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    tw = Inches(12.3) - (Inches(0.33 * sum(len(t) for t, _ in tag) / 2 + 0.6 * len(tag)) if tag else 0)
    textbox(s, Inches(0.5), Inches(0.25), tw, Inches(0.7), title, size=26 if len(title) > 34 else 28, bold=True)
    if msg: textbox(s, Inches(0.5), Inches(0.95), Inches(12.3), Inches(0.55), msg, size=18, color=MID)
    if tag:  # RL / script boundary chips, top right
        x = SW - Inches(0.4)
        for txt, col in reversed(tag):
            w = Inches(0.25 + 0.16 * len(txt)); x -= w + Inches(0.08)
            b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(0.3), w, Inches(0.42)); b.fill.solid(); b.fill.fore_color.rgb = col; b.line.fill.background()
            tf = b.text_frame; tf.margin_left = tf.margin_right = 0; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = txt; font(r, 13, True, RGBColor(255, 255, 255))

def poster(path):
    out = POST + os.path.basename(path) + ".png"
    if not os.path.exists(out):
        r = iio.get_reader(path); n = r.count_frames() if hasattr(r, "count_frames") else 60
        f = r.get_data(min(int(n * 0.45), n - 1)); r.close(); Image.fromarray(f).save(out)
    return out

def media(s, name, x, y, w, h):
    """Fit media `name` into the box (keeps aspect). Missing -> grey placeholder with the file name."""
    path = D + name
    if not os.path.exists(path):
        MISSING.append(name)
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h); b.fill.solid(); b.fill.fore_color.rgb = RGBColor(0xEE, 0xEE, 0xEE)
        b.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB); tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = f"자료 없음: [{name}]"; font(r, 16, False, MID)
        return
    if name.endswith(".mp4"):
        pv = poster(path); iw, ih = Image.open(pv).size
    else:
        iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih); ww, hh = int(iw * sc), int(ih * sc); xx, yy = x + (w - ww) // 2, y + (h - hh) // 2
    if name.endswith(".mp4"): s.shapes.add_movie(path, xx, yy, ww, hh, poster_frame_image=pv, mime_type="video/mp4")
    else: s.shapes.add_picture(path, xx, yy, ww, hh)

def notes(s, text): s.notes_slide.notes_text_frame.text = text
def set_notes_font(s):
    for p in s.notes_slide.notes_text_frame.paragraphs:
        for r in p.runs: font(r, 12)

TOP = Inches(1.6); BOT = SH - Inches(0.35); AH = BOT - TOP; L = Inches(0.4); FW = SW - Inches(0.8)
def lay(s, names, rows=1, caps=None):
    k = len(names); cols = (k + rows - 1) // rows; g = Inches(0.15)
    cw = (FW - g * (cols - 1)) // cols; capH = Inches(0.4) if caps else 0; ch = (AH - g * (rows - 1)) // rows - capH
    for i, n in enumerate(names):
        r, c = divmod(i, cols); x = L + c * (cw + g); y = TOP + r * (ch + capH + g)
        media(s, n, x, y, cw, ch)
        if caps: textbox(s, x, y + ch, cw, capH, caps[i], size=14, color=MID, align=PP_ALIGN.CENTER)

RL_, SC_, RU_, CU_ = ("RL", BLUE), ("스크립트", GRAY), ("규칙", ORANGE), ("cuRobo", GREEN)
SLIDES = []
def S(title, msg, tag, body, note): SLIDES.append((title, msg, tag, body, note))

# ---------------- 본편 ----------------
S("선반 gear 집기 → 축 삽입: 11/30 진행 보고", "삽입 0%에서 출발해 크기별 삽입 100%까지 왔고, 지금 병목은 집기+carry가 남기는 손 안의 기울기다", None,
  lambda s: (textbox(s, L, TOP, FW, Inches(1.2), ["UR5 + Robotiq 2F-85 · Isaac Lab · PPO(rsl_rl)", "현재 최고 end-to-end: large 58.1% · medium 35.5% · small 24.5%"], size=22),
             media(s, "s01_pipeline_blocks.png", L, TOP + Inches(1.4), FW, AH - Inches(1.4))),
  "이번 발표는 11-12 삽입 0% 진단부터 11-29 all-RL 삽입까지를 정리하며, 작업은 선반 1 바닥의 gear를 집어 선반 2의 축에 꽂는 것(집기+carry, bridge, 삽입 3단계)입니다. "
  "현재 최고 end-to-end는 large 58.1%(CarryFix3 model_8800 + 스크립트 bridge·삽입, 3축 base, 5 seed)입니다. RL은 집기+carry이고 bridge와 삽입은 스크립트, 개방은 규칙(자동 release)이라는 경계를 슬라이드마다 표시합니다. "
  "한계: GPU PhysX가 비결정적이라 같은 조건에서도 최대 ~5%p 흔들리므로 5%p 미만 차이는 노이즈로 봐야 합니다. "
  "예상 질문: 왜 전부 RL로 하지 않나? → all-RL 삽입은 아직 18.4%로 스크립트 58.1%보다 크게 낮아서, 지금은 경계를 나눠 두고 RL 부분을 넓혀 가는 중입니다. 출처: experiments/PPT_OUTLINE_1130.md, 2026-11-29_insert_handoff_v1.md.")
S("파이프라인: RL 집기+carry → 스크립트 bridge·삽입", "CarryFix3 model_8800 + 스크립트 bridge/삽입, 3축 base: 58.1% (5 seed)", [RL_, SC_, RU_],
  lambda s: lay(s, ["s01_pipeline_cf3_scripted.mp4"]),
  "영상은 CarryFix3 model_8800이 선반 1에서 gear를 집어 선반 2로 옮긴 뒤, 스크립트 bridge가 gear 축을 수직으로 세워 축 위 0.48 m로 가져가고, 스크립트 삽입이 정렬·하강 후 자동 release로 놓는 장면입니다(seed 42, 성공 env). "
  "화면 왼쪽 위 라벨이 단계가 바뀔 때마다 Grasp+Carry [RL] → Bridge [Script] → Insert [Script]로 바뀝니다. 같은 seed 5개(42/7/123/1001/2002)에서 58.1%이고, hand-off 84.0%, hand-off 중 69.2%가 꽂힙니다. "
  "한계: 손 안 기울기 30° 이상으로 들어오면 스크립트도 32.5%, 60° 이상은 3.9%만 꽂힙니다. "
  "예상 질문: bridge는 왜 필요한가? → hand-off 순간 gear가 손 안에서 크게 기울어 있어서, 세워 주지 않으면 삽입 정책의 시작 분포 밖입니다(슬라이드 6, 부록). 출처: 2026-11-28_insert_handoff.md, insert_handoff/compare_allrl_vs_scripted.md.")
S("Medium 삽입 0%의 이유: 원래 축은 안 들어간다", "반경 틈 0.25 mm 축은 스크립트로도 0~1/63, 가는 모따기 축으로 바꾸자 62/63", [SC_],
  lambda s: lay(s, ["s03_axle_original_vs_chamfer.mp4"]),
  "정책 문제 이전에 형상 문제가 있었습니다. Factory 축은 반경 틈이 0.25 mm인데 팔 오차는 1~3 mm라 스크립트 closed-loop IK로도 0~1/63만 꽂혔습니다. "
  "가는 축(r 3.25 mm)과 5 mm 원뿔 끝, 축 2 cm 높임, gear가 ~8 mm 걸린 뒤 개방을 차례로 적용해 62/63이 됐습니다. 영상은 같은 스크립트·같은 시작 자세에서 원래 large 축 0/4 vs 모따기 축 4/4입니다. "
  "전부 스크립트로 형상만 검사했고, 한계로 모따기 축의 포착 반경은 ~3 mm라 5 mm 어긋나면 0/63입니다. "
  "예상 질문: 축을 바꾸는 건 문제를 쉽게 만든 것 아닌가? → 모따기는 실제 조립 축에서도 흔한 형상이고, 틈 0.25 mm는 sim 팔 정밀도로는 어떤 방법도 불가능했기 때문에 먼저 가능한 형상으로 맞췄습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 3, final_videos/large_dev/README.md.")
S("Medium 삽입 0% → 98%: 놓는 시점은 규칙으로", "정책이 release를 배우면 고정 시점에 놓거나 아예 안 놓았다. 정렬되면 자동 개방 → model_325 98%", [RL_, RU_],
  lambda s: lay(s, ["s05_medium_release_montage.mp4", "s05_medium_stage_success.png"]),
  "왼쪽 몽타주는 ① 기본 자세 수정 전후(action 0이 선반 1을 뜻해 끌려가던 문제), ② recentring 후 step 0에 바로 놓음, ③ 4 mm 안에서만 release를 허용하자 hover 함정, ④ 자동 release 최종 model_325 순서입니다. "
  "오른쪽 그래프는 노트 83~88 단계별 성공률입니다: 40~44% → 41~44% → hover 함정 → 32~41% → 자동 release 81~91% → model_325 98.4/97.7/98.0%. "
  "경계: 팔 움직임은 RL, gripper 개방은 규칙(grace 18 step 후 xy<4 mm, z 0.326~0.340, tilt<10°)이며 이후 모든 삽입 정책이 이 경계를 씁니다. "
  "한계: checkpoint마다 21~98%로 흔들려 평가로 골라야 했습니다. 예상 질문: 규칙으로 놓으면 RL이 아닌 것 아닌가? → 정렬 자체는 RL이 하고, 놓는 판단만 규칙으로 뺐습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 4~5(노트 섹션 83~88).")
S("3축 base: gear 3개를 한 base에", "bore가 셋 다 5.0 mm라 같은 가는 모따기 축 하나로 통일, 톱니 사이 3.5 mm 간격", None,
  lambda s: lay(s, ["s07_3axle_front.png", "s07_3axle_oblique.png", "s07_3axle_top.png", "s07_3axle_tooth_gap_closeup.png", "s07_axle_original_vs_chamfer.png", None][:5], rows=2,
                caps=["정면", "비스듬히", "위", "톱니 사이 3.5 mm", "원래 축 vs 모따기 축"]),
  "Factory gear 3개(large/medium/small)의 bore 반경이 모두 5.0 mm이고 두께 구간도 같아서, 축 3개를 같은 가는 모따기 축(r 3.25 mm, 5 mm 원뿔, 높이 45 mm)으로 통일했습니다. "
  "base를 yaw 0으로 돌려 축이 선반 앞면과 나란히 놓이게 했고(large −55.5 / medium 0 / small +35.5 mm), Factory 맞물림 간격보다 5 mm씩 넓혀 톱니 사이 3.5 mm를 두었습니다. "
  "검증은 스크립트 삽입 62~63/63이고, medium model_325를 새 base에 그대로 쓰면 96.1%입니다. 이 슬라이드는 asset 설계라 RL/스크립트 경계는 해당 없습니다. "
  "예상 질문: 3.5 mm면 이웃 gear를 건드리지 않나? → small 삽입은 이웃이 꽂힌 상태에서도 100%, 이웃을 움직인 경우 0/768이었습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 7, scripts/make_gear_base_3axle_chamfer.py.")
S("Large / Small 3축 삽입: 둘 다 100%", "medium 레시피 그대로 large model_3200 100%, small은 4.9 g + 0.5초 개방으로 model_200 100%", [RL_, RU_],
  lambda s: lay(s, ["s08_large_insert_3way.mp4", "s09_small_insert_3way.mp4"], caps=["large", "small"]),
  "위는 large: 초기 model_100(0/4) → 붕괴 checkpoint model_3300(10.9%) → 최종 model_3200(3 seed 모두 100%)입니다. 학습은 it 200에 이미 100%였지만 checkpoint마다 5~100%로 흔들려 평가로 골랐습니다. "
  "아래는 small: 3 g은 놓는 순간 넘어짐, 4.9 g + 0.5초에 걸친 개방이면 스크립트 63/63, 정책 model_200은 100%입니다. "
  "경계: 팔은 RL, 개방은 규칙(small은 0.5초 개방 추가). 둘 다 gear를 이미 쥔 low-start 자세에서 시작하므로 집기/carry는 포함되지 않습니다. "
  "예상 질문: 질량을 바꾼 건 괜찮나? → 3 g은 수직으로 놓아도 손가락이 열리는 순간 넘어져서 스크립트로도 불가능했고, 4.9 g은 스크립트 질량 테스트(3 g 실패, 4.9 g 즉시 개방 61/63)로 고른 값입니다. 출처: final_videos/large_dev/README.md, small_dev/README.md, PPT_OUTLINE_1130.md 슬라이드 8~9.")
S("크기별 비교: 삽입은 쉽고, 집기+carry가 어렵다", "삽입만 98~100%인데 medium 집기 정책을 쓰면 large 1.6%, small 0.8%. CarryFix 후 46.6 / 35.5 / 24.5%", [RL_, SC_],
  lambda s: lay(s, ["s10_size_comparison_bars.png"]),
  "삽입만 떼어 보면 medium 98%, large 100%, small 100%입니다. 그런데 medium 집기 정책(model_4123)을 large/small에 그대로 쓰면 end-to-end가 1.6%, 0.8%로 무너집니다. "
  "CarryFix(gear 자세 관측 + 손 안 각도 비용) 후 medium 35.5%, large 46.6%, small 24.5%입니다. "
  "경계: 첫 막대는 삽입만 RL이고, 나머지 두 막대는 집기+carry RL → bridge·삽입 스크립트입니다. 한계: small은 CarryFix 후에도 99.6%를 넘어뜨린 뒤 잡습니다. "
  "예상 질문: 질량 차이 때문 아닌가? → large/small을 12 g으로 바꿔도 같거나 더 나빴습니다(0.0%). 출처: PPT_OUTLINE_1130.md 슬라이드 10, 12(2026-11-26~27 문서).")
S("왜 무너지나: 옆으로 쓸면서 gear를 세워 잡는다", "손가락을 반쯤 닫은 채 1.1~1.3 m/s로 옆으로 쓸어 gear 테두리를 치고, 세워진 gear를 잡는다", [RL_],
  lambda s: lay(s, ["s11_grasp_sideswipe_slowmo.mp4", "s11_grasp_contact_still.png"]),
  "영상은 large gear 집기(model_4123, seed 42)를 0.25배속으로 본 것이고, 오른쪽은 첫 접촉 순간입니다. 바로 다음 step에 gear가 39° 기울어집니다. "
  "측정: 첫 집기 전 5° 이상 넘어짐 medium 95.3%, large 96.5%. 안쪽 손가락이 테두리 중간 높이(root 위 17~19 mm)를 치고, EE는 gear 위 ~4 cm, 수평 속도 1.1~1.3 m/s, 손가락 0.4입니다. "
  "결과적으로 medium은 ~40°, large는 ~80° 기운 채 손에 들어오고 그 각도가 carry 내내 유지됩니다. 경계: 집기 RL만 분석(진단, 학습 없음). "
  "예상 질문: 왜 정책이 이렇게 배웠나? → 보상이 손 안 각도를 보지 않았고 관측에 gear 자세가 없어서, 세워 잡아도 손해가 없었습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 11, final_videos/large_carry_diag/.")
S("CarryFix 전후 (large): 1.6% → 46.6%", "gear 자세 관측 + 손 안 각도 비용. 같은 seed·같은 시작 상태에서 비교", [RL_, SC_],
  lambda s: lay(s, ["s12_carryfix_before_after.mp4"]),
  "같은 seed 42, 같은 4개 시작 상태(gear 시작 거리 4개가 모두 같음)에서 왼쪽은 medium 집기 정책 model_4123, 오른쪽은 CarryFix model_5700입니다. 둘 다 bridge와 삽입은 스크립트입니다. "
  "바꾼 것: gear 축 방향 관측 3값(첫 레이어 0 가중치로 확장), carry 내내 손 안 각도 비용(−2.5 × 각도/90), 접근 속도 벌점. large end-to-end 1.6% → 46.6%. "
  "large 손 안 15° 이하 hand-off가 3% → 48~51%, peg 도달 23% → 65~74%, drop 34% → 14~18%로 바뀌었습니다. 한계: 접근 속도 벌점은 효과가 없었고 첫 접촉 속도는 오히려 1.9 m/s로 빨라졌습니다. "
  "예상 질문: 영상 env 0이 왜 검은가? → 원본 녹화의 카메라 문제로, 두 영상 모두 같은 원본을 그대로 썼습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 12.")
S("CarryFix 1→2→3: 56.0%, 벽 밀기는 그대로", "벽 벌점 10배(CarryFix3)에도 벽 밀기는 77 → 89%로 늘었고, 개선은 hand-off 증가에서 왔다", [RL_, SC_],
  lambda s: lay(s, ["s13_carryfix123_success_wallpush.png"]),
  "end-to-end(seed 42/7/123): CarryFix 44.8~46.6%, CarryFix2 51.7%, CarryFix3 56.0%. held-out(1001/2002)은 49.6% → 55.1%입니다. "
  "벽 밀기 비율(집은 것 중)은 80.8 → 77.1 → 88.6%로, 벽 벌점을 10배(−2 → −20) 올린 CarryFix3에서 오히려 늘었습니다. 개선은 hand-off 71.5 → 84.8%에서 왔습니다. "
  "경계: 집기+carry RL, bridge·삽입 스크립트. 한계: held-out +5.5%p는 약 1.8 표준오차로 노이즈와 확실히 구분되지 않고, CarryFix 막대 높이는 범위 44.8~46.6의 중간값입니다. "
  "예상 질문: 벽 벌점이 왜 안 먹혔나? → CarryFix2의 벽 비용은 기존 보상(~230/episode)에 비해 −0.15~−0.21로 너무 작았고, 10배로 올려도 벽 밀기는 오히려 늘었습니다. 벽에 대고 잡는 편이 정책에게 더 쉬운 전략이라는 것은 아직 가설입니다. 출처: 2026-11-28_carryfix2_large.md, 2026-11-28_carryfix3_large.md.")
S("벽 밀기 vs 수직 집기", "정책은 gear를 ~30 cm 밀어 벽/구석에 붙여 잡고, 스크립트 수직 집기는 선반 안 어디서나 0.4~2°로 잡는다", [RL_, SC_],
  lambda s: lay(s, ["s15_rl_vs_vertical_grasp.mp4", "s15_gear_trajectories_topdown.png"]),
  "왼쪽은 같은 seed·같은 gear 시작 위치에서 RL 집기(CarryFix3 model_8800)와 스크립트 수직 집기(IK로 위에서 바로 내려옴)를 나란히 놓은 영상입니다. 오른쪽은 선반 바닥을 위에서 본 gear 이동 궤적입니다. "
  "세 정책 모두 집기 전에 gear를 ~30 cm 밀어 왼쪽 벽이나 뒤 구석에 붙입니다(집은 episode의 75~89%). 밀어서 잡은 episode는 16~46%, 벽에 안 닿은 episode는 74~84%가 꽂힙니다. "
  "스크립트 수직 집기는 spawn 범위 전체에서 손 안 각도 0.4~2°, 256/256 유지, 벽 접촉 0, IK 실패 0이므로, 선반 형상이 아니라 정책의 집기 방식 문제입니다. "
  "한계: 밀지 않았다면 실패의 39~57%가 사라진다는 것은 상한 추정입니다. 예상 질문: 그럼 집기를 스크립트로 바꾸면 되나? → 그것이 12/7 비교의 하이브리드 쪽 출발점입니다. 출처: 2026-11-27_shelf_diag.md, PPT_OUTLINE_1130.md 슬라이드 15.")
S("삽입 강건성: 스크립트 45°, RL은 10°에서 붕괴", "손 안 기울기 10°에서 RL 삽입 large 44.5%, 20° 이상 0~1%. 스크립트는 45°까지 97~100%", [RL_, SC_, RU_],
  lambda s: lay(s, ["s17_robustness_large.png", "s17_tilt30_scripted_vs_rl.mp4"]),
  "같은 시작 상태에서 삽입만 스크립트 vs RL로 비교했습니다(seed 42/7 평균). large: 0° 99.6/100, 10° 99.6/44.5, 30° 99.6/0.0, 60° 48.0/0.0. medium·small 그래프는 부록에 있습니다. "
  "RL이 무너지는 이유는 gear 자세를 못 보고, action 0이 그리퍼 수직이라 기운 gear가 기운 채 남아 자동 release(tilt<10°)가 열리지 않기 때문입니다. "
  "개방은 둘 다 규칙입니다. 한계: 60°의 ~48%는 기울기 방향의 운이며 한쪽 방향 100%, 반대 0%입니다. "
  "예상 질문: 이 결과가 all-RL에 무슨 의미인가? → hand-off 자세는 손 안 기울기가 크므로 RL 삽입에 gear 자세 관측과 세우기 보상이 필요하다는 근거였고, 그것이 다음 슬라이드의 InsertFromHandoff 설계입니다. 출처: 2026-11-27_insert_robustness.md.")
S("All-RL 삽입: 18.4% vs 스크립트 58.1%", "gripper를 정책에서 뺀 V1이 V0(14.3%)보다 낫지만, 같은 5 seed에서 스크립트 58.1%에 크게 못 미친다", [RL_, RU_],
  lambda s: lay(s, ["s18_allrl_bins_scripted_v0_v1.png", "s18_allrl_v1_success.mp4"]),
  "bridge 없이 hand-off 상태에서 바로 RL 삽입: V0(model_5800) 14.3%, V1(model_5900, gripper를 정책 출력에서 제외 + release 품질 보상) 18.4%, 스크립트 58.1%(같은 5 seed). "
  "구간별로 V1은 ≤15° 27.5%, 15~30° 29.7%, 30~60° 11.5%, 60°+ 2.5%이고, 개선은 거의 15~30° 구간(18 → 30%)에서 왔습니다. V1은 5개 seed 모두에서 V0보다 높습니다. "
  "env 안 평가: V1 3 seed 평균 19.5%, held-out 1001/2002 22.3/19.9%. 경계: 팔 RL, 개방 규칙. 한계: V1 학습은 it 5900~6600에서 정점 후 10~17%에서 정체했습니다. "
  "예상 질문: V0와 V1 차이(+4%p)가 노이즈 아닌가? → 5 seed 모두 V1이 높고 env 안 평가도 +5%p라 한 번의 노이즈보다는 크지만, 큰 차이는 아닙니다. 출처: 2026-11-29_insert_handoff_v1.md, insert_handoff_v1/compare_v1_v0_scripted.md.")
S("All-RL이 낮은 이유: 창 가장자리에서 움직이며 놓는다", "스크립트는 0.06 mm·0.5°에서 정지 상태로 놓고, RL은 ~2 mm·~7.5°에서 움직이며 놓는다. 2/3는 창에 못 들어간다", [RL_, RU_],
  lambda s: lay(s, ["s19_release_xy_tilt_hist.png", "s19_allrl_v1_fail_hover.mp4"]),
  "왼쪽은 release 순간 축까지 거리와 gear 기울기 분포입니다. 스크립트는 중앙값 0.06 mm·0.5°, release 후 99.3% 꽂힘. V1은 중앙값 ~2.2 mm·~7.5°, release 후 57.8% 꽂힘(V0 49.3%). "
  "release 비율은 스크립트 69.7%, V0 31.6%, V1 33.1%로, RL은 2/3가 정렬 창(4 mm/10°)에 들어가지도 못합니다. 오른쪽 영상이 그 실패 유형으로, 창 밖 위에서 기운 채 맴돌다 끝납니다. "
  "개방 규칙은 스크립트와 RL이 같고, 다른 것은 그 규칙에 맞추는 팔의 정밀도입니다. 한계: gripper가 닫힌 채 떨어뜨린 drop이 V0 35건 → V1 55건(5 seed, hand-off ~1,075개 중)으로 늘었습니다. "
  "예상 질문: 다음은? → 스크립트 bridge 끝(축 위, 거의 정지)에서 RL을 시작하는 InsertFromBridge를 오늘 19:00부터 학습합니다. 출처: 2026-11-29_insert_handoff_v1.md, insert_handoff/rel_pipe_stats.py.")
def s_status(s):
    rows = [("gear", "집기+carry", "bridge", "삽입", "end-to-end"),
            ("large", "[RL] CarryFix3 model_8800", "[스크립트]", "[스크립트]", "58.1% (3축 base, 5 seed)"),
            ("large", "[RL] model_8800", "없음", "[RL] InsertFromHandoff V1 model_5900", "18.4%"),
            ("large", "[RL] model_8800", "[스크립트]", "[RL] InsertFromBridge V0", "학습 중 (19:00~)"),
            ("medium", "[RL] CarryFix model_4600", "[스크립트]", "[스크립트]", "35.5%"),
            ("small", "[RL] CarryFix model_6500", "[스크립트]", "[스크립트] + 0.5 s 개방", "24.5%"),
            ("삽입만", "(쥔 채 시작)", "—", "[RL] model_325 / 3200 / 200", "98 / 100 / 100%")]
    tb = s.shapes.add_table(len(rows), 5, L, TOP, Inches(8.0), Inches(4.2)).table
    W = [1.0, 2.2, 1.1, 2.4, 1.3]
    for j, w in enumerate(W): tb.columns[j].width = Inches(w)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = tb.cell(i, j); c.text = ""; p = c.text_frame.paragraphs[0]; run = p.add_run(); run.text = v
            col = BLUE if v.startswith("[RL]") else (GRAY if v.startswith("[스크립트]") else DARK)
            font(run, 13, i == 0 or j == 4, RGBColor(255, 255, 255) if i == 0 else col)
            c.fill.solid(); c.fill.fore_color.rgb = DARK if i == 0 else (RGBColor(0xF4, 0xF4, 0xF4) if i % 2 else RGBColor(255, 255, 255))
    media(s, "s20_three_gears_success.mp4", L + Inches(8.2), TOP, FW - Inches(8.2), Inches(4.2))
S("현재 상태: 무엇이 RL이고 무엇이 스크립트인가", "최고 파이프라인은 RL 집기+carry + 스크립트 bridge/삽입. 삽입을 RL로 바꾸면 아직 크게 손해(18.4% vs 58.1%)", [RL_, SC_, RU_],
  s_status,
  "표의 열이 곧 RL/스크립트 경계입니다. large 최고는 CarryFix3 model_8800 + 스크립트 bridge/삽입 58.1%(3축 base, 5 seed)이고, 3 seed 기준 CarryFix3 문서 값은 56.0%로 seed 수와 장면 차이입니다. "
  "all-RL(bridge 없이 RL 삽입) V1은 18.4%, 스크립트 bridge 뒤 RL 삽입(InsertFromBridge)은 오늘 19:00부터 학습하며, medium 35.5%, small 24.5%, 삽입만은 98/100/100%입니다. "
  "개방은 모든 경우 규칙(자동 release)입니다. 한계: 집기 정책은 여전히 벽 밀기로 잡아서 손 안 기울기가 크고, 그것이 bridge와 삽입 모두의 성공률을 깎습니다. "
  "예상 질문: InsertFromBridge 결과는 언제? → 최대 4시간 학습 후 3 seed 선택 + held-out 확인 + 같은 5 seed end-to-end 비교로 보고합니다. 출처: 2026-11-28_insert_handoff.md, 2026-11-29_insert_handoff_v1.md, PPT_OUTLINE_1130.md 슬라이드 20.")
S("cuRobo 구축 ①: sim USD에서 만든 로봇 모델과 충돌 구 88개", "sim과 같은 기구학(오차 0.2~0.6 mm), 충돌 구 88개, 그리퍼는 열린 자세로 고정", [CU_],
  lambda s: lay(s, ["c1_spheres_front.png", "c1_spheres_oblique.png", "c1_spheres_only.png", "c6_curobo_fk_vs_sim.png"], rows=2,
                caps=["메시 + 충돌 구 (정면)", "메시 + 충돌 구 (비스듬히)", "충돌 구만", "cuRobo FK vs sim 끝단"]),
  "URDF는 기성 UR5 URDF가 아니라 sim USD에서 직접 만들어 기구학이 sim과 같습니다: 리셋 자세 끝단 (0.7499, 0.0000, 0.3002) vs sim (0.75, 0, 0.30), 오차 0.2 mm. "
  "충돌 구는 cuRobo RobotBuilder로 16개 링크에 88개, self-collision 무시 행렬은 2,000 샘플로 만들었습니다. 팔 링크는 메시의 92~99%를 덮습니다. "
  "그리퍼는 가장 넓은 열린 자세(finger 0)로 고정해서 닫힌 자세보다 보수적입니다. 한계: 얇은 그리퍼 부품은 표면 구로만 덮여 coverage 숫자가 낮고, release 자세 오차 ~0.6 mm는 sim gear root + 13 mm로 계산한 근사입니다. "
  "예상 질문: 구 88개면 충분한가? → 계획 시 1 cm activation distance를 썼고, sim 재생에서 9개 경로 모두 선반/base와 6.6 mm 이상 떨어져 있었습니다. 출처: 2026-11-28_curobo_prep.md, final_videos/1130_ppt/README.md.")
S("cuRobo 구축 ②: world 충돌 형상", "선반 1, 선반 2, 3축 base, 바닥을 박스로 모델링 (env 좌표 = 로봇 base 좌표)", [CU_],
  lambda s: lay(s, ["c2_world_boxes.png", "c3_pose_pregrasp.png", "c3_pose_home.png", "c3_pose_preinsert.png"], rows=2,
                caps=["world 박스 (실제 환경 위 겹침)", "pre-grasp", "home", "pre-insert"]),
  "world는 env 좌표의 축 정렬 박스입니다: 선반 1(바닥, 천장, 옆·뒤 벽, 위층), 선반 2(바닥, 천장, 옆·뒤 벽), 3축 base 외곽 박스(x −0.095..0.055, y 0.583..0.658, z 0.30..0.345), 바닥 아래 판. "
  "계획 자세는 세 개입니다: pre-grasp(gear root 위 10 cm, 그리퍼 수직), home([0.785, −1.571, 1.571, −1.571, −1.571, 0], 두 선반 사이, 제가 고른 값), pre-insert(large 축 release 자세에서 5 cm 위). "
  "한계: 선반 형상은 CarryFix 장면의 박스와 같지만 실제 메시가 아니라 박스 근사이고, home은 env에 원래 없는 자세라 제가 정했습니다. "
  "예상 질문: pre-insert에서 wrist 3 각도가 다르다던데? → cuRobo는 −0.452 rad, sim offset은 5.831 rad로 2π 차이라 같은 자세이지만, sim에서 실행하기 전에 관절 범위를 확인해야 합니다. 출처: 2026-11-28_curobo_prep.md.")
S("cuRobo 계획 경로 (빈손, gear 미부착)", "9개 계획 모두 성공(0.08~1.9 s). Isaac Lab 재생에서 선반/base 접촉 없음 (최소 거리 6.6 mm)", [CU_],
  lambda s: lay(s, ["c4_path_home_to_pregrasp_center.mp4", "c4_path_pregrasp_to_preinsert.mp4", "c4_path_home_to_preinsert.mp4"],
                caps=["home → pre-grasp (중앙)", "pre-grasp → pre-insert", "home → pre-insert"]),
  "cuRobo는 선반 1, 선반 2, 3축 base, 바닥을 장애물로 두고 요청한 9개 경로를 모두 계획했습니다(계획 0.08~1.9 s, 궤적 1.0~1.5 s). "
  "영상은 대표 3개 경로를 Isaac Lab에서 계획된 관절값 그대로 재생한 것이며, 화면에 '계획 경로 (빈손, gear 미부착)'를 표시했습니다. 재생 중 로봇 메시와 실제 선반·3축 base 사이 최소 거리를 계산하니 9개 모두 3 mm 이내 접촉이 없었고, 가장 가까운 곳은 그리퍼가 선반 1 입구 왼쪽 벽 옆을 지날 때 6.6~8.5 mm, 3축 base와 12.7 mm였습니다. "
  "경계: 이동은 cuRobo이고, 집기와 삽입은 포함되지 않습니다. 한계: gear를 든 상태의 충돌 모델이 없어 pre-insert 쪽 경로는 실제 운반 시 여유가 더 작습니다. "
  "예상 질문: 계획 시간이 1.9 s인 건? → 첫 호출의 워밍업 때문이고 이후 호출은 0.08~0.23 s입니다. 출처: 2026-11-28_curobo_prep.md, curobo_prep/plan_check.json, final_videos/1130_ppt/README.md.")
S("cuRobo: 9개 경로 전체", "home ↔ pre-grasp(중앙 + 네 모서리), home ↔ pre-insert, pre-grasp → pre-insert", [CU_],
  lambda s: lay(s, ["c5_paths_3x3.mp4"]),
  "9개 경로 전체를 3x3으로 붙인 영상입니다: pre-grasp(중앙) → home, home → pre-insert, pre-insert → home, home → pre-grasp(중앙), home → pre-grasp 네 모서리(0.78/0.72, ±0.10), pre-grasp(중앙) → pre-insert. "
  "모두 빈손 기준이고 gear는 붙어 있지 않습니다. 경로별 접촉 확인 결과는 README에 있습니다. "
  "9개 모두 선반/base 접촉 없음(최소 6.6 mm). 한계: 집기 접근(plan_grasp)과 최종 하강/삽입은 계획하지 않았습니다. PhysX 접촉 이벤트는 이 GPU 설정에서 전달되지 않아(양성 대조 실패) 렌더 메시 기준 거리로 판정했습니다. "
  "예상 질문: 모서리 위치에서도 되나? → spawn 범위 네 모서리(x ±3 cm, y ±10 cm) 모두 계획에 성공했습니다. 출처: 2026-11-28_curobo_prep.md.")
def s_gear(s):
    vw = Inches(8.7)
    media(s, "c7_curobo_path_with_large_gear.mp4", L, TOP, vw, AH)
    textbox(s, L + vw + Inches(0.25), TOP + Inches(0.3), FW - vw - Inches(0.25), AH - Inches(0.3), [
        [("계획 ", MID, False), ("0.10 s", DARK, True)],
        [("이동 ", MID, False), ("1.53 s", DARK, True)],
        [("최소 거리 ", MID, False), ("26 mm", DARK, True), (" (그리퍼–base)", MID, False)],
        [("gear–base ", MID, False), ("42 mm", DARK, True)],
        [("손 안 기울기 ", MID, False), ("1.7° 유지", DARK, True), (", 미끄러짐 없음", MID, False)],
        "",
        [("gear 인식 검증", GREEN, True)],
        [("gear 테두리에만 닿는 테스트 상자", MID, False)],
        [("→ gear 부착 시 계획 거부,", DARK, False)],
        [("   부착 안 하면 계획 성공", DARK, False)]], size=17)
S("large gear를 쥔 상태의 cuRobo 경로", "쥔 gear까지 충돌 모델에 넣고 계획 → Isaac Lab에서 실제로 쥐고 재생해도 충돌 없음", [CU_],
  s_gear,
  "닫힌 그리퍼 형상(Isaac에서 large gear를 실제로 쥐었을 때의 손가락 자세)과 large gear(USD 크기 기준 구 22개)를 cuRobo 충돌 모델에 붙이고, gear를 선반 1 밖으로 뺀 자세에서 large 축 위 pre-insert까지 계획했습니다(계획 0.10 s, 이동 1.53 s). "
  "gear 테두리에만 닿는 작은 테스트 상자를 넣으면 gear를 붙였을 때만 계획이 거부되어, cuRobo가 쥔 gear를 실제로 장애물로 본다는 것을 확인했습니다. "
  "Isaac Lab에서 gear를 실제로 쥔 채 PD로 재생해도 gear는 미끄러지지 않았고(손 안 1.7° 유지), 최소 거리는 그리퍼–base 26 mm, gear–base 42 mm로 3 mm 이내 접촉이 없었습니다. "
  "한계는 gear를 스크립트로 똑바로 쥐여준 상태, 시작 자세 1개, 축 위 하강 미계획이라는 점입니다. 예상 질문: gear를 붙여서 경로가 달라졌나? → 이 시작에서는 gear가 장애물에 가까워지지 않아 gear 없이 계획한 경로와 같았습니다. 출처: experiments/2026-11-30_curobo_gear_attached.md.")
S("cuRobo: 현재 한계", "gear를 붙인 계획·재생까지 확인. 남은 것은 실제 hand-off 조건과 삽입 하강", [CU_],
  lambda s: textbox(s, L, TOP + Inches(0.2), FW, AH, [
      [("① gear를 똑바로 쥐여준 상태: ", DARK, True), ("스크립트로 손 안 0°로 쥐여줌. 실제 hand-off는 손 안 기울기 최대 약 80°.", DARK, False)],
      [("② 시작 자세 1개: ", DARK, True), ("IK로 고른 선반 밖 자세 하나만 확인 (model_8800 에피소드 자세 아님).", DARK, False)],
      [("③ 축 위 하강 미계획: ", DARK, True), ("pre-insert(축 위 5 cm)까지만. 하강·삽입과 집기 접근(plan_grasp)은 계획 안 함.", DARK, False)],
      [("④ 거리 기준 검사: ", DARK, True), ("PhysX 접촉 이벤트가 이 설정에서 전달되지 않아 렌더 메시 거리(3 mm)로 판정. base는 축 포함 박스 하나로 근사.", DARK, False)],
      [("⑤ 기타: ", DARK, True), ("9개 빈손 경로는 열린 그리퍼 기준. wrist 3가 sim과 2π 차이(관절 범위 확인 필요). 집기·운반·삽입을 이어서 실행한 검증은 아직 없음.", DARK, False)]], size=20),
  "gear를 붙인 계획과 재생까지는 확인했지만, gear는 스크립트로 손 안 0°로 똑바로 쥐여준 상태였고 실제 hand-off에서는 손 안 기울기가 최대 약 80°까지 나옵니다. "
  "시작 자세는 IK로 고른 하나뿐이고, pre-insert에서 축 위로 내려가 꽂는 하강 구간과 집기 접근은 계획하지 않았습니다. "
  "접촉 여부는 PhysX 접촉 이벤트가 전달되지 않아 렌더 메시 거리(3 mm 이내 = 접촉)로 판정했고, base는 축을 포함한 박스 하나로 근사했습니다. "
  "예상 질문: 다음 단계는? → model_8800의 실제 hand-off 자세(기운 gear)를 시작으로 여러 개 계획하고, 하강까지 붙여 RL 삽입과 연결합니다. 출처: experiments/2026-11-30_curobo_gear_attached.md, 2026-11-28_curobo_prep.md.")
S("12/7 목표: RL-only vs cuRobo 하이브리드", "gear 3개 단독 + 3개 순서대로를 같은 조건에서 비교", [RL_, CU_, RU_],
  lambda s: (lay(s, ["s21_rlonly_vs_hybrid_blocks.png"])),
  "12/7까지 두 방식을 같은 조건에서 비교합니다. RL-only는 집기+carry RL → 세우기+삽입 RL이고, 하이브리드는 집기 RL → 이동+세우기 cuRobo → 삽입 RL입니다. 개방은 둘 다 규칙입니다. "
  "평가 시나리오는 ① large/medium/small 각각 단독, ② 3개를 한 base에 순서대로(이미 꽂힌 이웃 gear 있음)입니다. "
  "일정(안): 12/1~3 InsertFromBridge 마무리 + cuRobo 이동 sim 실행, 12/4~6 3개 순서대로 시나리오 구성과 두 방식 평가, 12/7 비교 결과. "
  "한계: RL 삽입의 정렬 정밀도와 RL 집기의 벽 밀기가 아직 해결되지 않았습니다. 예상 질문: 하이브리드에서 집기도 스크립트로 하면? → 수직 집기는 스크립트로 0.4~2°가 확인돼 있어 비교 항목으로 넣을 수 있습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 21.")
# ---------------- 부록 ----------------
APPX = []
def A(title, msg, tag, body, note): APPX.append((title, msg, tag, body, note))
A("타임라인 (11-12 ~ 11-29)", "삽입 → 크기 확장 → carry 수정 → all-RL 순서로 병목을 옮겨 왔다", None,
  lambda s: textbox(s, L, TOP, FW, AH, ["11-12~16  low-start 진단, 축 교체, action 0 수정 → 삽입 0% 원인 3개 분리", "11-17~24  release 실험 → 자동 release → model_325 98.4 / 97.7 / 98.0%",
      "11-24~25  실제 carry 연결, 스크립트 bridge → medium 7.8% → 21.9 / 22.7%", "11-25~26  3축 base, large / small 삽입 → model_3200 100%, model_200 100%",
      "11-26  medium 집기 정책 이식 → 21.9 / 1.6 / 0.8%", "11-26~27  CarryFix → 46.6 / 35.5 / 24.5%", "11-27~28  선반 진단, 강건성, reset 버그, CarryFix2/3 → 56.0% (held-out 55.1%), cuRobo 준비",
      "11-28~29  all-RL 삽입 → V0 14.3%, V1 18.4% vs 스크립트 58.1%"], size=18),
  "2주간의 흐름입니다. 병목을 삽입 → 크기 확장 → carry 수정 → all-RL 순서로 옮겨 왔고, 각 줄의 숫자는 본편 슬라이드와 같습니다. 삽입은 처음엔 RL이 개방까지 했지만 11-17~24 이후 개방은 규칙(자동 release)입니다. 한계: 날짜별 숫자는 seed 수와 장면이 조금씩 다릅니다(예: 56.0%는 3 seed, 58.1%는 3축 base 5 seed). 예상 질문: 가장 시간이 많이 든 부분은? → medium 삽입 release 설계(11-17~24)였습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 2, 2026-11-29_insert_handoff_v1.md.")
A("실제 carry와 연결: 7.8% → 스크립트 bridge로 21.9%", "98% 삽입 정책도 실제 hand-off 자세에서는 거의 실패. gear를 세워 주는 bridge가 필요했다", [RL_, SC_],
  lambda s: lay(s, ["s06_carry_then_bridge_insert.mp4"]),
  "이 부록 슬라이드는 bridge가 왜 필요한지 보여줍니다. carry 정책 model_4123이 peg 3 cm 안에 오면 hand-off합니다. 바로 넘기면 hand-off 때 gear z ~0.71, tilt ~70°라 model_325의 시작 분포 밖이어서 0%였습니다. "
  "60-step 관절 bridge 후 model_325는 7.8%, 스크립트 bridge + 스크립트 삽입은 21.9/22.7%입니다. 영상은 carry(RL)와 bridge+삽입(스크립트)을 이어 붙였습니다. "
  "경계: carry RL → bridge 스크립트 → 삽입 스크립트. 예상 질문: 같은 bridge 뒤 model_325는? → 7.8~8.2%로 frame shift 때문에 분포 밖이었습니다. 출처: PPT_OUTLINE_1130.md 슬라이드 6.")
A("선반 영향: medium gear가 천장 앞턱에 걸림", "선반이 gear를 쳐서 떨어뜨리는 경우는 실패의 3~18%. medium만 천장 앞턱이 눈에 띈다", [RL_, SC_],
  lambda s: lay(s, ["s14_ceiling_lip_hit.mp4"]),
  "선반 접촉 후 15 step 안에 gear를 잃는 비율은 medium 18%, large 14%, small 3%입니다. 천장 제거(테스트 전용) 시 medium 37.1 → 43.6%입니다. "
  "medium은 선반 1을 나올 때 35%가 천장 앞턱에 부딪히고, 그 episode는 손 안 각도가 12° → 31°로 커집니다. 영상은 seed 42에서 gear가 앞턱 모서리에 걸린 뒤 떨어진 env 40입니다(256 env 중 같은 유형 4개). 경계: carry RL, bridge·삽입 스크립트. 한계: 선반 접촉은 렌더 메시 기준 3 mm 거리로 판정한 것이라 PhysX 접촉 보고와 다를 수 있습니다. 예상 질문: 천장을 높이면? → 천장 제거 시 medium +6.5%p로, 효과는 있지만 주 원인은 아닙니다. 출처: experiments/shelf_diag/analysis.md, 2026-11-27_shelf_diag.md.")
A("pre-grasp에서 시작해도 다시 벽으로 민다", "스크립트로 gear 10 cm 위까지 데려다줘도 RL 집기 정책은 다시 벽으로 민다", [SC_, RL_],
  lambda s: lay(s, ["s16_pregrasp_then_wallpush.mp4"]),
  "CarryFix3 model_8800은 정상 시작 56.0%, 스크립트 pre-grasp 시작 48.4%이고, pre-grasp 시작 때 벽 밀기는 92.2%입니다. CarryFix2는 51.7% / 51.7%, 72.2%입니다. "
  "즉 한계는 어디서 시작하느냐가 아니라 어떻게 잡느냐이고, cuRobo로 접근만 바꾸면 ~50%가 상한으로 추정됩니다. 영상은 스크립트 IK가 50 step 동안 gear 위 10 cm까지 데려간 뒤 RL이 이어받아 gear를 48.6 cm 밀어 벽에서 잡는 장면입니다(seed 42, env 2). 경계: 접근 스크립트 → 집기+carry RL → bridge·삽입 스크립트. 예상 질문: 그럼 집기도 스크립트로? → 수직 집기는 0.4~2°로 가능하므로 하이브리드 비교 항목입니다. 출처: PPT_OUTLINE_1130.md 슬라이드 16, 2026-11-28_carryfix3_large.md.")
A("삽입 강건성: medium / small", "medium RL은 10°에서 68.0%, small RL은 10°에서 47.5%", [RL_, SC_],
  lambda s: lay(s, ["s17_robustness_medium.png", "s17_robustness_small.png"]),
  "medium: 10° 99.2/68.0, 45° 99.4/29.1, 60° 45.9/0.4. small: 10° 100/47.5, 60° 48.2/31.8. 축 위치 오차 3 mm에서 medium RL 63.7%, small RL 54.3%입니다. 스크립트는 기울기 45°까지 97~100%를 유지합니다. 같은 시작 상태에서 삽입만 스크립트 vs RL로 바꿔 비교했고, 개방은 둘 다 규칙입니다. 예상 질문: small RL이 60°에서도 31.8%인 이유는? → 기울기 방향의 운으로, 한쪽 방향만 성공합니다. 출처: 2026-11-27_insert_robustness.md.")
A("reset 버그: 이전 접촉이 남아 gear를 걷어참", "60° 다음 0° episode가 step 5에 51°로 걷어차임 → 조건마다 새 프로세스로 재실행", [SC_],
  lambda s: lay(s, ["s17_reset_bug.mp4"]),
  "gear를 쥔 채 시작하는 env에서 이전 episode가 다른 각도로 쥔 채 끝나면 PhysX 손가락-gear 접촉이 남아 새 gear를 걷어찹니다. 스크립트 삽입 96.9 → 67.6%. "
  "오늘 다시 재현한 영상에서는 60° 다음 0° episode의 gear가 step 5에 42° 기울어졌고, 0° 성공률이 76.6%(새 프로세스 99.2%)로 떨어졌습니다. 보고된 숫자는 모두 첫 episode 평가라 영향 없고, 수정 옵션 refresh_contacts를 추가했습니다. 예상 질문: 학습에는 영향이 없었나? → 영향 episode가 1% 미만이었고, CarryFix 환경은 리셋 때 gripper를 열어 해당 없습니다. 출처: 2026-11-27_insert_robustness.md, 2026-11-28_reset_check.md.")
A("gear 3개 대표 성공 장면", "large(model_8800) / medium(CarryFix model_4600) / small(model_6500)", [RL_, SC_],
  lambda s: lay(s, ["s20_three_gears_success.mp4"]),
  "세 gear 모두 집기+carry RL → bridge·삽입 스크립트 → 개방 규칙입니다. end-to-end는 large 58.1%(5 seed, 3축 base), medium 35.5%, small 24.5%입니다. 한계: 대표 성공 장면이라 실패가 더 많다는 점(특히 small)을 함께 말해야 하고, small은 기존 영상이라 카메라가 다릅니다. 예상 질문: small이 가장 낮은 이유는? → 99.6%를 넘어뜨린 뒤 잡아서 손 안 기울기가 큽니다. 출처: PPT_OUTLINE_1130.md 슬라이드 20.")
A("체크포인트 목록", None, None,
  lambda s: textbox(s, L, TOP - Inches(0.4), FW, AH, ["medium 삽입: 2026-11-24_17-23-03_place_lowauto_resume300/model_325.pt", "large 3축 삽입: 2026-11-26_00-50-51_place_large3ax_scratch/model_3200.pt",
      "small 3축 삽입: 2026-11-26_18-11-10_place_small3ax_scratch/model_200.pt", "CarryFix large / medium / small: carryfix_large/model_5700, carryfix_medium/model_4600, carryfix_small/model_6500",
      "CarryFix2 / 3 (large): 2026-11-28_10-09-59_carryfix2_large/model_8200, 2026-11-28_16-59-28_carryfix3_large/model_8800",
      "all-RL 삽입 V0: 2026-11-29_03-07-07_insert_handoff3/model_5800.pt", "all-RL 삽입 V1: 2026-11-29_16-47-14_insert_handoff_v1b/model_5900.pt",
      "InsertFromBridge 초기값: 2026-11-29_17-00-00_bridge_init/model_3200.pt (학습 19:00~)"], size=15),
  "Q&A용 체크포인트 목록입니다. 모든 경로는 logs/rsl_rl/shelf_retrieval_ur5/ 아래입니다. InsertFromBridge는 초기값만 있고 학습은 19:00에 시작합니다. 예상 질문: 재현하려면? → 각 실험 문서에 명령과 seed가 있습니다. 출처: PPT_OUTLINE_1130.md 부록 A, 2026-11-29_insert_handoff_v1.md.")

def build(out):
    for i, (title, msg, tag, body, note) in enumerate(SLIDES + [("부록", None, None, None, "이후는 부록입니다. 본편에서 다루지 않은 연결 실험, 진단 영상, 강건성 그래프, reset 버그, 체크포인트 목록이 있습니다. 질문이 나오면 해당 슬라이드로 이동합니다.")] + APPX):
        s = prs.slides.add_slide(BLANK)
        if title == "부록":
            textbox(s, 0, Inches(3.0), SW, Inches(1.2), "부록", size=48, bold=True, align=PP_ALIGN.CENTER)
        else:
            header(s, title, msg, tag)
            if body: body(s)
        notes(s, note); set_notes_font(s)
        textbox(s, SW - Inches(0.9), SH - Inches(0.4), Inches(0.7), Inches(0.3), str(i + 1), size=11, color=MID, align=PP_ALIGN.RIGHT)
    prs.save(out); print("SAVED", out, len(prs.slides._sldIdLst), "slides | missing:", len(MISSING)); [print("  MISSING", m) for m in MISSING]

if __name__ == "__main__": build(sys.argv[1])
