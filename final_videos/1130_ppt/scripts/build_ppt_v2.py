"""v2 of the 11/30 deck: build_ppt.py (unchanged, = presentation_1130_final.pptx) + 3 slides:
cuRobo 소개, 역할 분담 (cuRobo 파트 앞), 다음 주 계획 (12/7 목표 뒤, 부록 앞). Prints the slide list.
usage: python build_ppt_v2.py <out.pptx>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_ppt as B
from build_ppt import (Inches, Pt, RGBColor, PP_ALIGN, MSO_ANCHOR, MSO_SHAPE, textbox, font, L, TOP, FW, AH, SW,
                       BLUE, GRAY, GREEN, DARK, MID, RL_, CU_, RU_)
from pptx.enum.dml import MSO_LINE

def box(s, x, y, w, h, text, fill, size=16, fg=RGBColor(255, 255, 255), bold=True):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h); b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.fill.background()
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.margin_left = tf.margin_right = Inches(0.08)
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln; font(r, size if i == 0 else size - 3, bold if i == 0 else False, fg)
    return b

def arrow(s, x, y, w, h):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, h); a.fill.solid(); a.fill.fore_color.rgb = RGBColor(0xBB, 0xBB, 0xBB); a.line.fill.background()

# ---- [추가 1] cuRobo란?
def s_curobo_intro(s):
    half = FW // 2
    textbox(s, L, TOP + Inches(0.3), half - Inches(0.3), AH - Inches(0.3), [
        [("NVIDIA", DARK, True), ("의 GPU 가속 모션 플래닝 라이브러리", DARK, False)], "",
        [("로봇 = ", MID, False), ("충돌 구(sphere)", DARK, True)],
        [("장애물 = ", MID, False), ("박스 / 메시", DARK, True), ("로 근사해 충돌 검사", MID, False)], "",
        [("시작 자세 → 목표 자세", DARK, True)],
        [("충돌 없고 부드러운 관절 궤적을 최적화로 계산", MID, False)], "",
        [("우리 환경 측정", GREEN, True)],
        [("경로 1개 계획 ", MID, False), ("0.08~1.9 s", DARK, True), (" (첫 호출 1.9 s)", MID, False)],
        [("대부분 ", MID, False), ("0.1~0.2 s", DARK, True)]], size=20)
    x = L + half; w = FW - half; y = TOP + Inches(0.05); h = AH - Inches(0.1)
    b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h); b.fill.background()
    b.line.color.rgb = GRAY; b.line.width = Pt(2); b.line.dash_style = MSO_LINE.DASH
    tf = b.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "장애물 회피 예시 (GIF 삽입 예정)"; font(r, 18, False, GRAY)

NOTE1 = ("cuRobo는 NVIDIA가 만든 GPU 기반 모션 플래닝 라이브러리로, 로봇을 충돌 구로, 장애물을 박스나 메시로 근사해 충돌을 검사하면서 시작 자세에서 목표 자세까지 충돌 없고 부드러운 관절 궤적을 최적화로 계산합니다. "
         "RL은 보상을 보고 시행착오로 정책을 학습하지만, cuRobo는 로봇 모델과 장애물 위치를 알고 있다는 전제에서 학습 없이 바로 경로를 계산한다는 점이 다릅니다. "
         "우리 환경(선반 2개, 3축 base, 바닥)에서 측정한 계획 시간은 경로 1개당 0.08~1.9 s였고, 1.9 s는 첫 호출의 워밍업 때문이며 나머지는 대부분 0.1~0.2 s였습니다. "
         "이 숫자는 공식 벤치마크가 아니라 우리가 직접 잰 값입니다. "
         "오른쪽은 장애물 회피 예시 GIF가 들어갈 자리입니다. 출처: experiments/2026-11-28_curobo_prep.md.")

# ---- [추가 2] 왜 cuRobo인가
def s_why(s):
    lw = Inches(1.7); bw = Inches(2.45); aw = Inches(0.45); bh = Inches(1.0); g = Inches(0.1)
    rows = [("RL-only", [("집기 + carry", BLUE, ""), ("세우기 + 삽입", BLUE, "")], [("18.4%", DARK, True), ("  (all-RL V1)", MID, False)]),
            ("하이브리드", [("집기", BLUE, ""), ("이동 + gear 세우기", GREEN, ""), ("삽입", BLUE, "InsertFromBridge")], [("학습 중", MID, True)])]
    for k, (lab, blocks, res) in enumerate(rows):
        y = TOP + Inches(0.2) + k * (bh + Inches(0.45))
        textbox(s, L, y, lw, bh, lab, size=20, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        x = L + lw
        for i, (t, c, sub) in enumerate(blocks):
            tag = "[RL]" if c == BLUE else "[cuRobo]"
            box(s, x, y, bw, bh, f"{t}\n{tag}" + (f" {sub}" if sub else ""), c, size=17)
            x += bw
            if i < len(blocks) - 1: arrow(s, x + g, y + bh // 2 - Inches(0.15), aw - 2 * g, Inches(0.3)); x += aw
        arrow(s, x + g, y + bh // 2 - Inches(0.15), aw - 2 * g, Inches(0.3))
        textbox(s, x + aw, y, SW - (x + aw) - Inches(0.3), bh, [res], size=20, anchor=MSO_ANCHOR.MIDDLE)
    y = TOP + Inches(3.25)
    textbox(s, L, y, FW, Inches(0.4), "근거", size=16, bold=True, color=MID)
    for k, (head, tail) in enumerate([("RL carry: ", "gear를 벽/구석으로 밀어 비뚤게 쥠 (들기 전 약 30 cm 밈)"),
                                       ("all-RL 삽입: ", "누운 gear 세우기와 마지막 mm 정렬에서 실패")]):
        yy = y + Inches(0.5) + k * Inches(0.7)
        c = s.shapes.add_shape(MSO_SHAPE.OVAL, L, yy + Inches(0.05), Inches(0.4), Inches(0.4)); c.fill.solid(); c.fill.fore_color.rgb = BLUE; c.line.fill.background()
        tf = c.text_frame; tf.margin_left = tf.margin_right = 0; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = "!"; font(r, 14, True, RGBColor(255, 255, 255))
        textbox(s, L + Inches(0.55), yy, FW - Inches(0.6), Inches(0.5), [[(head, DARK, True), (tail, DARK, False)]], size=18, anchor=MSO_ANCHOR.MIDDLE)

NOTE2 = ("원래 캡스톤 설계는 Global Transit은 cuRobo, Local Manipulation은 RL로 나누는 구조였고, 지금까지의 결과가 이 분담이 맞다는 근거를 줍니다. "
         "RL carry 정책은 들기 전에 gear를 약 30 cm 밀어 벽이나 구석에 붙여 잡기 때문에 손 안에서 비뚤게 쥐고, all-RL 삽입(V1)은 누운 gear를 세우는 것과 마지막 mm 정렬에서 실패해 끝까지 18.4%에 그쳤습니다. "
         "그래서 장애물 사이를 지나는 큰 이동과 gear 세우기는 cuRobo에 맡기고, 접촉이 많은 집기와 삽입은 RL로 두는 하이브리드를 계획하고 있으며, 삽입 쪽은 InsertFromBridge로 학습 중입니다. "
         "스크립트 pipeline 58.1%는 RL/cuRobo 비교의 목표가 아니라 참고 기준선입니다. "
         "한계: 하이브리드에서도 RL 집기가 gear를 많이 기울여 쥐면(60° 이상) cuRobo로 세우는 동작이 관절 범위에 막힐 수 있습니다. "
         "출처: 2026-11-27_shelf_diag.md, 2026-11-29_insert_handoff_v1.md, 2026-11-30_curobo_gear_attached.md.")

# ---- [추가 3] 다음 주 계획
def s_next(s):
    rows = [("날짜", "할 일", "결과물"),
            ("12/1~2", "InsertFromBridge 결과 확인 · 하이브리드 연결\n(RL 집기 → cuRobo 넘김 조건, 쥔 gear 기울기를 반영한 cuRobo 목표 자세, InsertFromBridge로 넘김)", "large 하이브리드 끝까지 실행"),
            ("12/3", "large 하이브리드 vs RL-only 비교\n(끝까지 성공률, 선반 충돌, drop, 시간, jerk)", "large 비교표"),
            ("12/4", "medium, small로 확장", "크기별 비교표"),
            ("12/5", "gear 3개 선반 배치 점검 + 순서대로(large → medium → small) 시나리오", "3개 순서 장면"),
            ("12/6", "3개 순서 시나리오 RL-only / 하이브리드 평가, 영상", "평가표 + 영상"),
            ("12/7", "최종 발표", "발표 자료")]
    tb = s.shapes.add_table(len(rows), 3, L, TOP, FW, Inches(4.6)).table
    for j, w in enumerate([1.3, 8.6, 2.63]): tb.columns[j].width = Inches(w)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = tb.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
            for k, ln in enumerate(v.split("\n")):
                p = c.text_frame.paragraphs[0] if k == 0 else c.text_frame.add_paragraph(); run = p.add_run(); run.text = ln
                font(run, 15 if k == 0 else 12, i == 0 or (j == 0), RGBColor(255, 255, 255) if i == 0 else (DARK if k == 0 else MID))
            c.fill.solid(); c.fill.fore_color.rgb = DARK if i == 0 else (RGBColor(0xF4, 0xF4, 0xF4) if i % 2 else RGBColor(255, 255, 255))
    textbox(s, L, TOP + Inches(4.85), FW, Inches(0.5), [[("밀릴 때 우선순위: ", DARK, True),
             ("① large 단독 비교  ② medium/small 단독  ③ 3개 순서 하이브리드  ④ 3개 순서 RL-only", DARK, False)]], size=17)

NOTE3 = ("다음 주는 12/1~2에 InsertFromBridge 결과를 확인하고 RL 집기 → cuRobo → InsertFromBridge를 잇는 하이브리드를 만든 뒤, 12/3 large 비교, 12/4 medium·small 확장, 12/5~6 gear 3개 순서 시나리오 평가, 12/7 최종 발표 순서로 갑니다. "
         "가장 큰 위험은 두 가지입니다. 첫째, 하이브리드 연결에서 RL 집기가 gear를 비뚤게 쥐면 cuRobo 목표 자세가 관절 범위에 막힐 수 있어서, 쥔 gear 기울기를 측정해 목표 자세를 바꾸고 너무 기운 경우는 넘김 조건에서 걸러 따로 집계합니다. "
         "둘째, gear 3개 장면에서 RL 집기가 벽 밀기처럼 옆으로 쓸면서 이웃 gear를 밀 수 있어서, 12/5에 배치 간격을 먼저 점검하고 이웃 gear 이동량을 평가 항목에 넣습니다. "
         "일정이 밀리면 화면 아래 우선순위대로 large 단독 비교부터 지킵니다.")

i12 = next(i for i, x in enumerate(B.SLIDES) if x[0].startswith("12/7 목표"))
B.SLIDES.insert(i12 + 1, ("다음 주 계획", "12/1~12/7: 하이브리드 연결 → 크기별 비교 → gear 3개 순서 시나리오", [RL_, CU_], s_next, NOTE3))
i16 = next(i for i, x in enumerate(B.SLIDES) if x[0].startswith("cuRobo 구축 ①"))
assert i16 == 15, i16
B.SLIDES.insert(i16, ("왜 cuRobo인가: 역할 분담", "장애물이 있는 큰 이동은 cuRobo, 접촉이 많은 국소 조작은 RL", [RL_, CU_], s_why, NOTE2))
B.SLIDES.insert(i16, ("cuRobo: GPU 기반 모션 플래닝", "장애물을 피하는 관절 경로를 GPU로 빠르게 계산한다", [CU_], s_curobo_intro, NOTE1))

if __name__ == "__main__":
    B.build(sys.argv[1])
    allt = [x[0] for x in B.SLIDES] + ["부록"] + [x[0] for x in B.APPX]
    for i, t in enumerate(allt): print(f"LIST {i + 1}\t{t}")
