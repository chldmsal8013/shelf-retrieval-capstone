"""Edits of existing videos (no new rendering): side-by-side, 3-way, montage, concat, with Korean labels.
usage: python b_existing.py s03 s045 s06 s08 s09 s12"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__)); import vtool as V
FV = os.path.expanduser("~/shelf_retrieval/final_videos/"); OUT = FV + "1130_ppt/"
def clip(p, speed=1.0, t0=0, t1=None):
    fr, fps = V.read(FV + p); fr = fr[int(t0 * fps): (int(t1 * fps) if t1 else None)]; return V.resample(fr, fps, speed)
def seg(frames, left, right=None, bottom=None): return [V.label(V.fit(f), left, right, bottom) for f in frames]
def s03():
    a = clip("large_dev/1_FAIL_scripted_origLargeAxle_d9.5h20_rel0.333_seed1.mp4"); b = clip("large_dev/2_SUCCESS_scripted_3axleChamferAxle_d6.5_rel0.333_seed1.mp4")
    out = V.panels([a, b], ["원래 축 (반경 틈 0.25 mm)  [스크립트]", "가는 모따기 축  [스크립트]"], ["0/4 꽂힘", "4/4 꽂힘"], title_sz=30)
    V.write(V.hold(out), OUT + "s03_axle_original_vs_chamfer.mp4")
def s045():
    out = []
    a = clip("place_lowstart_1116/1_defaultpose_before_after_SIDEBYSIDE.mp4", t1=7); out += seg(a, "① 기본 자세 수정 전 / 후  [RL]", "왼쪽: shelf 1로 끌려감 · 오른쪽: peg 위 유지")
    b = clip("2026-11-25_pipeline/3c_instant_drop_lowrecentre_model299_env0_s42.mp4", speed=0.6); out += seg(b, "② recentring: 바로 놓음  [RL]", "40~44%, step 0에 개방 (0.6배속)")
    c = clip("2026-11-25_pipeline/3a_hover_trap_lowgate4_model299_env0_s42.mp4", t1=6); out += seg(c, "③ 4 mm 안에서만 release: hover 함정  [RL]", "정렬돼도 놓지 않음")
    d = clip("2026-11-25_pipeline/4_model325_centred_env2_s42.mp4", speed=0.6); out += seg(d, "④ 자동 release  [Rule]", "model_325: 98.4 / 97.7 / 98.0% (0.6배속)")
    e = clip("2026-11-25_pipeline/4_model325_20mm_off_env0_s42.mp4", speed=0.6); out += seg(e, "④ 자동 release, 20 mm 어긋난 시작  [Rule]", "model_325 (0.6배속)")
    V.write(V.hold(out), OUT + "s05_medium_release_montage.mp4")
def s06():
    a = clip("2026-11-25_pipeline/5_carry_model4123_env17_s42.mp4"); b = clip("2026-11-25_pipeline/6_headline_env69_s42_closeup.mp4", t1=9.0)
    out = seg(a, "집기 + carry  [RL]", "model_4123") + seg(b, "bridge + 삽입  [스크립트]", "medium end-to-end 21.9 / 22.7%")
    V.write(V.hold(out), OUT + "s06_carry_then_bridge_insert.mp4")
def s08():
    a = clip("large_dev/3a_TRAIN_early_3axleLarge_model100_seed42.mp4"); b = clip("large_dev/3b_TRAIN_collapse_3axleLarge_model3300_seed42.mp4"); c = clip("large_dev/3c_TRAIN_final_3axleLarge_model3200_seed42.mp4")
    out = V.panels([a, b, c], ["model_100 (초기)", "model_3300 (붕괴)", "model_3200 (최종)"], ["0/4", "10.9%", "100%"], title_sz=28)
    out = [V.label(f, None, None, "삽입 [RL] + 개방 [규칙: 자동 release] · large 3축 · seed 42 · 4 envs") for f in out]
    V.write(V.hold(out), OUT + "s08_large_insert_3way.mp4")
def s09():
    a = clip("small_dev/1_FAIL_scripted_small3g_openInstant_rel0.333_seed1.mp4"); b = clip("small_dev/3_SUCCESS_scripted_small4.9g_openRamp0.5s_rel0.333_seed1.mp4"); c = clip("small_dev/4_FINAL_policy_small4.9g_model200_normalStart_seed1.mp4")
    out = V.panels([a, b, c], ["3 g, 즉시 개방 [스크립트]", "4.9 g + 0.5초 개방 [스크립트]", "model_200 [RL]"], ["넘어짐 발생", "63/63", "100%"], title_sz=26)
    out = [V.label(f, None, None, "small 3축 · seed 1 · 4 envs · 개방은 [규칙]") for f in out]
    V.write(V.hold(out), OUT + "s09_small_insert_3way.mp4")
def s12():
    a = clip("pipeline_large_small/pipeline_large_mediumCarry4123_bridge_scriptedInsert_seed42.mp4"); b = clip("large_carry_diag/pipeline_large_carryfix_model5700_bridge_scriptedInsert_seed42.mp4")
    out = V.panels([a, b], ["CarryFix 전: model_4123 [RL]", "CarryFix 후: model_5700 [RL]"], ["large end-to-end 1.6%", "46.6%"], title_sz=30)
    V.write(V.hold(out), OUT + "s12_carryfix_before_after.mp4")
for w in sys.argv[1:]: globals()[w]()
