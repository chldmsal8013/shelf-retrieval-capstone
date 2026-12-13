"""Label + cut pipe_vid.py renders (raw/<prefix>_env<i>.mp4 + _meta.npz) into PPT clips. Stage label (top left) follows the
per-frame phase from the meta file. usage: python compose_pipe.py s01 | s18 | s19"""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(__file__)); import vtool as V
D = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/")
def load(prefix, env):
    m = np.load(D + f"raw/{prefix}_meta.npz", allow_pickle=True); k = list(m["show"]).index(env)
    fr, fps = V.read(D + f"raw/{prefix}_env{env}.mp4"); return m, k, fr, fps
def build(prefix, env, t0, t1, speed, stage, right, bottom_fn, out):
    m, k, fr, fps = load(prefix, env); res = []
    n = int(round((t1 - t0) / fps / speed * V.FPS))
    for j in range(n):
        t = min(t0 + int(j / V.FPS * speed * fps), len(fr) - 1)
        st = stage(m, k, t); b = bottom_fn(m, k, t) if bottom_fn else None
        res.append(V.label(fr[t], st, right, b))
    V.write(V.hold(res), D + out)
def st_pipe(m, k, t):
    ph, bs, la = m["phase"][t, k], m["bstep"][t, k], m["latched"][t, k]
    if ph == 0: return "집기 + carry  [RL]"
    if la: return "개방  [규칙: 자동 release]"
    return "bridge  [스크립트]" if bs < int(m["bridge_steps"]) else "삽입  [스크립트]"
def st_allrl(m, k, t):
    ph, la = m["phase"][t, k], m["latched"][t, k]
    if ph == 0: return "집기 + carry  [RL]"
    return "개방  [규칙: 자동 release]" if la else "삽입  [RL]  (bridge 없음)"
def seated(m, k, t): return "꽂힘" if m["seated"][t, k] else None
w = sys.argv[1]
if w == "s01":
    build("s01b", int(sys.argv[2]) if len(sys.argv) > 2 else 1, 0, 450, 1.0, st_pipe, "CarryFix3 model_8800 · large · end-to-end 58.1% (5 seed)", seated, "s01_pipeline_cf3_scripted.mp4")
if w == "s18":
    build("s18_v1", 1, 30, 240, 0.5, st_allrl, "all-RL V1 model_5900 · 성공 예 · 0.5배속", seated, "s18_allrl_v1_success.mp4")
if w == "s19":
    def hov(m, k, t): return "정렬 창(4 mm / 10°) 밖에서 맴돎 → 자동 release가 안 열림" if t > 160 else None
    build("s18_v1", 251, 40, 600, 1.0, st_allrl, "all-RL V1 model_5900 · 실패 예 (hand-off의 2/3가 release 못 함)", hov, "s19_allrl_v1_fail_hover.mp4")
if w == "s14":
    def hit(m, k, t): return "gear가 선반 1 천장 앞턱에 걸림 → 놓침 (medium은 선반 1을 나올 때 35%가 앞턱에 부딪힘)" if t >= 34 else None
    build("s14", 40, 0, 111, 0.4, lambda m, k, t: "집기 + carry  [RL]", "CarryFix medium model_4600 · seed 42 env 40 · 0.4배속", hit, "s14_ceiling_lip_hit.mp4")
if w == "s16":
    build("s16", int(sys.argv[2]), 0, int(sys.argv[3]), 0.5, lambda m, k, t: "접근  [스크립트 IK]" if t < 50 else "집기  [RL]  model_8800", "pre-grasp(gear 위 10 cm)에서 RL 시작 · 0.5배속", lambda m, k, t: "RL이 다시 gear를 벽으로 밀어서 잡음" if t >= 55 else None, "s16_pregrasp_then_wallpush.mp4")
if w == "s20":
    ml = np.load(D + "raw/s20m_meta.npz", allow_pickle=True)
    se = ml["seated"]; okm = [int(ml["show"][k]) for k in range(len(ml["show"])) if se[:, k].any()]
    print("medium seated envs among shown:", okm, "seat steps", [int(np.argmax(se[:, k])) for k in range(len(ml["show"])) if se[:, k].any()])
    envm = okm[0]; km = list(ml["show"]).index(envm); tm = int(np.argmax(se[:, km])) + 40
    L1, f1 = V.read(D + "raw/s01b_env1.mp4"); L2, f2 = V.read(D + f"raw/s20m_env{envm}.mp4")
    S3, f3 = V.read(os.path.expanduser("~/shelf_retrieval/final_videos/small_carry/1_SUCCESS_pipeline_small_carryfix_model6500_envs45-15-41-9_seed42.mp4"))
    S3 = [V.crop(f, (0, 0, 640, 360)) for f in S3]
    a = V.resample(L1[:430], f1); b = V.resample(L2[:tm], f2); c = V.resample(S3, f3)
    out = V.panels([a, b, c], ["large  CarryFix3 model_8800", "medium  CarryFix model_4600", "small  CarryFix model_6500"], ["58.1%", "35.5%", "24.5%"], title_sz=24)
    out = [V.label(f, None, None, "집기+carry [RL] → bridge·삽입 [스크립트] → 개방 [규칙] · 대표 성공 장면 · small은 기존 영상(카메라 다름)") for f in out]
    V.write(V.hold(out), D + "s20_three_gears_success.mp4")
