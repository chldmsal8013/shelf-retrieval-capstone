"""s11: large grasp close-up (model_4123, seed 42, env 0 tile of grasp_closeup_large_model4123_seed42.mp4) at 0.25x + still at contact (frame 9)."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__)); import vtool as V
fr, fps = V.read(os.path.expanduser("~/shelf_retrieval/final_videos/large_carry_diag/grasp_closeup_large_model4123_seed42.mp4"))
C = (60, 62, 593, 362)  # env 0 tile, below the old text overlay, 16:9
tile = [V.crop(f, C) for f in fr]
out = []
for i, f in enumerate(V.resample(tile, fps, speed=0.25)):
    src = min(int(i / 30 * 0.25 * fps), len(fr) - 1)
    bottom = "손가락이 gear 테두리를 침 → gear가 넘어감" if 9 <= src <= 30 else None
    out.append(V.label(V.fit(f), "집기 [RL]", "model_4123 · large gear · 0.25배속", bottom))
V.write(V.hold(out), os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/s11_grasp_sideswipe_slowmo.mp4"))
im = V.label(V.fit(tile[9]), "집기 [RL]", "model_4123 · 첫 접촉 순간 (step 9)", "손가락 반쯤 닫힌 채 옆으로 쓸며 gear 테두리를 침")
V.still(os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/s11_grasp_contact_still.png"), im)
