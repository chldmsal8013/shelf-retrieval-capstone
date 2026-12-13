"""12-03 all-RL large (model_8800 -> Reorient V3 -> model_5700), 5 seeds 42/7/123/1001/2002 (hybrid_ft/e2e/rlonly_s*.pt):
what happens after the Reorient hand-over (switch) when the gear is not seated. Markdown on stdout.
hover = timeout with the gear still held, never released, ending over the axle (end xy < 10 mm, tilt < 10 deg)."""
import os, torch
E = os.path.expanduser("~/shelf_retrieval/experiments/hybrid_ft/e2e"); SEEDS = (42, 7, 123, 1001, 2002)
D = [torch.load(f"{E}/rlonly_s{s}.pt", weights_only=False) for s in SEEDS]
c = lambda k: torch.cat([d[k] for d in D])
sw = c("t_ro") >= 0; se = c("seated").bool(); term = c("term"); rel = c("t_rel") >= 0; end = c("end"); H = c("t_hand") >= 0
F = sw & ~se; n = int(F.sum())
drop = F & (term == 2); relf = F & ~drop & rel; to = F & ~drop & ~rel
hov = to & (end[:, 1] < 10) & (end[:, 2] < 10); near = to & ~hov & (end[:, 1] < 30); far = to & ~hov & ~near
pc = lambda m: f"{int(m.sum())} ({100.0 * float(m.sum()) / max(n, 1):.1f} %)"
print(f"### All-RL large, after the Reorient hand-over: {int(sw.sum())} switched of {int(H.sum())} handed off; seated {int((sw & se).sum())}; failed {n}\n")
print("| failure after the switch | envs (% of failures) |\n|---|---|")
for lab, m in (("**hover: held over the axle until timeout (end xy < 10 mm, tilt < 10°)**", hov), ("held near the axle until timeout (10–30 mm)", near),
               ("held away from the axle until timeout (≥ 30 mm or tilted)", far), ("released, not seated", relf), ("dropped", drop)):
    print(f"| {lab} | {pc(m)} |")
t = c("t_ro").float()[sw] * 0.02
print(f"\nTime left after the switch (12 s episode): p10 / p50 / p90 {[round(float(x), 2) for x in torch.quantile(12 - t, torch.tensor([.1, .5, .9]))]} s; "
      f"seated envs: switch -> seat ... see pipe t_seat (hyb.pt)")
print(f"Hover end state: z p50 {float(end[hov, 0].median()):.3f} m, xy p50 {float(end[hov, 1].median()):.1f} mm, tilt p50 {float(end[hov, 2].median()):.1f}°" if hov.any() else "")
