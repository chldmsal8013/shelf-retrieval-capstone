"""List what differs between presentation_1207_v2.pptx and _v3.pptx (slide text incl. tables / notes) -> v3_changes.md. usage: python v3_changes.py"""
import re, subprocess, os, difflib
B = os.path.dirname(os.path.abspath(__file__)); S = "/home/choi/.claude/skills/synced/01d23c00-4681-4646-9485-3c3c78509fe1_9ebeab7e-3e20-4441-b68b-8fde746dec18/pptx/scripts/slide_text.py"
def sl(f):
    t = subprocess.run([f"{B}/pyenv/bin/python", S, f], capture_output=True, text=True).stdout; p = re.split(r"<!-- Slide number: (\d+) -->", t)
    return {int(p[i]): p[i + 1] for i in range(1, len(p), 2)}
a, b = sl(f"{B}/../presentation_1207_v2.pptx"), sl(f"{B}/../presentation_1207_v3.pptx")
num = re.compile(r"[+\-−]?\d[\d,]*(?:\.\d+)?\s?(?:%p|%|×|s\b)?")
L = ["# v2 → v3 changes (slide text, tables, notes)", ""]
for k in sorted(set(a) | set(b)):
    x, y = a.get(k, ""), b.get(k, "")
    if x == y: continue
    xs, ys = x.split("### Notes")[0], y.split("### Notes")[0]
    nx, ny = num.findall(xs), num.findall(ys)
    rm = [n for n in nx if n not in ny]; ad = [n for n in ny if n not in nx]
    body = [l for l in difflib.unified_diff(xs.splitlines(), ys.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    L += [f"## Slide {k}" + (" (notes only)" if xs == ys else ""), "", f"- numbers only in v2: {', '.join(rm) or '–'}", f"- numbers only in v3: {', '.join(ad) or '–'}", ""]
    L += ["```"] + [l[:220] for l in body[:30]] + ["```", ""] if body else []
open(f"{B}/v3_changes.md", "w").write("\n".join(L) + "\n"); print(f"{B}/v3_changes.md")
