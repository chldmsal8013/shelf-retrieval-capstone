# 12-07 (user: PPT videos without text): with NOTEXT=1 on the PYTHONPATH, PIL ImageDraw.text draws nothing, so the unchanged
# render / video scripts write the same frames without any text. The system sitecustomize still runs first.
import os, runpy
try: runpy.run_path("/usr/lib/python3.11/sitecustomize.py")
except Exception: pass
if os.environ.get("NOTEXT") == "1":
    from PIL import ImageDraw
    ImageDraw.ImageDraw.text = lambda self, *a, **k: None
