"""The pictures of the notebook cards on the page "Quick start for students" (docs/getting-started/student-quickstart.md).

Run: python docs/pictures/notebook_tiles.py [folder with the notebooks]   (needs Pillow)
Each one is cut from a figure that is stored in a notebook; the folder is notebooks/ if none is given. The pictures of
this site come from copies of the notebooks that ran with figures of 240 dots per inch ("figure.dpi" in their first
code cell; the stored ones have 80). It writes docs/pictures/notebook_<number>.png, 480 x 270 pixels.
"""
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
NOTEBOOKS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "notebooks"

# number: (cell of the figure, left and top edge of the cut, its width and height), all as parts of the figure.
# A cut that is not 16 wide to 9 high gets white margins.
TILES = {
    "N01": (10, 0.0154, 0.0000, 0.4777, 1.0000),
    "N02": (7, 0.1403, 0.0439, 0.6616, 0.4538),
    "N03": (9, 0.2217, 0.0435, 0.3284, 0.1775),
    "N04": (12, 0.6499, 0.2955, 0.2238, 0.3885),
    "N05": (4, 0.0921, 0.4226, 0.7325, 0.4633),
    "N06": (8, 0.0979, 0.0433, 0.7536, 0.8046),
    "N07": (12, 0.2020, 0.1409, 0.3509, 0.6600)}

for number, (cell, left, top, width, height) in TILES.items():
    notebook = json.loads(next(NOTEBOOKS.glob(number + "_*.ipynb")).read_text(encoding="utf-8"))
    png = next(o["data"]["image/png"] for o in notebook["cells"][cell]["outputs"] if "image/png" in o.get("data", {}))
    figure = Image.open(io.BytesIO(base64.b64decode("".join(png)))).convert("RGB")
    w, h = figure.size
    cut = figure.crop((round(left * w), round(top * h), round((left + width) * w), round((top + height) * h)))
    scale = min(480 / cut.width, 270 / cut.height)
    cut = cut.resize((round(cut.width * scale), round(cut.height * scale)), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (480, 270), "white")
    tile.paste(cut, ((480 - cut.width) // 2, (270 - cut.height) // 2))
    tile.save(HERE / f"notebook_{number}.png", optimize=True)
    print(f"notebook_{number}.png", figure.size, cut.size)
