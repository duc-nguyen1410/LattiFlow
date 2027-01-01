"""The pictures of the cards on the page "Models at a glance" (docs/user-guide/features.md).

Run: python docs/pictures/model_tiles.py (needs Pillow). Each one is cut from a figure or a film of this site, so no
case is computed here. It writes docs/pictures/model_<name>.png, 480 x 270 pixels.
"""
from pathlib import Path

from PIL import Image

DOCS = Path(__file__).resolve().parents[1]

# name: (file, frame of a film, left and top edge of the cut, its height); the cut is 16 wide to 9 high
TILES = {
    "flow": ("_static/home/ocean_waves.webp", 0, 300, 0, 320),
    "scalars": ("_static/home/convection_buoyancy.webp", 0, 640, 0, 320),
    "ice": ("melting_ice.gif", 42, 26, 0, 240),
    "two_phase": ("_static/home/two_fluids.webp", 0, 350, 0, 320),
    "porous": ("_static/home/body_porous.webp", 0, 150, 0, 320),
    "bodies": ("_static/home/body_turning.webp", 0, 110, 0, 320),
    "particles": ("dye_in_convection.gif", 42, 26, 0, 240),
    "own_term": ("heart_waves.png", 0, 72, 120, 200),
    "refined": ("_static/home/body_follow.webp", 0, 150, 0, 320),
    "adjoint": ("_static/home/shape.webp", 0, 62, 0, 560),
    "steady": ("ecs_cylinder_mode.png", 0, 196, 408, 262),
    "equations": ("user-guide/equations_map.png", 0, 560, 40, 540)}

for name, (file, frame, left, top, height) in TILES.items():
    picture = Image.open(DOCS / file)
    picture.seek(frame)
    cut = picture.convert("RGB").crop((left, top, left + round(height * 16 / 9), top + height))
    cut.resize((480, 270), Image.Resampling.LANCZOS).save(DOCS / f"pictures/model_{name}.png", optimize=True)
    print(f"model_{name}.png")
