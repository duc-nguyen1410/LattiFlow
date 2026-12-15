"""Combine the frames of the animated examples into one animation for the readme.

    python examples/wake2d.py
    python examples/convection3d.py --case rbc
    python examples/convection3d.py --case fingers
    python examples/make_3d_animation.py      # -> docs/lattiflow3d.gif and .mp4

Top row: the 2D cylinder wake; bottom row: the two 3D convection cases. Each
panel is captioned with its grid, number of time steps and solver run time
(from build/media/<case>/meta.json). Needs Pillow and ffmpeg.
"""
import json
import pathlib
import subprocess
import tempfile

import matplotlib
from PIL import Image, ImageDraw, ImageFont

MEDIA = pathlib.Path("build/media")
W, CAP = 960, 58                                  # animation width, caption height
ROWS = [[("wake2d", W, 240)],                      # (case, panel width, image height)
        [("rbc3d", W // 2, 300), ("fingers3d", W // 2, 300)]]
font_path = pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
bold = ImageFont.truetype(str(font_path.with_name("DejaVuSans-Bold.ttf")), 15)
font = ImageFont.truetype(str(font_path), 13)

cases = [c for row in ROWS for c, _, _ in row]
meta = {c: json.loads((MEDIA / c / "meta.json").read_text()) for c in cases}
frames = {c: sorted((MEDIA / c).glob("frame_*.png")) for c in cases}
n = min(len(f) for f in frames.values())


def caption(m):
    g = " x ".join(map(str, m["grid"]))
    s = m["solver_seconds"]
    took = f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s"
    return (m["case"],
            f"{m['lattice']}, {g} = {m['cells'] / 1e6:.1f} M cells",
            f"{m['steps']:,} steps in {took} "
            f"({m['mlups']} MLUPS, {m['device'].upper()} {m['precision']})")


height = sum(CAP + max(h for _, _, h in row) for row in ROWS)
with tempfile.TemporaryDirectory() as tmp:
    for k in range(n):
        canvas = Image.new("RGB", (W, height), "white")
        draw = ImageDraw.Draw(canvas)
        y0 = 0
        for row in ROWS:
            x0 = 0
            for c, w, h in row:
                img = Image.open(frames[c][k]).convert("RGB")
                img.thumbnail((w, h))
                canvas.paste(img, (x0 + (w - img.width) // 2, y0 + CAP))
                for i, (t, f, col) in enumerate(zip(caption(meta[c]), (bold, font, font),
                                                    ("black", (60, 60, 60), (60, 60, 60)))):
                    draw.text((x0 + 10, y0 + 4 + 17 * i), t, fill=col, font=f)
                x0 += w
            y0 += CAP + max(h for _, _, h in row)
        canvas.save(f"{tmp}/f_{k:03d}.png")
    src = ["-framerate", "12", "-i", f"{tmp}/f_%03d.png"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "docs/lattiflow3d.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, "-vf",
                    "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                    "docs/lattiflow3d.gif"], check=True)
for f in ("docs/lattiflow3d.gif", "docs/lattiflow3d.mp4"):
    print(f"wrote {f} ({pathlib.Path(f).stat().st_size / 1e6:.1f} MB)")
