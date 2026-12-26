"""Make the two clips with a slider on the home page, and their charts.

    python docs/home/sliders.py wake            # vorticity behind a cylinder, Re 40 to 95
    python docs/home/sliders.py shape           # a body whose drag falls step by step
    python docs/home/sliders.py wake --draw     # draw again from the stored fields

wake reads the steady and the periodic states that docs/ecs/cylinder_branches.py
stores in runs/ecs_branches/D20 (hours on a GPU; --states: another folder) and
runs each of them for one period. shape runs examples/adjoint_shape.py.

The fields are stored in build/home/<name>.npz (--frames: another folder). Writes
docs/_static/home/<name>.mp4 and .webp, sliders/<name>.svg (the chart) and
sliders/<name>.json (where each state stands in the clip and on the chart).
Needs LattiFlow, SciPy, Matplotlib, Pillow and ffmpeg.
"""
import argparse
import json
import os
import pathlib
import runpy
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from clip import BODY, COLOURS, HERE, OUT, curl, write_video

ROOT = HERE.parents[1]
WIDTH, HEIGHT, FPS = 1120, 560, 24
# The chart, in pixels. The middle of the slider's thumb moves from LEFT to RIGHT.
CHART, LEFT, RIGHT, TOP, BOTTOM = (300, 158), 9, 291, 30, 128


# ---- the wake --------------------------------------------------------------------

STEADY, SWINGING = (40, 44), (48, 50, 53, 56, 60, 65, 70, 75, 80, 85, 90, 95)
CRITICAL = 45.74                                 # docs/ecs-guide.md, section 4.8
PICTURES = 48                                    # stored over one period


def wake_fields(states, D, file):
    """Vorticity from 1.5 D before to 10.5 D behind the cylinder, over one period."""
    sys.path.insert(0, str(ROOT / "docs/ecs"))
    import cylinder_branches as branches
    from lattiflow import ecs
    store = {}
    for re in STEADY + SWINGING:
        kind = "eq" if re in STEADY else "po"
        point = states / branches.tag(kind, re)
        if not point.with_name(point.name + ".npy").exists():
            print(f"Re {re}: no stored state, left out")
            continue
        s, probe = branches.cylinder(D, re)
        ecs.FlowMap(s).set_state(np.load(f"{point}.npy"))
        x, y = round(13 * D), round(21.5 * D)    # the cylinder stands at 14.5 D, 24.5 D
        window = slice(x, x + 12 * D), slice(y, y + 6 * D)
        period = json.loads(pathlib.Path(f"{point}.json").read_text())["period_steps"] if kind == "po" else 1
        pictures, side, done = [], [], 0
        for step in [round(k * period / PICTURES) for k in range(PICTURES)] if kind == "po" else [1]:
            if step > done:
                s.run(step - done)
                done = step
            u = s.velocity()
            pictures.append(curl(u, 1 / D)[window] / branches.U)
            side.append(u[1][probe] / branches.U)
        # Every orbit starts where the flow behind the cylinder moves upwards fastest.
        first = round(-np.angle(np.fft.rfft(side)[min(1, len(side) // 2)]) / (2 * np.pi) * len(side)) % len(side)
        store[f"field{re}"] = np.roll(np.array(pictures, dtype=np.float16), -first, axis=0)
        store[f"value{re}"] = np.array([period * branches.U / D, np.ptp(side) / 2])
        print(f"Re {re}: period {store[f'value{re}'][0]:.3f} D/U, side-to-side speed {store[f'value{re}'][1]:.4f} U", flush=True)
    np.savez_compressed(file, **store)


def wake(file):
    """Clip: one period of every state, the Reynolds number rises. Chart: the side-to-side speed."""
    from scipy.interpolate import PchipInterpolator
    z = np.load(file)
    numbers = [re for re in STEADY + SWINGING if f"field{re}" in z]
    disc = body_layer([(WIDTH * (1.5 + 0.5 * np.cos(t)) / 12, HEIGHT * (3 + 0.5 * np.sin(t)) / 6)
                       for t in np.linspace(0, 2 * np.pi, 200)])

    def draw(field):
        image = picture((field.astype(np.float32) + 3) / 6, "vorticity")
        image.paste(disc, (0, 0), disc)
        return image

    images, times, speeds, last = [], [], [], None
    for re in numbers:
        fields, (period, speed) = z[f"field{re}"].astype(np.float32), z[f"value{re}"]
        n = 18 if re in STEADY else round(period / 7 * FPS)            # 7 D/U in a second
        at = np.arange(n) / n * len(fields)                            # n pictures of one period, between the stored ones
        loop = [(1 - a % 1) * fields[int(a)] + a % 1 * fields[(int(a) + 1) % len(fields)] for a in at]
        for i in range(8 if last else 0):                              # short passage from the state before
            w = (i + 1) / 9
            images.append(draw(w * loop[(i - 8) % n] + (1 - w) * last[i % len(last)]))
        times.append((len(images) / FPS, (len(images) + n) / FPS))
        speeds.append(speed if re in SWINGING else 0.0)
        images += [draw(f) for f in loop]
        last = loop
    images += images[-len(last):]                                      # the last state twice
    write(images, "wake", still=-20, quality=30)

    low, high, top = numbers[0], numbers[-1], 0.65
    x = lambda re: LEFT + (np.asarray(re) - low) / (high - low) * (RIGHT - LEFT)
    y = lambda speed: BOTTOM - np.asarray(speed) / top * (BOTTOM - TOP)
    # the square of the speed grows evenly at first, so the curve is drawn through the squares
    known = [CRITICAL] + [re for re in numbers if re in SWINGING], [0] + [s for s in speeds if s]
    fine = np.concatenate([CRITICAL + (known[0][1] - CRITICAL) * np.linspace(0, 1, 14)[:-1] ** 2, np.linspace(known[0][1], high, 60)])
    curve = np.sqrt(PchipInterpolator(known[0], np.square(known[1]))(fine))
    chart = [line("lf-curve", [LEFT, x(CRITICAL)], [BOTTOM, BOTTOM]), line("lf-curve", x(fine), y(curve)),
             line("lf-dash", [x(CRITICAL), RIGHT], [BOTTOM, BOTTOM]), *dots(x(known[0][1:]), y(known[1][1:])),
             text(x(66), y(0.33), "swinging, stable"), text(RIGHT, BOTTOM - 8, "steady, unstable", "end"),
             text(RIGHT, 14, "side-to-side speed", "end")]
    states = [(a, b, re, float(x(re)), float(y(s)), f"Re = {re}") for (a, b), re, s in zip(times, numbers, speeds)]
    save("wake", chart, states, clip="Vorticity behind a cylinder at rising Reynolds number", slider="Reynolds number",
         axis=[str(low), "Reynolds number", str(high)],
         label=f"Side-to-side speed behind the cylinder against the Reynolds number: zero up to {CRITICAL}, "
               f"then rising to {speeds[-1]:.2f} of the stream speed at {high}.")


# ---- the shape -------------------------------------------------------------------

def shape_fields(device, file):
    """Run the example and keep what it stores for its animation: outline, drag and speed after each step."""
    here, options = os.getcwd(), ["--cells", "96", "--iterations", "12", "--device", device]
    sys.path.insert(0, str(ROOT / "examples"))
    sys.argv = ["adjoint_shape.py"] + options
    with tempfile.TemporaryDirectory() as folder:                      # the example saves its picture there
        os.chdir(folder)
        run = runpy.run_path(str(ROOT / "examples/adjoint_shape.py"), run_name="__main__")
        os.chdir(here)
    origin, cells = np.array(run["sim"].origin[:2]), run["sim"].shape[1]
    _, outlines, drags, speeds = zip(*run["frames"])
    np.savez_compressed(file, outline=[(np.array(c[:2]) - origin[:, None]) / cells for c in outlines], drag=drags,
                        speed=np.array(speeds, dtype=np.float16)[:, :, :2 * cells])


def shape(file):
    """Clip: the body from step to step. Chart: its drag in percent of that of the circle."""
    z = np.load(file)
    outline, speed = z["outline"], z["speed"].astype(np.float32)
    drag = 100 * z["drag"] / z["drag"][0]
    small = [False] + [abs(b - a) < 0.2 for a, b in zip(drag, drag[1:])]                     # these steps pass quickly
    circle = body_layer(None, HEIGHT * outline[0].T)

    def draw(a, b, w):
        """The state between the steps a and b."""
        image = picture(((1 - w) * speed[a] + w * speed[b]).T / speed[0].max(), "heat")
        for layer in (body_layer(HEIGHT * ((1 - w) * outline[a] + w * outline[b]).T), circle):
            image.paste(layer, (0, 0), layer)
        return image

    images, times = [], []
    for k in range(len(drag)):
        n = 4 if small[k] else 12
        images += [draw(k - 1, k, (i + 1) / (n + 1)) for i in range(n if k else 0)]
        hold = 18 if k == 0 else 60 if k == len(drag) - 1 else 2 if small[k] else 8
        times.append((len(images) / FPS, (len(images) + hold) / FPS))
        images += [draw(k, k, 0)] * hold
    write(images, "shape", still=-1, quality=28)

    last, low = len(drag) - 1, 100 - 1.25 * (100 - drag.min())
    x = LEFT + np.arange(last + 1) / last * (RIGHT - LEFT)
    y = BOTTOM - (drag - low) / (100 - low) * (BOTTOM - TOP)
    chart = [line("lf-dash", [LEFT, RIGHT], [TOP, TOP]), line("lf-curve", x, y), *dots(x, y),
             text(RIGHT, TOP + 15, "circle of the same area", "end"), text(RIGHT, 14, "drag", "end")]
    states = [(a, b, k, float(x[k]), float(y[k]), f"{drag[k]:.0f} % of the drag") for k, (a, b) in enumerate(times)]
    save("shape", chart, states, clip="Speed of the flow around a body that changes its shape step by step",
         slider="Step of the optimization", axis=["start", "step of the optimization", str(last)],
         label=f"Drag of the body against the step of the optimization: from 100 to {drag[-1]:.0f} percent of the drag "
               "of a circle of the same area.")


# ---- drawing ---------------------------------------------------------------------

def picture(values, colours):
    """A field, values from 0 to 1, as a picture."""
    small = Image.fromarray(np.clip(values.T[::-1], 0, 1).astype(np.float32))
    large = np.clip(np.asarray(small.resize((WIDTH, HEIGHT), Image.BICUBIC)), 0, 1)
    return Image.fromarray((COLOURS[colours](large)[..., :3] * 255).astype(np.uint8))


def body_layer(points, dashes=None):
    """A filled outline, or a dashed one, in pixels from the lower left; drawn three times larger for smooth edges."""
    s = 3
    layer = Image.new("RGBA", (WIDTH * s, HEIGHT * s), (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    place = lambda p: [(s * x, s * (HEIGHT - y)) for x, y in p]
    if dashes is None:
        pen.polygon(place(points), fill=BODY + (255,))
    else:
        ring = place(dashes)
        for i in range(0, len(ring), 14):
            pen.line(ring[i:i + 7], fill=(255, 255, 255, 150), width=6)
    return layer.resize((WIDTH, HEIGHT), Image.LANCZOS)


def write(images, name, still, quality):
    OUT.mkdir(parents=True, exist_ok=True)
    write_video(images, OUT / f"{name}.mp4", FPS, quality)
    images[still].save(OUT / f"{name}.webp", quality=72, method=6)
    print(f"{name}: {len(images) / FPS:.1f} s, clip {(OUT / f'{name}.mp4').stat().st_size / 1000:.0f} kB, "
          f"still picture {(OUT / f'{name}.webp').stat().st_size / 1000:.0f} kB")


def line(kind, x, y):
    return f'<path class="{kind}" d="M' + "L".join(f"{a:.1f} {b:.1f}" for a, b in zip(x, y)) + '"/>'


def dots(x, y):
    return [f'<circle class="lf-point" r="2.4" cx="{a:.1f}" cy="{b:.1f}"/>' for a, b in zip(x, y)]


def text(x, y, words, anchor="start"):
    return f'<text x="{x:.0f}" y="{y:.0f}" text-anchor="{anchor}">{words}</text>'


def save(name, chart, states, clip, slider, axis, label):
    """The chart, and the table of the states for home.js: start and end in the clip (s), value of the slider, place on the chart, text."""
    folder = HERE / "sliders"
    folder.mkdir(exist_ok=True)
    head = f'<svg width="{CHART[0]}" height="{CHART[1]}" viewBox="0 0 {CHART[0]} {CHART[1]}" role="img" aria-label="{label}">'
    (folder / f"{name}.svg").write_text("\n".join([head, *chart, "</svg>"]) + "\n", encoding="utf-8", newline="\n")
    rows = ",\n  ".join(json.dumps([round(a, 4), round(b, 4), v, round(x, 1), round(y, 1), t]) for a, b, v, x, y, t in states)
    settings = json.dumps(dict(clip=clip, name=slider, min=states[0][2], max=states[-1][2], axis=axis))[1:-1]
    (folder / f"{name}.json").write_text(f'{{{settings},\n "states": [\n  {rows}]}}\n', encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("name", choices=("wake", "shape"))
    p.add_argument("--draw", action="store_true", help="do not run, draw the stored fields")
    p.add_argument("--device", default="auto")
    p.add_argument("--states", type=pathlib.Path, default=ROOT / "runs/ecs_branches/D20", help="folder of cylinder_branches.py")
    p.add_argument("--diameter", type=int, default=20, help="cells across the cylinder in these states")
    p.add_argument("--frames", type=pathlib.Path, default=ROOT / "build/home", help="folder of the fields")
    args = p.parse_args()
    args.frames.mkdir(parents=True, exist_ok=True)
    stored = args.frames / f"{args.name}.npz"
    if not args.draw and args.name == "wake":
        wake_fields(args.states, args.diameter, stored)
    elif not args.draw:
        shape_fields(args.device, stored)
    (wake if args.name == "wake" else shape)(stored)
