"""Make the clips of the window on the home page.

    python docs/home/clip.py body            # one step: runs scripts/body.py
    python docs/home/clip.py                 # every step
    python docs/home/clip.py body --draw     # draw again from the stored frames
    python docs/home/clip.py --check         # no run: what LattiFlow says about each script

A script runs exactly as it is printed on the page. Only its last line,
sim.run(time=...), is cut into short pieces, and a picture is kept after each.
What is drawn, its range and its colours stand in steps.toml, in the entry
"clip" of the step.

The frames are stored in build/home/<script>.npz (--frames: another folder).
Writes docs/_static/home/<script>.mp4 and <script>.webp, the still picture.
Needs LattiFlow, Matplotlib, Pillow and ffmpeg.
"""
import argparse
import pathlib
import re
import subprocess
import time
import warnings

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw

import steps

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "_static/home"
WIDTH, HEIGHT, FPS = 1280, 320, 15
BODY = (242, 166, 90)
COLOURS = {name: LinearSegmentedColormap.from_list(name, stops) for name, stops in {
    "heat": ["#0B2545", "#0E4A66", "#13A89E", "#8FD9C4", "#FFF4D9"],
    "salt": ["#0B2545", "#1B3F86", "#3B82F6", "#A9CBFF", "#F6FAFF"],
    "fluids": [(0, "#0B2545"), (.3, "#0E3458"), (.5, "#FFF4D9"), (.7, "#17A79C"), (1, "#13A89E")],
    "sea": ["#0B2545", "#0C3350", "#0E4A66", "#13808A", "#13A89E", "#8FD9C4", "#FFF4D9"],
    "vorticity": ["#8FD9C4", "#13A89E", "#0E4A66", "#0B2545", "#4F5E74", "#C9BFA6", "#FFF4D9"],
}.items()}


# ---- run -------------------------------------------------------------------------

def curl(u, h):
    return np.gradient(u[1], h, axis=0) - np.gradient(u[0], h, axis=1)


def field(sim, show):
    """The 2D field that a clip shows, on the finest grid."""
    if show == "phase":
        return sim.phase()
    if show.startswith("scalar"):
        return sim.scalar(int(show.split()[1]))
    if show.startswith("vertical velocity"):     # mean of three layers around the height given
        k = int(np.argmin(abs(sim.coordinates()[2] - float(show.split()[2]))))
        return sim.velocity()[2][:, :, k - 1:k + 2].mean(axis=2)
    if sim.levels == 1:
        return curl(sim.velocity(), sim.cell_size())
    # Refined grid: every level from its own velocities, coarse values interpolated.
    from scipy.ndimage import zoom
    level = sim.level_map()
    w = np.zeros(level.shape)
    for n in range(sim.levels):
        q = curl(sim.velocity(level=n), sim.cell_size(n))
        factor = 2 ** (sim.levels - 1 - n)
        if factor > 1:
            q = zoom(q, factor, order=1, mode="nearest", grid_mode=True)
        w[level == n] = q[level == n]
    return w


def path(motion, times, zero):
    """The integral over time of a prescribed velocity: a constant, a function or None."""
    t = np.linspace(0, times[-1], 20001)
    v = np.array([motion(s) if callable(motion) else zero if motion is None else motion for s in t], dtype=float)
    dt = np.diff(t).reshape((-1,) + (1,) * (v.ndim - 1))
    x = np.concatenate([np.zeros_like(v[:1]), np.cumsum((v[1:] + v[:-1]) / 2 * dt, axis=0)])
    return x[np.searchsorted(t, times).clip(0, len(t) - 1)]


def prepare(name):
    """Do all lines of a printed script but the last one: the simulation, its end time, its bodies."""
    import lattiflow as lf
    bodies, add = [], lf.Simulation.add_geometry

    def add_and_note(self, shape, **options):
        bodies.append((np.asarray(shape), options))
        return add(self, shape, **options)

    lf.Simulation.add_geometry = add_and_note
    *setup, last = (HERE / "scripts" / f"{name}.py").read_text(encoding="utf-8").rstrip().split("\n")
    end = float(re.fullmatch(r"sim\.run\(time=([\d.]+)\)", last).group(1))
    space = {}
    exec(compile("\n".join(setup), f"{name}.py", "exec"), space)
    lf.Simulation.add_geometry = add
    return space["sim"], end, bodies


def check(name):
    """Print the warnings that a reader of the page gets with this script; True if there are none."""
    import lattiflow as lf
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        sim, end, _ = prepare(name)
        report = lf.check(sim, steps=round(end / sim.units.dt))
    found = [str(n.message) for n in notices] + [f.message for f in report if f.level == "warning"]
    print(f"{name}: tau {sim.units.tau:.4f}, {len(found) or 'no'} warning{'s' * (len(found) != 1)}", flush=True)
    for text in found:
        print("    " + " ".join(text.split()))
    return not found


def record(name, step, file):
    """Run a printed script and store the frames of its last line."""
    (sim, end, bodies), clip = prepare(name), step["clip"]
    times = np.linspace(clip.get("start", 0.0), end, clip["frames"])
    began, frames, blocks = time.time(), [], []
    for t in times:
        if t > sim.time:
            sim.run(time=t - sim.time)
        frames.append(np.asarray(field(sim, clip["show"]), dtype=np.float32))
        blocks.append([(level, *corner, size) for level, corner, size in sim.blocks])
    frames = np.array(frames)
    x, y = sim.coordinates()[:2]
    h = x[1] - x[0], y[1] - y[0]
    extra = dict(box=[x[0] - h[0] / 2, x[-1] + h[0] / 2, y[0] - h[1] / 2, y[-1] + h[1] / 2], times=times)
    if bodies:
        shape, options = bodies[0]
        extra.update(body=shape, porous="porosity" in options, shift=path(options.get("velocity"), times, (0.0, 0.0)),
                     angle=path(options.get("angular_velocity"), times, 0.0))
    if clip.get("blocks"):                       # those of all frames in one list, and where each frame starts in it
        extra.update(blocks=np.concatenate(blocks), first=np.cumsum([0] + [len(b) for b in blocks]))
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, frames=frames.astype(np.float16), **extra)
    print(f"{name}: {sim}\n{name}: {sim.solver.time_step} steps, {time.time() - began:.0f} s with the pictures, "
          f"values {np.nanmin(frames):.3g} to {np.nanmax(frames):.3g}, not finite {np.count_nonzero(~np.isfinite(frames))}", flush=True)


# ---- draw ------------------------------------------------------------------------

def draw_body(image, outline, porous, to_pixels):
    """The body on top of the field, drawn three times larger and scaled down for smooth edges."""
    s = 3
    points = [(s * x, s * y) for x, y in map(to_pixels, outline)]
    top = Image.new("RGBA", (WIDTH * s, HEIGHT * s), (0, 0, 0, 0))
    pen = ImageDraw.Draw(top)
    if porous:                                   # grains inside a thin outline
        pen.polygon(points, fill=BODY + (90,))
        inside, grains = Image.new("L", top.size, 0), Image.new("L", top.size, 0)
        ImageDraw.Draw(inside).polygon(points, fill=255)
        dot, (left, low), (right, up) = ImageDraw.Draw(grains), np.min(points, axis=0), np.max(points, axis=0)
        for row, y in enumerate(np.arange(low, up + 20, 20)):
            for x in np.arange(left + 12 * (row % 2), right + 24, 24):
                dot.ellipse([x - 6.7, y - 6.7, x + 6.7, y + 6.7], fill=255)
        top.paste(BODY + (255,), (0, 0), Image.composite(grains, Image.new("L", top.size, 0), inside))
        pen.line(points + points[:1], fill=BODY + (255,), width=4)
    else:
        pen.polygon(points, fill=BODY + (255,))
    top = top.resize((WIDTH, HEIGHT), Image.LANCZOS)
    image.paste(top, (0, 0), top)


def pictures(step, file):
    """The frames as pictures."""
    z, clip = np.load(file), step["clip"]
    low, high = clip["range"]
    left, right, bottom, top = z["box"]
    colours = COLOURS[clip["colours"]]

    def to_pixels(p):
        return (p[0] - left) / (right - left) * WIDTH, (top - p[1]) / (top - bottom) * HEIGHT

    blocks, first = (z["blocks"], z["first"]) if "blocks" in z else ([], np.zeros(len(z["frames"]) + 1, int))
    for k, frame in enumerate(z["frames"].astype(np.float32)):
        values = np.clip((np.nan_to_num(frame.T[::-1], nan=low) - low) / (high - low), 0, 1)
        values = np.asarray(Image.fromarray(values.astype(np.float32)).resize((WIDTH, HEIGHT), Image.BICUBIC))
        image = Image.fromarray((colours(np.clip(values, 0, 1))[..., :3] * 255).astype(np.uint8))
        grid = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        pen = ImageDraw.Draw(grid)
        for level, x, y, size in blocks[first[k]:first[k + 1]]:              # thin lines around the blocks of a refined grid
            (a, b), (c, d) = to_pixels((x, y + size)), to_pixels((x + size, y))
            pen.rectangle([a, b, c, d], outline=(255, 255, 255, 34 + clip["blocks"] * int(level)))
        image.paste(grid, (0, 0), grid)
        if "body" in z:
            c, s = np.cos(z["angle"][k]), np.sin(z["angle"][k])
            draw_body(image, z["body"] @ np.array([[c, s], [-s, c]]) + z["shift"][k], bool(z["porous"]), to_pixels)
        yield image


def write_video(images, file, fps, quality):
    """Write pictures as an H.264 clip that every browser plays; quality: 0 (best) to 51."""
    images, part = list(images), file.with_suffix(".part.mp4")           # renamed when it is complete
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % images[0].size,
         "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryslow", "-crf", str(quality), "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)
    for image in images:
        ffmpeg.stdin.write(image.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")
    part.replace(file)
    return images


def draw(name, step, file):
    OUT.mkdir(parents=True, exist_ok=True)
    clip = step["clip"]
    images = write_video(pictures(step, file), OUT / f"{name}.mp4", FPS, clip.get("quality", 29))
    images[round(0.8 * (len(images) - 1))].save(OUT / f"{name}.webp", quality=72, method=6)
    print(f"{name}: {len(images)} pictures, clip {(OUT / f'{name}.mp4').stat().st_size / 1000:.0f} kB, "
          f"still picture {(OUT / f'{name}.webp').stat().st_size / 1000:.0f} kB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help="names of scripts (default: all)")
    p.add_argument("--draw", action="store_true", help="do not run, draw the stored frames")
    p.add_argument("--check", action="store_true", help="do not run, print the warnings of LattiFlow about each script")
    p.add_argument("--frames", type=pathlib.Path, default=HERE.parents[1] / "build/home", help="folder of the frames")
    args = p.parse_args()
    table = {step["script"]: step for tab in steps.read() for step in tab["step"]}
    if not args.names:                           # those that the page shows
        args.names = [step["script"] for tab in steps.tabs() for step in tab["step"]]
    if args.check:
        raise SystemExit(not all([check(name) for name in args.names]))
    for name in args.names:
        if not args.draw:
            record(name, table[name], args.frames / f"{name}.npz")
        draw(name, table[name], args.frames / f"{name}.npz")
