"""Pictures of the Langmuir turbulence runs: vertical velocity with waves and without waves.

    python docs/langmuir/langmuir_movie.py waves.npz nowaves.npz langmuir_turbulence_w.png     # files of --slices or --frames
    python docs/langmuir/langmuir_movie.py waves.npz nowaves.npz langmuir_turbulence.gif       # files of --frames

Top: w at 2.5 m depth; bottom: w on a vertical plane along the wind and the waves (x)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

runs, out = [np.load(p) for p in sys.argv[1:3]], sys.argv[3]
series = [[np.atleast_3d(r[k]) if r[k].ndim == 3 else r[k][None] for k in ("w_plane", "w_section")] for r in runs]
time = runs[0]["time"] / 3600 if "time" in runs[0] else np.array([4.0])
limit = 3.0                                  # cm/s
fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.8), dpi=100, height_ratios=(2, 1.15), sharex=True, layout="constrained")
images = []
for col, (name, fields) in enumerate(zip(("with waves", "without waves"), series)):
    for ax, f, extent in zip(axes[:, col], fields, ((0, 128, 0, 128), (0, 128, -64, 0))):
        images.append((ax.imshow(100 * f[-1].T, origin="lower", extent=extent, vmin=-limit, vmax=limit,
                                 cmap=plt.get_cmap("RdBu_r", 12), interpolation="nearest"), f))
    axes[0, col].set_title(name)
    axes[1, col].set_xlabel("x (m)")
axes[0, 0].set_ylabel("y (m)"), axes[1, 0].set_ylabel("z (m)")
fig.colorbar(images[0][0], ax=axes, shrink=0.7, label="vertical velocity (cm/s)")
if out.endswith(".gif"):
    from PIL import Image
    title, frames = fig.suptitle(""), []
    for k in range(1 - len(time) % 2, len(time), 2):          # every second frame, the last one included
        title.set_text(f"t = {time[k]:.2f} h")
        for im, f in images:
            im.set_data(100 * f[k].T)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    palette = frames[-1].quantize(32)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=200, loop=0, optimize=True)
else:
    fig.suptitle(f"t = {time[-1]:.2f} h")
    fig.savefig(out, dpi=130)
