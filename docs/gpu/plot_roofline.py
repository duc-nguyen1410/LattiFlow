"""Figure for check (a): measured MLUPS against the bandwidth limit
(docs/gpu-guide.md §7.1).

    python docs/gpu/plot_roofline.py   # reads results/stream.csv, bench_*.csv -> docs/gpu/roofline.png

(a) GPU and (b) CPU (OMP_NUM_THREADS threads): MLUPS against the bytes moved per cell
update, 2 Q sizeof(real). The line is the limit MLUPS = B / bytes for the
measured copy bandwidth B (stream.csv, median). Open markers: double, filled:
single; one marker per grid size, the error bar the min-max of 3 runs.
(c) Fraction of the limit reached against the number of cells.
"""
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import HERE, read_csv  # noqa: E402

OI = {"D2Q9": "#E69F00", "D3Q19": "#0072B2", "D3Q27": "#009E73"}  # Okabe-Ito
plt.rcParams.update({"font.family": "serif", "font.size": 9, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True})

stream = read_csv("stream.csv")
bw = {sp: statistics.median(float(r["gbs"]) for r in stream if r["space"] == sp and r["kernel"] == "copy")
      for sp in {r["space"] for r in stream}}
gpu_bw = bw.get("Cuda")
cpu_bw = bw.get("OpenMP", bw.get("Serial"))

fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
for k, (dev, B) in enumerate((("gpu", gpu_bw), ("cpu", cpu_bw))):
    path = os.path.join(HERE, "results", f"bench_{dev}.csv")
    if not os.path.exists(path):
        continue
    rows = read_csv(f"bench_{dev}.csv")
    a = ax[k]
    xs = [60, 500]
    a.plot(xs, [B * 1e3 / x for x in xs], "k-", lw=1)
    a.text(75, B * 1e3 / 75 * 1.08, f"copy bandwidth {B:.0f} GB/s", fontsize=8)
    for r in rows:
        x, y = float(r["bytes_per_cell"]), float(r["mlups"])
        lo, hi = float(r["mlups_min"]), float(r["mlups_max"])
        if lo <= 0:  # a run whose last_mlups read 0 (negative clock interval, guide section 12)
            lo = y
        c = OI[r["lattice"]]
        fill = c if r["precision"] == "single" else "white"
        a.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=4, mfc=fill, mec=c, ecolor=c, lw=0.8)
        ax[2].plot(int(r["cells"]), y * x / 1e3 / B, "o" if dev == "gpu" else "s", ms=4, mfc=fill, mec=c)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks([72, 144, 152, 216, 304, 432])
    a.set_xticklabels(["72", "144", "", "216", "304", "432"])
    a.minorticks_off()
    a.set_xlabel("bytes per cell update")
    a.set_ylabel("MLUPS")
    label = "GPU (RTX 2000 Ada)" if dev == "gpu" else f"CPU, {rows[0]['threads']} OpenMP threads"
    a.set_title(f"({'ab'[k]}) {label}",
                loc="left", fontsize=9)
for lat, c in OI.items():
    ax[0].plot([], [], "o", mfc=c, mec=c, label=f"{lat} single")
    ax[0].plot([], [], "o", mfc="white", mec=c, label=f"{lat} double")
ax[0].legend(fontsize=7, frameon=False, loc="lower left")
ax[2].set_xscale("log")
ax[2].set_yscale("log")
ax[2].axhline(1, color="k", lw=0.8)
ax[2].set_xlabel("cells")
ax[2].set_ylabel("fraction of the bandwidth limit")
ax[2].set_title("(c) circles: GPU, squares: CPU", loc="left", fontsize=9)
fig.tight_layout()
out = os.path.join(HERE, "roofline.png")
fig.savefig(out, dpi=150)
print(f"wrote {os.path.relpath(out)}")
