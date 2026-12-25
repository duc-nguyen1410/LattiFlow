"""Plot docs/performance.csv (written by scripts/bench_gpu_vs_cpu.sh) to
docs/performance.png: MLUPS against grid size, GPU vs CPU, double vs single.

    python scripts/plot_performance.py
"""
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
rows = [r for r in csv.DictReader(open(DOCS / "performance.csv")) if r["kernel"] == "periodic"
        and (r["device"] == "gpu" or r["threads"] != "-")]
cpu_threads = max((r for r in rows if r["device"] == "cpu" and r["size"] == "1024"
                   and r["lattice"] == "D2Q9" and r["precision"] == "double"),
                  key=lambda r: float(r["mlups"]))["threads"]
rows = [r for r in rows if r["device"] == "gpu" or r["threads"] == cpu_threads]
best = {}  # the thread scan and the sweep both measure D2Q9 1024 on the CPU: keep the faster
for r in rows:
    k = (r["lattice"], r["cells"], r["precision"], r["device"])
    if k not in best or float(r["mlups"]) > float(best[k]["mlups"]):
        best[k] = r
rows = list(best.values())

style = {  # Okabe-Ito colours: device; line style: precision
    ("gpu", "single"): dict(color="#009E73", ls="-", marker="o"),
    ("gpu", "double"): dict(color="#009E73", ls="--", marker="o", mfc="none"),
    ("cpu", "single"): dict(color="#D55E00", ls="-", marker="s"),
    ("cpu", "double"): dict(color="#D55E00", ls="--", marker="s", mfc="none"),
}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, lat in zip(axes, ["D2Q9", "D3Q19", "D3Q27"]):
    for (dev, prec), st in style.items():
        pts = sorted((int(r["cells"]), float(r["mlups"])) for r in rows
                     if r["lattice"] == lat and r["device"] == dev and r["precision"] == prec)
        if pts:
            ax.plot(*zip(*pts), label=f"{dev.upper()} {prec}", **st)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(lat)
    ax.set_xlabel("grid cells")
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("MLUPS")
axes[0].legend(fontsize=9)
fig.suptitle(f"LattiFlow speed: RTX 2000 Ada GPU vs i9-14900 CPU ({cpu_threads} threads), periodic flow",
             fontsize=11)
fig.tight_layout()
fig.savefig(DOCS / "performance.png", dpi=150)
print(f"wrote {DOCS / 'performance.png'}")
