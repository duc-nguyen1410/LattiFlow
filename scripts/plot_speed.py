"""Charts and tables of the page docs/resources/performance.md from docs/speed.csv.

    python scripts/plot_speed.py      # writes docs/resources/speed_gpu.html and speed_cpu.html, prints the tables

docs/speed.csv holds the lines written by scripts/speed.py. The label of a line is the name of the version on the page.
A new version: add its lines to the file and its name to VERSIONS, run this script, copy the tables into the page.
"""
import csv
import html
import pathlib
import statistics as st
import sys

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
REPO = "https://github.com/duc-nguyen1410/LattiFlow"
VERSIONS = {"0.4.0": "tree/v0.4.0", "3b019a7": "commit/3b019a7", "2d09894": "commit/2d09894", "0.5.0": "tree/v0.5.0"}
CASES = {"flow_2d": ("2D flow", "periodic box", "2048 × 1024", "1024 × 512"),
         "flow_3d": ("3D flow", "periodic box", "192³", "96³"),
         "body_2d": ("Body", "channel with a cylinder", "2050 × 1024", "1026 × 512"),
         "convection_3d": ("Convection", "3D layer heated from below", "160 × 160 × 162", "80 × 80 × 82"),
         "refined_3d": ("Refined grid", "3D box, finer in the middle", "96³ and one finer level", "96³ and one finer level"),
         "reaction_2d": ("Formula", "2D box with a reacting scalar", "2048 × 1024", "1024 × 512")}


def ends(v):
    """Slowest and fastest round, of five or more without the first and the last one: another program can disturb a round."""
    v = sorted(v)[1:-1] if len(v) >= 5 else v
    return min(v), max(v)


def chart(case, runs, cells, shown):
    """One chart: the median speed of each version, with the range of its rounds."""
    top = max(ends(v)[1] for v in runs.values()) * 1.15
    step = next(s for s in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000) if top / s <= 5)
    W, H, L, B, T = 330, 200, 44, 26, 8
    x = {name: L + 35 + i * (W - L - 70) / (len(shown) - 1) for i, name in enumerate(shown)}
    y = lambda v: T + (H - T - B) * (1 - v / top)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{CASES[case][0]}: speed of each version">']
    for k in range(int(top / step) + 1):
        o.append(f'<line class="grid" x1="{L}" x2="{W - 4}" y1="{y(k * step):.1f}" y2="{y(k * step):.1f}"/>'
                 f'<text x="{L - 6}" y="{y(k * step) + 4:.1f}" text-anchor="end">{k * step}</text>')
    for name in shown:
        o.append(f'<a href="{REPO}/{VERSIONS[name]}"><text class="link" x="{x[name]:.0f}" y="{H - 8}" text-anchor="middle">{name}</text></a>')
    pts = [(name, st.median(runs[name]), ends(runs[name])) for name in shown if name in runs]
    o.append('<polyline points="' + " ".join(f"{x[n]:.0f},{y(m):.1f}" for n, m, _ in pts) + '"/>')
    for n, m, (slow, fast) in pts:
        tip = (f"{CASES[case][0]}, double precision|{n}: {m:.0f} million cells per second|"
               f"{cells / m / 1e3:.2f} ms per step|{len(runs[n])} rounds: {slow:.0f} to {fast:.0f}")
        o.append(f'<line class="range" x1="{x[n]:.0f}" x2="{x[n]:.0f}" y1="{y(slow):.1f}" y2="{y(fast):.1f}"/>'
                 f'<circle cx="{x[n]:.0f}" cy="{y(m):.1f}" r="4.5"/>'
                 f'<rect class="hit" tabindex="0" x="{x[n] - 35:.0f}" y="{y(m) - 13:.1f}" width="70" height="26" data-tip="{html.escape(tip)}"/>')
    if "0.4.0" not in runs:
        o.append(f'<text x="{x["0.4.0"]:.0f}" y="{y(0) - 8:.1f}" text-anchor="middle">not in 0.4.0</text>')
    return "".join(o) + "</svg>"


def change(runs):
    """Speed of the newest version against 0.4.0."""
    if "0.4.0" not in runs:
        return "–"
    c = round(100 * (st.median(runs[[v for v in VERSIONS if v in runs][-1]]) / st.median(runs["0.4.0"]) - 1))
    return f"{c:+d} %".replace("-", "−") if c else "0 %"


data, cells = {}, {}
with open(DOCS / "speed.csv", newline="", encoding="utf-8") as file:
    for r in csv.DictReader(file):
        kind = "gpu" if "NVIDIA" in r["machine"] else "cpu"
        cells[kind, r["case"]] = int(r["cells"])
        speed = int(r["cells"]) / float(r["ms_per_step"]) / 1e3      # million cells per second
        data.setdefault((kind, r["case"], r["precision"]), {}).setdefault(r["label"], []).append(speed)

sys.stdout.reconfigure(encoding="utf-8")   # the tables have a dash and a multiplication sign: also into a file on Windows
for kind, grid in (("gpu", 2), ("cpu", 3)):
    shown = [v for v in VERSIONS if any(v in runs for (k, _, _), runs in data.items() if k == kind)]
    cards = "".join(f"<div><b>{c[0]}</b><small>{c[1]}, {c[grid]}</small>{chart(k, data[kind, k, 'double'], cells[kind, k], shown)}</div>\n"
                    for k, c in CASES.items())
    (DOCS / f"resources/speed_{kind}.html").write_text(f'<div class="lf-speed">\n{cards}</div>\n', encoding="utf-8", newline="\n")
    print(f"\n{kind}\n\n| Case | Precision | " + " | ".join(shown) + " | Change since 0.4.0 | Time per step |\n"
          "|---|---|" + "---:|" * (len(shown) + 2))
    for k, c in CASES.items():
        for precision in ("double", "single"):
            runs = data[kind, k, precision]
            newest = st.median(runs[[v for v in shown if v in runs][-1]])
            print(f"| {c[0]} | {precision} | " + " | ".join(f"{st.median(runs[v]):.0f}" if v in runs else "–" for v in shown)
                  + f" | {change(runs)} | {cells[kind, k] / newest / 1e3:.2f} ms |")
