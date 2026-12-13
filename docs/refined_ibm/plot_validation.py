"""Figure of the refined-grid IBM validation from the CSVs in this folder.

    python docs/refined_ibm/plot_validation.py     # needs numpy and matplotlib

(a) lift and drag coefficients of the Re 100 cylinder (re100_D40.csv),
refined vs uniform; (b) in-line force coefficient of the oscillating cylinder
(oscillating.csv). Writes validation.png next to this script.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

here = Path(__file__).parent
re100 = np.genfromtxt(here / "re100_D40.csv", delimiter=",", names=True)
osc = np.genfromtxt(here / "oscillating.csv", delimiter=",", names=True)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
t = re100["t"]
k = t > t[-1] - 3000                       # last 3000 level-0 steps
for name, style in (("uniform", "-"), ("refined", "--")):
    ax[0].plot(t[k], re100[f"cl_{name}"][k], style, label=f"$C_L$, {name}")
    ax[0].plot(t[k], re100[f"cd_{name}"][k], style, label=f"$C_D$, {name}")
ax[0].set_xlabel("level-0 time steps")
ax[0].set_title("(a) cylinder, Re = 100, D = 40 fine cells", loc="left", fontsize=10)
ax[0].legend(fontsize=8, ncol=2)

k = osc["t_over_T"] > osc["t_over_T"][-1] - 2
ax[1].plot(osc["t_over_T"][k], osc["cx_uniform"][k], "-", label="uniform")
ax[1].plot(osc["t_over_T"][k], osc["cx_refined"][k], "--", label="refined (body on level 1)")
ax[1].plot(osc["t_over_T"][k], osc["x_over_D"][k], ":", color="grey", label="$x_c / D$")
ax[1].set_xlabel("$t / T$")
ax[1].set_ylabel("$C_x$")
ax[1].set_title("(b) oscillating cylinder, Re = 100, KC = 5", loc="left", fontsize=10)
ax[1].legend(fontsize=8)
fig.savefig(here / "validation.png", dpi=130)
print("wrote", here / "validation.png")
