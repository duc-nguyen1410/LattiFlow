"""Figure 4 of the multiphase guide (§6.4): the two cases of the rising-bubble benchmark.

    python plot_bubble.py                     # -> rising_bubble.png, prints the benchmark quantities

It reads bubble_case<1|2>_D<cells>.csv of this folder, the build/rising_bubble.csv of these runs
(about 10 s and 10 min each on a laptop GPU):

    python ../../examples/rising_bubble.py --case 1 --cells 64  --device gpu    # and --case 2
    python ../../examples/rising_bubble.py --case 1 --cells 256 --device gpu    # and --case 2

Reference values: Hysing et al. (2009), finest grids of the three codes in the authors' report
(MOX-Report No. 23/2008, Tables XII and XVI).
"""
import numpy as np
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for case, colour, marker in ((1, "#0072B2", "o"), (2, "#D55E00", "s")):
    for cells, line in ((64, "--"), (256, "-")):
        t, y_c, v_c = np.loadtxt(f"bubble_case{case}_D{cells}.csv", delimiter=",", skiprows=1).T[:3]
        i = np.argmax(v_c * (t < 1.3))
        print(f"case {case}, D = {cells:3d}: V_c,max = {v_c[i]:.4f} at t = {t[i]:.3f}, y_c(3) = {y_c[-1]:.4f}")
        ax[0].plot(t, y_c, line, color=colour, label=f"case {case}, D = {cells} cells")
        ax[1].plot(t, v_c, line, color=colour)
    height = {1: (1.0808, 0.0009), 2: (1.1315, 0.0066)}[case]          # middle and half width of the range
    peaks = {1: [(0.9263, 0.2419, 0.005, 0.0002)],                     # time, velocity, half widths
             2: [(0.7307, 0.2513, 0.0026, 0.0011), (2.0275, 0.24165, 0.0431, 0.0024)]}[case]
    style = dict(fmt="k" + marker, mfc="none", ms=6, capsize=3)
    ax[0].errorbar([3], height[0], yerr=height[1], label=f"Hysing et al., case {case}", **style)
    for time, speed, dt, dv in peaks:
        ax[1].errorbar(time, speed, xerr=dt, yerr=dv, **style)
ax[0].set(xlabel="t", ylabel="height of the centre of mass $y_c$")
ax[0].set_title("(a) height", fontsize=10)
ax[1].set(xlabel="t", ylabel="rise velocity $V_c$")
ax[1].set_title("(b) rise velocity", fontsize=10)
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("rising_bubble.png", dpi=150)
print("wrote rising_bubble.png")
