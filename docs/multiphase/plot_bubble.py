"""Figure of the rising-bubble runs of rising_bubble.py (guide §6.4).

    python rising_bubble.py 1 128 4000        # case 1, D = 64 cells   -> bubble_case1_N128_T4000_bgk_full_r10.csv
    python rising_bubble.py 1 200 8000        # case 1, D = 100 cells  -> bubble_case1_N200_T8000_bgk_full_r10.csv
    python rising_bubble.py 2 200 16000 auto bgk reduced 1 5   # case 2 (ratio 1000), D = 100, W = 5
    python plot_bubble.py                     # -> rising_bubble.png, prints the benchmark quantities

Reference values of Hysing et al. (2009), as quoted in rising_bubble.py:
case 1 Vc,max = 0.2417 at t = 0.921, yc(3) = 1.0813; case 2 Vc,max1 =
0.250-0.252 at t = 0.73, yc(3) = 1.125-1.138.
"""
import numpy as np
import matplotlib.pyplot as plt

OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
runs = [("bubble_case1_N128_T4000_bgk_full_r10.csv", "case 1, D = 64", OI[5], "-"),
        ("bubble_case1_N200_T8000_bgk_full_r10.csv", "case 1, D = 100", OI[3], "-"),
        ("bubble_case2_N200_T16000_bgk_reduced_r1000.csv", "case 2 (ratio 1000), D = 100, W = 5", OI[6], "--")]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for name, label, col, ls in runs:
    try:
        d = np.loadtxt(name, delimiter=",", skiprows=1)
    except OSError:
        print("missing", name)
        continue
    t, yc, vc = d.T
    i = np.argmax(vc * (t < 1.3))
    print(f"{label:30s} Vc,max = {vc[i]:.4f} at t = {t[i]:.2f};  yc(3) = {yc[-1]:.4f}")
    ax[0].plot(t, yc, ls, color=col, label=label)
    ax[1].plot(t, vc, ls, color=col, label=label)
ax[0].plot([3], [1.0813], "ko", mfc="none", label="Hysing case 1")
ax[0].errorbar([3], [1.1315], yerr=[[0.0065], [0.0065]], fmt="ks", mfc="none", capsize=3, label="Hysing case 2")
ax[1].plot([0.921], [0.2417], "ko", mfc="none", label="Hysing case 1")
ax[1].errorbar([0.73], [0.251], yerr=[[0.001], [0.001]], fmt="ks", mfc="none", capsize=3, label="Hysing case 2")
ax[0].set_xlabel("t")
ax[0].set_ylabel(r"centroid height $y_c$")
ax[0].set_title("(a) centroid", fontsize=10)
ax[1].set_xlabel("t")
ax[1].set_ylabel(r"rise velocity $V_c$")
ax[1].set_title("(b) rise velocity", fontsize=10)
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("rising_bubble.png", dpi=150)
print("wrote rising_bubble.png")
