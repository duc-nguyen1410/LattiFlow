"""A flat interface: the profile the conservative Allen-Cahn equation keeps (guide §6.1).

    python flat_interface.py [device]          (about 2-3 min; the brute-force fit of W takes most of it)

A heavy layer 32 < y < 96 in a periodic 4 x 128 box (D2Q9), two flat
interfaces, no gravity.
  (a) start from a sharp step (phi = 0 / 1) and watch it relax to
      phi = 1/2 + 1/2 tanh(2 d / W), for three mobilities M;
  (b) start from the exact tanh profile and run 20 000 steps: how far the
      discrete equilibrium is from tanh, for W = 3, 4, 5, 8;
  (c) the same at density ratio 1000 with surface tension: the spurious
      velocity of a flat interface, and the phase mass.
"sigma" is the surface tension that the settled profile carries on the grid,
kappa sum_y (d phi/dy)^2 with central differences, over kappa's sigma = 2 kappa / (3 W).
Writes flat_interface.csv, flat_interface_profiles.csv and flat_interface.png.
"""
import sys

import numpy as np

import lattiflow as lf

dev = sys.argv[1] if len(sys.argv) > 1 else "auto"
NX, NY, Y1, Y2 = 4, 128, 32.0, 96.0
y = np.arange(NY) + 0.5


def tanh_layer(W):
    return 0.5 * (np.tanh(2 * (y - Y1) / W) - np.tanh(2 * (y - Y2) / W))


def solver(W, M, ratio=1.0, sigma=1e-3, nu=0.1):
    sim = lf.Solver((NX, NY), device=dev, precision="double")
    sim.add_phase_field(1.0, ratio, nu, nu, sigma, W, M)
    return sim


def width(phi):
    """Least-squares fit of 1/2 + 1/2 tanh(2 (y - y0) / W) to the lower interface; returns the fitted W."""
    seg, ys = phi[: NY // 2], y[: NY // 2]
    best = None
    for W in np.linspace(1.0, 12.0, 1101):
        for y0 in np.linspace(Y1 - 0.5, Y1 + 0.5, 101):
            e = ((seg - (0.5 + 0.5 * np.tanh(2 * (ys - y0) / W))) ** 2).sum()
            if best is None or e < best[0]:
                best = (e, W, y0)
    return best[1]


rows, prof = [], {"y": y}
# (a) relaxation of a sharp step, W = 4
W = 4.0
step0 = ((y > Y1) & (y < Y2)).astype(float)
prof["tanh_W4"] = tanh_layer(W)
prof["step"] = step0
for M in (0.005, 0.02, 0.1):
    sim = solver(W, M)
    sim.set_phase(np.tile(step0, (NX, 1)))
    m0, t = sim.phase().sum(), 0
    for t_end in (100, 400, 2000, 10000):
        sim.run(t_end - t)
        t = t_end
        phi = sim.phase()[0]
        err = np.abs(phi - tanh_layer(W)).max()
        prof[f"M{M:g}_t{t_end}"] = phi
        rows.append(("a_step", W, M, 1.0, t_end, width(phi), err, sim.phase().sum() / m0 - 1, 0.0))
        print(f"(a) step start, W = {W:g}, M = {M:<5g} t = {t_end:5d}: fitted W {width(phi):.2f}, "
              f"max|phi - tanh| = {err:.2e}, t M / W^2 = {t_end * M / W**2:.2f}")

# (b) the discrete equilibrium profile, (c) density ratio 1000
for ratio, sigma in ((1.0, 1e-3), (1000.0, 1e-3)):
    for W in (3.0, 4.0, 5.0, 8.0):
        M = 0.02
        sim = solver(W, M, ratio, sigma)
        sim.set_phase(np.tile(tanh_layer(W), (NX, 1)))
        m0 = sim.phase().sum()
        sim.run(20000)
        phi = sim.phase()[0]
        err = np.abs(phi - tanh_layer(W)).max()
        umax = np.abs(sim.velocity()).max()
        drift = sim.phase().sum() / m0 - 1
        rows.append(("b_tanh" if ratio == 1 else "c_ratio1000", W, M, ratio, 20000, width(phi), err, drift, umax))
        prof[f"r{ratio:g}_W{W:g}"] = phi
        dphi = (np.roll(phi, -1) - np.roll(phi, 1)) / 2
        carried = 1.5 * W * (dphi ** 2).sum() / 2     # two interfaces
        print(f"({'b' if ratio == 1 else 'c'}) tanh start, ratio {ratio:6g}, W = {W:g}: fitted W {width(phi):.2f}, "
              f"max|phi - tanh| = {err:.2e}, min phi = {phi.min():+.1e}, |u|max = {umax:.1e}, "
              f"mass drift = {drift:.1e}, sigma {carried:.4f}, "
              f"1 - 4 / (3 W^2) + 3 / W^4 = {1 - 4 / (3 * W ** 2) + 3 / W ** 4:.4f}")

with open("flat_interface.csv", "w") as f:
    f.write("case,W,M,ratio,steps,width,max_err_vs_tanh,mass_drift,umax\n")
    for r in rows:
        f.write(f"{r[0]}," + ",".join(f"{v:.6g}" for v in r[1:]) + "\n")
np.savetxt("flat_interface_profiles.csv", np.column_stack(list(prof.values())), delimiter=",",
           header=",".join(prof.keys()), comments="")

# figure
import matplotlib.pyplot as plt  # noqa: E402

OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
yy = np.linspace(20, 44, 400)
ax[0].plot(yy, 0.5 + 0.5 * np.tanh(2 * (yy - Y1) / 4), color=OI[0], lw=1.5, label=r"$\frac{1}{2} + \frac{1}{2}\tanh(2d/W)$")
ax[0].plot(y, step0, "s", color=OI[7], ms=4, mfc="none", label="t = 0 (step)")
for k, (t_end, col) in enumerate(((100, OI[1]), (400, OI[2]), (2000, OI[3]))):
    ax[0].plot(y, prof[f"M0.02_t{t_end}"], "o", color=col, ms=4, mfc="none", label=f"t = {t_end}")
ax[0].set_xlim(20, 44)
ax[0].set_xlabel("y (cells)")
ax[0].set_ylabel(r"$\phi$")
ax[0].set_title("(a) sharp start, W = 4, M = 0.02", fontsize=10)
ax[0].legend(fontsize=8, frameon=False)
b = [r for r in rows if r[0] == "b_tanh"]
c = [r for r in rows if r[0] == "c_ratio1000"]
ax[1].loglog([r[1] for r in b], [r[6] for r in b], "o-", color=OI[5], mfc="none", label="ratio 1")
ax[1].loglog([r[1] for r in c], [r[6] for r in c], "^--", color=OI[6], mfc="none", label="ratio 1000")
Ws = np.array([3, 8.0])
ax[1].loglog(Ws, b[0][6] * (Ws / 3) ** -2, ":", color=OI[0], label=r"$\propto W^{-2}$")
ax[1].set_xlabel("W (cells)")
ax[1].set_ylabel(r"max $|\phi - \tanh|$ after 20 000 steps")
ax[1].set_title("(b) discrete equilibrium vs tanh", fontsize=10)
ax[1].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig("flat_interface.png", dpi=150)
print("wrote flat_interface.csv, flat_interface_profiles.csv, flat_interface.png")
