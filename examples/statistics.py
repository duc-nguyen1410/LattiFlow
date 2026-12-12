"""Post-processing tour: decaying 2D turbulence in a periodic box (D2Q9).

    python examples/statistics.py [--device gpu|cpu] [--n 256] [--steps 4000]

Starts from random vortices, then records the kinetic energy, enstrophy and
dissipation while the flow decays (lattiflow.post.TimeSeries), checks the
energy budget dE/dt = -eps, time-averages the velocity, and at the end
computes the vorticity, Q criterion, energy spectrum and vorticity PDF.
Writes build/media/statistics/flow.vti (with derived fields for ParaView),
series.csv, and statistics.png if matplotlib is installed.
"""
import argparse
import pathlib

import numpy as np

import lattiflow

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--n", type=int, default=256)
p.add_argument("--steps", type=int, default=4000)
args = p.parse_args()
out = pathlib.Path("build/media/statistics")
out.mkdir(parents=True, exist_ok=True)

n, U, nu = args.n, 0.05, 0.002
sim = lattiflow.Solver((n, n), tau=3 * nu + 0.5, device=args.device)
print(sim)

# Random stream function with energy near wavenumber k0, u = dpsi/dy, v = -dpsi/dx.
rng = np.random.default_rng(0)
k = 2 * np.pi * np.fft.fftfreq(n)
kx, ky = np.meshgrid(k, k, indexing="ij")
kk = np.hypot(kx, ky)
k0 = 2 * np.pi * 8 / n
kinv = np.divide(1.0, kk, out=np.zeros_like(kk), where=kk > 0)
psi_k = kinv * np.exp(-((kk / k0) ** 2)) * np.exp(2j * np.pi * rng.random((n, n)))
u = np.stack([np.fft.ifft2(1j * ky * psi_k).real, np.fft.ifft2(-1j * kx * psi_k).real])
u *= U / np.abs(u).max()
sim.set_fields(np.ones((n, n)), u)
sim.run(100)  # let the initial pressure waves settle

# Native diagnostics are reductions on the device: cheap to record often.
ts = sim.monitor(energy=sim.kinetic_energy, enstrophy=sim.enstrophy,
                 eps=lambda: sim.integrate("dissipation"),
                 omega_max=lambda: sim.norm("vorticity", np.inf))
sim.start_averaging(["velocity"], every=10)
ts.run(args.steps, every=50)
ts.save(out / "series.csv")

E, eps, t = ts["energy"], ts["eps"], ts.time_step
dEdt = np.gradient(E, t)
print(f"energy {E[0]:.4e} -> {E[-1]:.4e} over {t[-1] - t[0]} steps")
print(f"energy budget: mean |dE/dt + eps| / eps = {np.mean(np.abs(dEdt + eps) / eps):.2e}")
print(f"periodic box: 2 nu enstrophy / eps = {np.mean(2 * nu * ts['enstrophy'] / eps):.6f}")
print(f"Reynolds number u_rms L / nu with L = n / 8: {sim.reynolds_number(n / 8):.0f}")

# Fields at the end.
w = sim.vorticity()
Q = sim.q_criterion()
kq, Ek = sim.energy_spectrum()
dk = kq[1] - kq[0]
c, pdf = sim.pdf(w / w.std(), bins=60, range=(-6, 6))
print(f"Parseval: sum(E) dk * cells / kinetic energy = {Ek.sum() * dk * sim.num_cells / sim.kinetic_energy():.12f}")
print(f"vorticity: skewness {sim.skewness(w):.3f}, flatness {sim.flatness(w):.2f} (Gaussian: 3)")
print(f"Q > 0 in {100 * np.mean(Q > 0):.0f} % of the cells; max |omega| at {sim.max('vorticity')[1]}")
print(f"{sim.averaging_samples} samples averaged; max |<u>| = {np.abs(sim.time_average()).max():.3e}")
path = sim.write_vtk(out / "flow", extra=("vorticity", "q_criterion", "liutex", "avg:velocity"))
print("wrote", path, "and", out / "series.csv")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    lim = np.percentile(np.abs(w), 99)
    ax[0].imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[0].set_title("vorticity")
    ax[1].loglog(kq[1:], Ek[1:])
    ax[1].loglog(kq[4:40], Ek[8] * (kq[4:40] / kq[8]) ** -3, "k--", label="$k^{-3}$")
    ax[1].set_xlabel("k")
    ax[1].set_title("energy spectrum")
    ax[1].legend()
    ax[2].semilogy(c, pdf)
    ax[2].semilogy(c, np.exp(-c**2 / 2) / np.sqrt(2 * np.pi), "k--", label="Gaussian")
    ax[2].set_xlabel(r"$\omega / \sigma_\omega$")
    ax[2].set_title("vorticity PDF")
    ax[2].legend()
    ax[3].plot(t, -dEdt, label="$-dE/dt$")
    ax[3].plot(t, eps, "--", label=r"$\varepsilon = 2\nu\int S:S$")
    ax[3].set_xlabel("step")
    ax[3].set_title("energy budget")
    ax[3].legend()
    fig.tight_layout()
    fig.savefig(out / "statistics.png", dpi=100)
    print("saved", out / "statistics.png")
