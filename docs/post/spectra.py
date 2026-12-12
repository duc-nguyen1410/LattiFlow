"""Spectra, PDFs and time signals (lattiflow.post): normalisation, Parseval,
a field with a prescribed spectrum, walls, leakage, aliasing and moments
(docs/post-guide.md section 7, Figure 6).

    python docs/post/spectra.py          # run (about 10 s), write spectra.png
    python docs/post/spectra.py --plot   # redraw the figure from spectra.npz

(a) A 3D velocity field built with a prescribed shell spectrum E(k):
    post.energy_spectrum returns it to round-off. Parseval: sum(E) dk =
    (1/2) mean|u|^2, for the shell and the three 1D spectra.
(b) A single Fourier mode lands in one bin with the right energy.
(c) The solver: sim.energy_spectrum on a periodic box, sum(E) dk * cells =
    sim.kinetic_energy(); in a channel the average includes the wall cells.
(d) Time signals: time_spectrum normalisation (sum(P) df = variance),
    leakage without and with the Hann window, dominant_frequency between
    bins, and aliasing above the Nyquist frequency.
(e) PDFs: Gaussian and uniform samples; density integrates to 1, skewness
    and flatness against 0, 3 and 1.8; sim.pdf skips wall cells.
"""
import argparse

import numpy as np

from common import HERE, OI, check, device, done, style

NPZ = HERE / "spectra.npz"
PNG = HERE / "spectra.png"


def model_spectrum(k, k0=4.0):
    """E(k) ~ k^4 exp(-2 (k / k0)^2) (a common initial spectrum for decaying turbulence)."""
    return 16 * np.sqrt(2 / np.pi) * k**4 / k0**5 * np.exp(-2 * (k / k0) ** 2)


def prescribed_field(N, dx, rng):
    """Random-phase velocity (3, N, N, N) whose shell spectrum is exactly
    model_spectrum at every bin m dk (the bins of post.energy_spectrum)."""
    u = rng.standard_normal((3, N, N, N))
    c = np.fft.fftn(u, axes=(1, 2, 3), norm="forward")
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    dk = 2 * np.pi / (N * dx)
    K = np.meshgrid(k, k, k, indexing="ij")
    m = np.rint(np.sqrt(sum(g * g for g in K)) / dk).astype(int)
    shell = np.bincount(m.ravel(), weights=0.5 * (np.abs(c) ** 2).sum(0).ravel())
    target = model_spectrum(dk * np.arange(len(shell))) * dk     # energy per shell
    target[0] = 0.0
    scale = np.sqrt(np.where(shell > 0, target / np.where(shell > 0, shell, 1), 0.0))
    c *= scale[m]
    return np.real(np.fft.ifftn(c, axes=(1, 2, 3), norm="forward")), dk


def part_a(rng):
    from lattiflow import post
    N, dx = 64, 2 * np.pi / 64
    u, dk = prescribed_field(N, dx, rng)
    k, E = post.energy_spectrum(u, dx=dx)
    ref = model_spectrum(k)
    ref[0] = 0.0
    e = np.abs(E - ref).max() / ref.max()
    check(e < 1e-12, f"(a) prescribed shell spectrum recovered: max rel. diff {e:.1e}")
    half = 0.5 * (u * u).sum(0).mean()
    pars = abs(E.sum() * dk / half - 1)
    one_d = [abs(post.energy_spectrum(u, dx=dx, axis=a)[1].sum() * dk / half - 1) for a in range(3)]
    check(max(pars, *one_d) < 1e-12, f"(a) Parseval sum(E) dk = mean|u|^2/2: shell {pars:.1e}, "
          f"1D {max(one_d):.1e}")
    # 1D spectra of an isotropic field: E11(k1) = int_k1^inf E(k)/k (1 - k1^2/k^2) dk
    k1, E11 = post.energy_spectrum(u[:1], dx=dx, axis=0)
    return dict(k=k, E=E, ref=ref, k1=k1, E11=E11)


def part_b():
    from lattiflow import post
    N, L = 48, 3.0
    dx = L / N
    x = np.arange(N) * dx
    for mode in (1, 5, 23):
        u = np.zeros((2, N, N))
        u[0] = 0.3 * np.sin(2 * np.pi * mode * x / L)[:, None]
        k, E = post.energy_spectrum(u, dx=dx)
        dk = k[1]
        j = int(np.argmax(E))
        ok = j == mode and abs(E[j] * dk - 0.3**2 / 4) < 1e-15 and np.delete(E, j).max() < 1e-28
        check(ok, f"(b) single mode m = {mode}: one bin, E dk = a^2/4 = {E[j] * dk:.6f}")


def part_c(dev):
    import lattiflow
    rng = np.random.default_rng(5)
    N = 32
    sim = lattiflow.Solver((N, N, N), tau=0.6, device=dev)
    u, _ = prescribed_field(N, 1.0, rng)
    u *= 0.02 / np.abs(u).max()
    sim.set_fields(np.ones((N, N, N)), u)
    sim.run(10)
    k, E = sim.energy_spectrum()
    ke = sim.kinetic_energy()
    e = abs(E.sum() * k[1] * N**3 / ke - 1)
    check(e < 1e-12, f"(c) periodic box: sum(E) dk * cells = kinetic_energy within {e:.1e}")
    # channel: walls at y = 0 and y = ny - 1
    nx, ny = 64, 34
    ch = lattiflow.Solver((nx, ny), tau=0.8, device=dev)
    ids = np.zeros(ch.shape, np.uint8)
    w = ch.add_boundary("wall")
    ids[:, 0] = ids[:, -1] = w
    ch.geometry = ids
    x, y = np.indices(ch.shape)
    uu = np.zeros((2, nx, ny))
    uu[0] = 0.01 * np.sin(2 * np.pi * 3 * x / nx) * np.sin(np.pi * (y - 0.5) / (ny - 2)) * (ids == 0)
    ch.set_fields(np.ones(ch.shape), uu)
    ch.run(1)
    k, E = ch.energy_spectrum(axis=0)
    v = ch.velocity()
    fluid = ids == 0
    half_all = 0.5 * (v * v).sum(0).mean()
    half_fluid = 0.5 * (v * v).sum(0)[fluid].mean()
    s = E.sum() * k[1]
    print(f"    channel {nx} x {ny} with 2 wall rows: sum(E) dk = {s:.6e}, mean over all cells "
          f"{half_all:.6e}, over fluid cells {half_fluid:.6e} (ratio {half_all / half_fluid:.4f} = "
          f"{(ny - 2) / ny:.4f})")
    check(abs(s / half_all - 1) < 1e-12 and np.abs(v[:, ~fluid]).max() == 0,
          "(c) channel: the spectrum averages over every cell, walls (u = 0) included")
    check(lattiflow.post.periodic_axes(ch) == (0,), "(c) periodic_axes finds x only")


def part_d():
    from lattiflow import post
    out = {}
    rng = np.random.default_rng(1)
    dt, n = 0.1, 4096
    # normalisation: white noise and a sine
    x = rng.standard_normal(n) * 0.7
    f, P = post.time_spectrum(x, dt)
    e_noise = abs(P.sum() * f[1] / x.var() - 1)
    f, P = post.time_spectrum(x, dt, nperseg=512)
    e_welch = abs(P.sum() * f[1] / x.var() - 1)
    t = np.arange(n) * dt
    s = 0.5 * np.sin(2 * np.pi * 0.8123 * t)
    f, P = post.time_spectrum(s, dt)
    e_sine = abs(P.sum() * f[1] / s.var() - 1)
    print(f"    sum(P) df / variance - 1: white noise {e_noise:.1e} (one segment), {e_welch:.1e} "
          f"(Welch, 512), sine {e_sine:.1e}")
    check(max(e_noise, e_welch, e_sine) < 0.03, "(d) sum(P) df = variance within 3%")
    # leakage: a sine between two bins, rectangular vs Hann window
    n2 = 256
    t2 = np.arange(n2) * dt
    f0 = 10.5 / (n2 * dt)                       # half way between two bins
    s2 = np.sin(2 * np.pi * f0 * t2)
    X = np.fft.rfft(s2)
    P_rect = np.abs(X) ** 2 * dt / n2
    P_rect[1:-1] *= 2
    fr = np.fft.rfftfreq(n2, dt)
    fh, P_hann = post.time_spectrum(s2, dt)
    far = np.abs(fr - f0) > 30 / (n2 * dt)
    lr, lh = P_rect[far].max() / P_rect.max(), P_hann[far].max() / P_hann.max()
    print(f"    leakage 30 bins from the peak: rectangular {lr:.1e}, Hann {lh:.1e}")
    check(lh < 1e-3 * lr, "(d) the Hann window cuts leakage by more than 1000x")
    out.update(fr=fr, P_rect=P_rect, P_hann=P_hann, f0=f0)
    # dominant frequency between bins
    errs = []
    for f1 in (0.4321, 0.8123, 1.777):
        fd = post.dominant_frequency(np.sin(2 * np.pi * f1 * t + 0.3), dt)
        errs.append(abs(fd - f1) / (1 / (n * dt)))
    print(f"    dominant_frequency error in bins (df = {1 / (n * dt):.2e}): "
          + ", ".join(f"{e:.3f}" for e in errs))
    check(max(errs) < 0.1, "(d) dominant_frequency within 0.1 bin")
    # aliasing: f above the Nyquist frequency 1 / (2 dt) = 5 shows up at fs - f
    fd = post.dominant_frequency(np.sin(2 * np.pi * 7.3 * t), dt)
    print(f"    a 7.3 Hz sine sampled at 10 Hz appears at {fd:.4f} (10 - 7.3 = 2.7)")
    check(abs(fd - 2.7) < 0.01, "(d) aliasing: f > f_s/2 folds to f_s - f")
    return out


def part_e(dev):
    import lattiflow
    from lattiflow import post
    rng = np.random.default_rng(3)
    g = rng.standard_normal(2_000_000)
    c, d = post.pdf(g, bins=80, range=(-5, 5))
    w = c[1] - c[0]
    exact = np.exp(-c**2 / 2) / np.sqrt(2 * np.pi)
    integral = (d * w).sum()
    inside = (np.abs(g) < 5).mean()
    sk, fl = post.skewness(g), post.flatness(g)
    n = g.size
    print(f"    Gaussian, n = {n}: integral {integral:.15f}, skewness {sk:+.4f} (std {np.sqrt(6 / n):.4f}), "
          f"flatness {fl:.4f} (std {np.sqrt(24 / n):.4f}), max |pdf - exact| {np.abs(d - exact).max():.1e}")
    check(abs(integral - 1) < 1e-12, "(e) the density integrates to 1 over the bins (samples outside "
          f"the range are dropped: {1 - inside:.1e} of them here)")
    check(abs(sk) < 4 * np.sqrt(6 / n) and abs(fl - 3) < 4 * np.sqrt(24 / n),
          "(e) Gaussian: skewness 0 and flatness 3 within 4 standard errors")
    fu = post.flatness(rng.random(n))
    check(abs(fu - 1.8) < 0.01, f"(e) uniform: flatness {fu:.4f} = 1.8")
    # sim.pdf uses only fluid cells
    sim = lattiflow.Solver((40, 30), tau=0.8, device=dev)
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, :3] = sim.add_boundary("wall")
    sim.geometry = ids
    vals = rng.standard_normal(sim.shape)
    c1, d1 = sim.pdf(vals, bins=20, range=(-4, 4))
    d2, _ = np.histogram(vals[ids == 0], bins=20, range=(-4, 4), density=True)
    check(np.abs(d1 - d2).max() < 1e-15, "(e) sim.pdf = histogram over the fluid cells only")
    return dict(c=c, d=d, exact=exact)


def plot():
    plt = style()
    z = np.load(NPZ)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    a = ax[0]
    m = z["ref"] > 0
    a.loglog(z["k"][m], z["ref"][m], "-", color=OI["black"], label="prescribed $E(k)$")
    a.loglog(z["k"][1:], z["E"][1:], "o", color=OI["blue"], mfc="none", ms=3, label="energy_spectrum")
    a.loglog(z["k1"][1:], z["E11"][1:], "s", color=OI["orange"], mfc="none", ms=3,
             label=r"1D $E_{11}(k_1)$")
    a.set_ylim(1e-12, 1)
    a.set_xlim(0.8, 25)
    a.set_xlabel("$k$")
    a.set_ylabel("$E$")
    a.set_title("(a) prescribed spectrum, $64^3$")
    a.legend(frameon=False, loc="lower left")
    a = ax[1]
    a.semilogy(z["fr"], z["P_rect"] / z["P_rect"].max(), "-", color=OI["red"], label="rectangular")
    a.semilogy(z["fr"], z["P_hann"] / z["P_hann"].max(), "-", color=OI["blue"], label="Hann (time_spectrum)")
    a.axvline(z["f0"], color="0.5", ls=":", lw=0.8)
    a.set_ylim(1e-16, 2)
    a.set_xlabel("$f$")
    a.set_ylabel("$P/P_{max}$")
    a.set_title("(b) sine between two bins")
    a.legend(frameon=False, loc="center right")
    a = ax[2]
    a.semilogy(z["c"], z["exact"], "-", color=OI["black"], label="exact")
    a.semilogy(z["c"], np.where(z["d"] > 0, z["d"], np.nan), "o", color=OI["blue"], mfc="none", ms=3,
               label="post.pdf")
    a.set_xlabel("value")
    a.set_ylabel("PDF")
    a.set_title(r"(c) Gaussian, $2\times10^6$ samples")
    a.legend(frameon=False, loc="lower center")
    fig.tight_layout()
    fig.savefig(PNG)
    print("wrote", PNG)


def main():
    import lattiflow
    lattiflow.initialize(num_threads=4)
    dev = device()
    print(f"device {dev}")
    rng = np.random.default_rng(0)
    print("(a) prescribed spectrum and Parseval")
    a = part_a(rng)
    print("(b) single modes")
    part_b()
    print("(c) the solver's spectra")
    part_c(dev)
    print("(d) time signals")
    d = part_d()
    print("(e) PDFs and moments")
    e = part_e(dev)
    np.savez(NPZ, **a, **d, **e)
    plot()
    done()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    if ap.parse_args().plot:
        plot()
    else:
        main()
