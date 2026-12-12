"""Time averages: the shifted sums, Reynolds stresses and covariances, and
start / stop / reset (docs/post-guide.md section 6, Figure 5).

    python docs/post/averaging.py          # run (about 10 s), write averaging.csv + .png
    python docs/post/averaging.py --plot   # redraw the figure from the CSV

(a) Catastrophic cancellation, in NumPy: the rms of x = 1 + A sin(...) from
    one-pass sums of x and x^2 (naive), from sums of d = x - x_first (the
    code's shift), against a two-pass reference, for A = 1e-1 .. 1e-9.
(b) The same with the solver: an acoustic standing wave of amplitude A in
    the density; sim.time_rms("density") against the two-pass rms of the
    samples taken step by step.
(c) Reynolds stresses and covariances: a decaying 2D random flow, averaged
    with every = 3 over run() calls of odd lengths, against NumPy sums over
    the same samples from a twin solver run step by step.
(d) start / stop / reset: sample counts, resume, restart, and run() with
    averaging off is bit-identical to run() with it on.
"""
import argparse
import csv

import numpy as np

from common import HERE, OI, check, device, done, style

CSV = HERE / "averaging.csv"
PNG = HERE / "averaging.png"
AMPS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]


def rms_three_ways(x):
    """x: samples (n, ...). Returns naive, shifted, two-pass rms over axis 0."""
    n = x.shape[0]
    naive = np.sqrt(np.maximum((x * x).sum(0) / n - (x.sum(0) / n) ** 2, 0.0))
    d = x - x[0]
    shifted = np.sqrt(np.maximum((d * d).sum(0) / n - (d.sum(0) / n) ** 2, 0.0))
    two_pass = np.sqrt(((x - x.mean(0)) ** 2).mean(0))
    return naive, shifted, two_pass


def part_a():
    rows = []
    t = np.arange(2000)
    for A in AMPS:
        x = 1.0 + A * np.sin(2 * np.pi * t / 97.3 + 0.4) + 0.3 * A * np.sin(2 * np.pi * t / 13.1)
        naive, shifted, ref = rms_three_ways(x[:, None])
        rows.append(dict(A=A, numpy_naive=abs(naive[0] / ref[0] - 1), numpy_shifted=abs(shifted[0] / ref[0] - 1)))
        print(f"    A = {A:.0e}: rel. error of the rms: naive {rows[-1]['numpy_naive']:.1e}, "
              f"shifted {rows[-1]['numpy_shifted']:.1e}")
    check(max(r["numpy_shifted"] for r in rows) < 1e-9, "(a) shifted sums keep the rms for every A")
    return rows


def acoustic(dev, A, N=64, every=1):
    import lattiflow
    sim = lattiflow.Solver((N, 4), tau=0.6, device=dev)
    x = np.indices((N, 4))[0]
    sim.set_fields(1 + A * np.cos(2 * np.pi * x / N), (0.0, 0.0))
    return sim


def part_b(dev, rows, N=64):
    steps = int(3 * N * np.sqrt(3))                   # three periods of the standing wave
    for r in rows:
        A = r["A"]
        sim = acoustic(dev, A, N)
        sim.start_averaging(["density"], every=1)
        samples = []
        for _ in range(steps):
            sim.run(1)
            samples.append(sim.density())
        x = np.array(samples)
        naive, _, ref = rms_three_ways(x)
        code = sim.time_rms("density")
        mean_ok = np.abs(sim.time_average("density") - x.mean(0)).max()
        sel = ref > 0.3 * ref.max()                   # away from the nodes of the wave
        r["code"] = np.abs(code[sel] / ref[sel] - 1).max()
        r["solver_naive"] = np.abs(naive[sel] / ref[sel] - 1).max()
        r["mean_err"] = mean_ok
        print(f"    A = {A:.0e}: rms rel. error: code {r['code']:.1e}, naive on the same samples "
              f"{r['solver_naive']:.1e}; |time_average - mean| = {mean_ok:.1e}")
    check(max(r["code"] for r in rows) < 1e-8, "(b) solver rms of tiny density fluctuations, all A: "
          f"max rel. error {max(r['code'] for r in rows):.1e}")
    with open(CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["A", "numpy_naive", "numpy_shifted", "code", "solver_naive"])
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{r[k]:.6e}" for k in w.fieldnames})


def random_flow(dev, N=48, U=0.03, seed=4):
    import lattiflow
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(N) * N
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kk = np.sqrt(kx**2 + ky**2)
    psi_h = np.where((kk > 2) & (kk < 6), np.exp(2j * np.pi * rng.random((N, N))), 0)
    psi = np.real(np.fft.ifft2(psi_h))
    u = np.stack([np.gradient(psi, axis=1), -np.gradient(psi, axis=0)])
    u *= U / np.abs(u).max()
    sim = lattiflow.Solver((N, N), tau=0.55, device=dev)
    sim.set_fields(np.ones((N, N)), u)
    return sim


def part_c(dev, every=3):
    a = random_flow(dev)
    b = random_flow(dev)
    a.start_averaging(["velocity", "density"], every=every)
    for n in (7, 5, 11, 1, 13, 200, 17, 9):           # odd chunks: sampling counts across calls
        a.run(n)
    total = a.time_step
    us, rs = [], []
    while b.time_step < total:
        b.run(1)
        if b.time_step % every == 0:
            us.append(b.velocity())
            rs.append(b.density())
    u, r = np.array(us), np.array(rs)
    print(f"    {a.averaging_samples} samples in {total} steps (every {every}); twin solver: {len(us)}")
    check(a.averaging_samples == len(us) == total // every, "(c) sampling every 3 steps, counted across run() calls")
    U = np.abs(u).max()
    up = u - u.mean(0)
    rp = r - r.mean(0)
    ref_rs = np.einsum("nixy,njxy->ijxy", up, up) / len(u)
    ref_cov = np.einsum("nixy,nxy->ixy", up, rp) / len(u)
    errs = {"time_average(velocity)": np.abs(a.time_average("velocity") - u.mean(0)).max() / U,
            "time_rms(velocity)": np.abs(a.time_rms("velocity") - u.std(0)).max() / U,
            "reynolds_stress": np.abs(a.reynolds_stress() - ref_rs).max() / U**2,
            "time_covariance(u, rho)": np.abs(a.time_covariance("velocity", "density") - ref_cov).max()
            / (U * rp.std())}
    for k, e in errs.items():
        print(f"    {k:24s} rel. diff {e:.1e}")
    check(max(errs.values()) < 1e-12, f"(c) averages, rms, Reynolds stresses, covariance = NumPy: "
          f"{max(errs.values()):.1e}")
    tr = a.reynolds_stress()
    k_from_rs = 0.5 * (tr[0, 0] + tr[1, 1])
    k_from_rms = 0.5 * (a.time_rms("velocity") ** 2).sum(0)
    check(np.abs(k_from_rs - k_from_rms).max() < 1e-15, "(c) trace of the Reynolds stress / 2 = sum of rms^2 / 2")


def part_d(dev):
    p = random_flow(dev)
    q = random_flow(dev)
    q.run(50)
    p.start_averaging(["velocity"], every=5)
    p.run(50)
    s1 = p.averaging_samples
    p.stop_averaging()
    p.run(20)
    s2 = p.averaging_samples
    p.start_averaging(["velocity"], every=5)          # same arguments: resume
    p.run(25)
    s3 = p.averaging_samples
    p.start_averaging(["velocity", "density"], every=5)   # other arguments: start over
    s4 = p.averaging_samples
    p.run(10)
    s5 = p.averaging_samples
    p.reset_averaging()
    s6 = p.averaging_samples
    print(f"    samples: after 50 steps {s1}; stopped + 20 steps {s2}; resumed + 25 {s3}; "
          f"new fields {s4} -> +10 steps {s5}; reset {s6}")
    check((s1, s2, s3, s4, s5, s6) == (10, 10, 15, 0, 2, 0), "(d) stop keeps, start resumes, "
          "new arguments restart, reset clears")
    # bit-identical: averaging does not touch the time step
    r1 = random_flow(dev)
    r2 = random_flow(dev)
    r1.run(100)
    r2.start_averaging(["velocity", "density"], every=1)
    r2.run(100)
    same = np.array_equal(r1.populations(), r2.populations())
    check(same, "(d) run() with averaging on gives bit-identical populations")
    try:
        r3 = random_flow(dev)
        r3.start_averaging(["velocity"], every=1, products=False)
        r3.run(2)
        r3.time_rms("velocity")
        ok = False
    except Exception as e:  # noqa: BLE001
        ok = "products" in str(e)
        print(f"    time_rms without products: {type(e).__name__}: {e}")
    check(ok, "(d) time_rms without products raises a clear error")


def plot():
    plt = style()
    d = np.genfromtxt(CSV, delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    eps = np.finfo(float).eps
    floor = 1e-17
    ax.loglog(d["A"], np.maximum(d["numpy_naive"], floor), "o-", color=OI["red"], mfc="none",
              label=r"one-pass $\langle x^2\rangle - \langle x\rangle^2$")
    ax.loglog(d["A"], np.maximum(d["numpy_shifted"], floor), "s-", color=OI["blue"], mfc="none",
              label="shifted sums (NumPy)")
    ax.loglog(d["A"], np.maximum(d["code"], floor), "x", color=OI["orange"], ms=6,
              label="solver time_rms (acoustic wave)")
    A = np.array(d["A"])
    ax.loglog(A, eps / A**2, ":", color="0.4", lw=0.9)
    ax.text(1e-6, 1e-8, r"$\epsilon/A^2$", color="0.3")
    ax.set_ylim(1e-17, 1e7)
    ax.set_xlabel("fluctuation amplitude $A$ (mean 1)")
    ax.set_ylabel("relative error of the rms")
    ax.invert_xaxis()
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(PNG)
    print("wrote", PNG)


def main():
    import lattiflow
    lattiflow.initialize(num_threads=4)
    dev = device()
    print(f"device {dev}")
    print("(a) cancellation in NumPy")
    rows = part_a()
    print("(b) the solver's shifted sums")
    part_b(dev, rows)
    print("(c) Reynolds stresses and covariances")
    part_c(dev)
    print("(d) start, stop, reset")
    part_d(dev)
    plot()
    done()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    if ap.parse_args().plot:
        plot()
    else:
        main()
