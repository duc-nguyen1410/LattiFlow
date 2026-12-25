"""Equilibria of plane Couette flow: fields of the channelflow database, converged
again with LattiFlow's Newton-Krylov solver (lattiflow.ecs), and their stability.

    python docs/ecs/couette_equilibria.py --eq 1 --cells 24 --reference <folder> --device gpu \
        --lattice D3Q27 --collision hrr --hrr-sigma 0.9
    python docs/ecs/couette_equilibria.py --eq 1 --cells 32 --reference <folder> --device gpu \
        --lattice D3Q27 --collision hrr --hrr-sigma 0.9 \
        --start-velocity eq1_N24.npz        # first guess: the converged field of the coarser grid

Equations as solved (weakly compressible lattice Boltzmann, D3Q19; lengths in h,
velocities in U, time in h/U):

    du/dt + y du/dx + v e_x + u . grad u = -grad p + (1/Re) lap u,   div u = 0 + O(Ma^2),
    u = 0 at y = +-1,   periodic in x (length Lx) and z (length Lz),

for the fluctuation u = (u, v, w) about laminar flow U = (y, 0, 0); the total
velocity is U + u. h is half the gap, the walls move with +-U_w, velocities are in
U_w and Re = U_w h / nu. This is the form of Gibson et al. and of channelflow.
The case is set up in this form: background_velocity=(y, 0, 0) and both walls with
total=False (the fluctuation is zero on them); fields are set and read with
total=False. Inside, the solver steps the populations of the total flow.
An equilibrium solves x = F^T(x), F^T the flow map over the time T (an odd number
of time steps). The state x is the difference of the populations of all fluid cells
from those of laminar flow (sim.set_reference_state): laminar flow is the state 0,
exactly.

Reference: J. F. Gibson, J. Halcrow & P. Cvitanovic, Equilibrium and
travelling-wave solutions of plane Couette flow, J. Fluid Mech. 638 (2009),
arXiv:0808.3375; the fields EQ1 to EQ11 are in the channelflow database
(channelflow.org), cell Lx = 2 pi / 1.14, Lz = 2 pi / 2.5, Re = 400 (EQ6: 330).
--reference is the folder that holds one database field: an ASCII file *.asc with
the difference from laminar flow on Nx x Ny x Nz points (x and z uniform,
y = cos(j pi / (Ny - 1))) and its *.geom file.

Steps:
1. Laminar check: Newton from the equilibrium populations of U = y; largest
   fluctuation left. The converged state
   becomes the reference state; the residual of the state 0 must then be exactly 0.
2. The database field, interpolated to the cell centres (Fourier in x and z, the
   Chebyshev polynomial in y; the walls are half a cell outside the first and the
   last cell centre), plus laminar flow, is the first guess. The cells are cubes,
   so Lx and Lz are rounded to an even number of cells and the field is stretched
   to the rounded box.
3. Newton, in the subspace of the symmetries of the first guess (half-box shifts
   and reflections, found by test): they fix the position in x and z. One call of
   ecs.newton per iteration, and the state is written after each (--start continues).
4. Norm of the difference from laminar flow, energy, wall shear rate I and
   dissipation D (laminar flow: I = D = 1; I = D at an equilibrium), against the
   same numbers of the database field.
5. Leading eigenvalues (per h/U), one Arnoldi run per symmetry class of the modes.

Sound: in a box without an outlet, sound waves of long wavelength lose only a few
per cent of their amplitude over the time T, so the plain flow map has many
multipliers close to the unit circle and GMRES stalls (--window 0 shows it). The
script therefore averages the flow map over a window in time (class Averaged): an
equilibrium is a fixed point of the average too, sound averages out, and the slow
modes of the flow are not changed (the eigenvalues are corrected for the window).

Lattice and collision model: use --lattice D3Q27 --collision hrr --hrr-sigma 0.9.
On D3Q19 (the default lattice of the solver) a streamwise streak in a shear flow
drives rolls through a fourth-order moment of the equilibrium that the Maxwell
distribution does not have; the streak decay rate about laminar flow is then wrong
(--laminar-stability shows it) and the equilibria found are 10 to 25 % off. D3Q27
does not have the term. On D3Q27, BGK, TRT and HRR with its default sigma have a
growing grid-scale mode at the moving walls below about 48 cells; HRR with sigma
0.9 is stable there. The other way is D3Q19 with --equilibrium corrected
--collision trt, which removes the term (experimental). The script default is
still D3Q19 with MRT and the standard equilibrium.

The moving walls and the fields go through lf.Simulation; lattiflow.ecs works on
the solver underneath, so FlowMap takes sim.solver.
"""
import argparse
import itertools
import logging
import time
from pathlib import Path

import numpy as np


# ---- the database field ----------------------------------------------------------
def read_field(folder):
    """(u, y, Lx, Lz, Re): u[nx, ny, nz, i] the difference from laminar flow."""
    folder = Path(folder)
    asc, geom = sorted(folder.glob("*.asc")), sorted(folder.glob("*.geom"))
    if len(asc) != 1 or len(geom) != 1:
        raise SystemExit(f"{folder} must hold one *.asc and one *.geom file")
    g = {}
    for line in geom[0].read_text().splitlines():
        value, key = line.split("%")
        g[key.split("=")[0].strip()] = float(value)
    nx, ny, nz = int(g["Nx"]), int(g["Ny"]), int(g["Nz"])
    u = np.loadtxt(asc[0]).reshape(nx, ny, nz, 3)
    return u, np.cos(np.arange(ny) * np.pi / (ny - 1)), g["Lx"], g["Lz"]


def chebyshev_matrix(n):
    """Differentiation matrix on y = cos(j pi / (n - 1))."""
    y = np.cos(np.arange(n) * np.pi / (n - 1))
    c = np.ones(n)
    c[[0, -1]] = 2
    c *= (-1.0) ** np.arange(n)
    d = np.outer(c, 1 / c) / (y[:, None] - y[None, :] + np.eye(n))
    return d - np.diag(d.sum(axis=1))


def clenshaw_curtis(n):
    """Weights of the integral over [-1, 1] on y = cos(j pi / (n - 1))."""
    m, j = n - 1, np.arange(n)
    w = np.ones(n)
    for k in range(1, m // 2 + 1):
        w += (2.0 if 2 * k < m else 1.0) / (1 - 4 * k * k) * np.cos(2 * k * j * np.pi / m)
    return w * np.where((j > 0) & (j < m), 2.0, 1.0) / m


def fourier_derivative(f, axis, length):
    n = f.shape[axis]
    k = 2j * np.pi * np.fft.fftfreq(n, d=length / n)
    if n % 2 == 0:
        k[n // 2] = 0
    return np.fft.ifft(np.fft.fft(f, axis=axis) * k.reshape([-1 if a == axis else 1 for a in range(f.ndim)]),
                       axis=axis).real


def numbers_of_field(u, y, lx, lz):
    """Norm, energy, wall shear rate and dissipation of a database field (spectral)."""
    w = clenshaw_curtis(len(y)) / 2
    mean = lambda f: float(np.einsum("xyz,y->", f, w) / (f.shape[0] * f.shape[2]))
    tot = np.moveaxis(u, -1, 0).copy()
    tot[0] += y[None, :, None]
    dy = lambda f: np.einsum("ab,xbz->xaz", chebyshev_matrix(len(y)), f)
    dx, dz = (lambda f: fourier_derivative(f, 0, lx)), (lambda f: fourier_derivative(f, 2, lz))
    curl = (dy(tot[2]) - dz(tot[1]), dz(tot[0]) - dx(tot[2]), dx(tot[1]) - dy(tot[0]))
    shear = dy(tot[0])[:, [0, -1]].mean()
    return dict(norm=mean((u ** 2).sum(-1)) ** 0.5, energy=0.5 * mean((tot ** 2).sum(0)),
                shear=float(shear), dissipation=mean(sum(c * c for c in curl)))


def fourier_matrix(targets, n):
    """Trigonometric interpolation from the n points j / n (n even) to the targets
    (both as fractions of the period)."""
    d = np.pi * (np.asarray(targets)[:, None] - np.arange(n)[None, :] / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.sin(n * d) / (n * np.tan(d))
    m[np.isclose(np.sin(d), 0)] = 1.0
    return m


def chebyshev_interpolation(targets, n):
    """Barycentric interpolation from y = cos(j pi / (n - 1)) to the targets."""
    y = np.cos(np.arange(n) * np.pi / (n - 1))
    w = (-1.0) ** np.arange(n)
    w[[0, -1]] *= 0.5
    d = np.asarray(targets)[:, None] - y[None, :]
    hit = np.isclose(d, 0)
    d[hit] = 1.0
    m = w / d
    m /= m.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    m[rows] = hit[rows]
    return m


def to_cells(u, shape):
    """The database field at the cell centres of a box of `shape` cells with the
    walls on the outer faces: (3, nx, ny, nz)."""
    nx, ny, nz = shape
    return np.einsum("ax,by,cz,xyzi->iabc",
                     fourier_matrix((np.arange(nx) + 0.5) / nx, u.shape[0]),
                     chebyshev_interpolation(-1 + (2 * np.arange(ny) + 1) / ny, u.shape[1]),
                     fourier_matrix((np.arange(nz) + 0.5) / nz, u.shape[2]), u, optimize=True)


def resample(dev, x, y, z):
    """Cell values dev[i, x, y, z] of the difference from laminar flow (0 on the walls)
    at the points x, z (fractions of the periods) and y: Fourier in x and z, a cubic
    spline in y. Returns [x, y, z, i]."""
    from scipy.interpolate import CubicSpline
    _, nx, ny, nz = dev.shape
    yc = -1 + (2 * np.arange(ny) + 1) / ny
    walls = np.zeros_like(dev[:, :, :1])
    in_y = CubicSpline(np.concatenate([[-1.0], yc, [1.0]]), np.concatenate([walls, dev, walls], axis=2), axis=2)(y)
    return np.einsum("ax,cz,ixyz->ayci", fourier_matrix(np.asarray(x) - 0.5 / nx, nx),
                     fourier_matrix(np.asarray(z) - 0.5 / nz, nz), in_y, optimize=True)


def centres(n):
    return (np.arange(n) + 0.5) / n


# ---- numbers of a lattice field --------------------------------------------------
def numbers_of_cells(u, d, lx, lz):
    """As numbers_of_field for cell values u[i, x, y, z] (in U; cell size d in h):
    midpoint sums, Fourier derivatives in x and z, second-order differences in y
    that use the wall values +-1 half a cell outside the first and last cells."""
    y = -1 + (np.arange(u.shape[2]) + 0.5) * d
    dev = u.copy()
    dev[0] -= y[None, :, None]
    wall = lambda i: (-1.0, 1.0) if i == 0 else (0.0, 0.0)

    def dy(f, lo, hi):
        g = np.empty_like(f)
        g[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2 * d)
        g[:, 0] = (-4 * lo + 3 * f[:, 0] + f[:, 1]) / (3 * d)
        g[:, -1] = (4 * hi - 3 * f[:, -1] - f[:, -2]) / (3 * d)
        return g

    dx, dz = (lambda f: fourier_derivative(f, 0, lx)), (lambda f: fourier_derivative(f, 2, lz))
    curl = (dy(u[2], *wall(2)) - dz(u[1]), dz(u[0]) - dx(u[2]), dx(u[1]) - dy(u[0], *wall(0)))
    shear = 0.5 * ((8 - 9 * u[0, :, -1] + u[0, :, -2]).mean() + (8 + 9 * u[0, :, 0] - u[0, :, 1]).mean()) / (3 * d)
    return dict(norm=float((dev ** 2).sum(0).mean()) ** 0.5, energy=0.5 * float((u ** 2).sum(0).mean()),
                shear=float(shear), dissipation=float(sum(c * c for c in curl).mean()))


def show(name, v):
    print(f"{name}: norm {v['norm']:.6f}, energy {v['energy']:.6f}, wall shear rate I {v['shear']:.5f}, "
          f"dissipation D {v['dissipation']:.5f}", flush=True)


def ecs_host(a):
    """a as a numpy array (a cupy array on a GPU)."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


# ---- flow map averaged over a window ---------------------------------------------
class Averaged:
    """G(x) = sum_j w_j F^(steps + j stride)(x), j = 0 .. m - 1, with Hann weights
    w_j (sum 1) over `window` time steps (m = 1 without a window: the plain flow map):
    a FlowMap for ecs.newton and ecs.stability whose fixed points include every
    equilibrium, with sound waves and the odd-even modes (stride is odd) averaged down."""

    def __init__(self, fmap, window, states):
        self.fmap = fmap
        m = states if window else 1
        self.stride = max(1, int(window / m)) | 1            # odd
        w = np.sin(np.pi * (np.arange(m) + 0.5) / m) ** 2
        self.weights = w / w.sum()

    def __getattr__(self, name):
        return getattr(self.fmap, name)

    def __call__(self, x, steps):
        self.fmap.set_state(x)
        self.fmap.solver.run(int(steps))
        mean = self.weights[0] * self.fmap.state()
        for w in self.weights[1:]:
            self.fmap.solver.run(self.stride)
            mean += w * self.fmap.state()
        return self.fmap.xp.asarray(mean) if not isinstance(x, np.ndarray) else mean

    def growth_rate(self, multiplier, steps):
        """lambda per time step with multiplier = sum_j w_j exp(lambda (steps + j stride))."""
        offsets = self.stride * np.arange(len(self.weights))
        lam = np.log(multiplier.astype(complex)) / (steps + self.weights @ offsets)
        for _ in range(50):
            lam = (np.log(multiplier.astype(complex))
                   - np.log(np.exp(np.outer(lam, offsets)) @ self.weights)) / steps
        return lam


# ---- the case --------------------------------------------------------------------
def main(args):
    import lattiflow as lf
    from lattiflow import ecs
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    nrm = np.linalg.norm
    t_start = time.time()

    u_db, y_db, lx_db, lz_db = read_field(args.reference)
    re = args.re
    d = 2.0 / args.cells                                    # cell size in h
    nx, nz = (2 * round(l / d / 2) for l in (lx_db, lz_db))  # even: half-box shifts are whole cells
    nx, nz = args.nx or nx, args.nz or nz
    lx, lz = nx * d, nz * d
    sim = lf.Simulation(x=(0, lx), y=(-1, 1), z=(0, lz), ref_length=2.0, cells=args.cells,
                        ref_velocity=1.0, viscosity=1.0 / re, lattice_velocity=args.lattice_velocity,
                        periodic=(True, False, True), device=args.device, precision="double",
                        collision=args.collision, lattice=args.lattice,
                        **({} if args.hrr_sigma is None else {"hrr_sigma": args.hrr_sigma}),
                        **({"equilibrium": args.equilibrium} if args.equilibrium else {}),
                        background_velocity=lambda x, y, z: (y, 0.0 * y, 0.0 * y))   # laminar flow U = y
    sim.set_boundary("y-", "wall", total=False)             # the fluctuation is zero on both walls
    sim.set_boundary("y+", "wall", total=False)
    per_unit = 1.0 / sim.units.dt                           # time steps per h/U
    steps = round(args.time * per_unit) | 1                 # odd
    print(f"EQ{args.eq}: Re {re:g}, {nx} x {args.cells} x {nz} cells, box {lx:.5f} x 2 x {lz:.5f} "
          f"(database {lx_db:.5f} x 2 x {lz_db:.5f}: alpha {2 * np.pi / lx:.4f}, gamma {2 * np.pi / lz:.4f}), "
          f"{args.lattice} {args.collision}, tau {sim.units.tau:.5f}, Mach {sim.units.mach:.4f} (wall speed / sound speed), "
          f"flow map {steps} steps = {steps / per_unit:.4f} h/U", flush=True)

    yc = sim.coordinates()[1]
    laminar = np.zeros((3, nx, args.cells, nz))
    laminar[0] = np.asarray(yc).reshape(1, -1, 1)

    def flow_map():
        return Averaged(ecs.FlowMap(sim.solver, gpu_arrays=False if args.host_arrays else None),
                        args.window * nx * 3 ** 0.5, args.states)   # sound: 1 / sqrt(3) cells per step

    fmap = flow_map()
    if args.window:
        print(f"flow map averaged over {len(fmap.weights)} states, {fmap.stride} steps apart: "
              f"{args.window:g} periods of the longest sound wave along x "
              f"({len(fmap.weights) * fmap.stride / per_unit:.3f} h/U)", flush=True)

    # From here on u is the fluctuation: the velocity without laminar flow, zero on the walls.
    def state_of(u):
        sim.set_velocity(u, total=False)
        return fmap.state()

    def velocity_of(x):
        fmap.set_state(x)
        return sim.velocity(total=False)

    # 1. laminar flow on the grid, by Newton from its equilibrium populations (a linear problem)
    sim.set_velocity(np.zeros(3))
    x_rest = fmap.state()
    x_start = state_of(np.zeros_like(laminar))
    scale = nrm(x_start - x_rest)                           # size of laminar flow in the state
    r = ecs.newton(fmap, x_start, steps, tol=args.tol * scale, max_iter=10, krylov_dim=args.krylov,
                   krylov_dim_min=5, trust_radius=10 * scale)
    x_lam = r.x                                             # the populations of laminar flow
    err = np.abs(velocity_of(x_lam)).max()
    print("laminar flow, Newton from its equilibrium: residuals / |laminar| " + " ".join(f"{h / scale:.2e}" for h in r.history))
    print(f"laminar flow: converged {r.success}, largest error of u = y: {err:.3e} U", flush=True)
    fmap.set_state(x_lam)
    sim.set_reference_state()         # from here on the state is the difference from laminar flow
    fmap = flow_map()
    zero = np.zeros(fmap.size())
    print(f"laminar flow as the reference state: |F(0)| = {nrm(ecs_host(fmap(zero, steps))):.1e}, "
          f"largest error of u = y {np.abs(velocity_of(zero)).max():.3e} U", flush=True)

    if args.laminar_stability:
        # modes without x and z: u and w decay like exp(-(n pi / 2)^2 t / Re), n = 1, 2, ...: the viscosity
        st = ecs.stability(fmap, zero, steps, n=args.laminar_stability, tol=1e-8, nconv=6, nmodes=1)
        lam = fmap.growth_rate(st.multiplier, steps) * per_unit
        print("laminar flow, leading eigenvalues per h/U (Ritz residual): " + ", ".join(
            f"{l.real:+.7f}{l.imag:+.5f}i ({e:.0e})" for l, e in zip(lam[:8], st.residual[:8])))
        print("    analytic, no x and z dependence: " + ", ".join(f"{-(n * np.pi / 2) ** 2 / re:+.7f} (twice)" for n in (1, 2, 3))
              + f"; one wave along z: {-((np.pi / 2) ** 2 + (2 * np.pi / lz) ** 2) / re:+.7f}", flush=True)
        return

    # 2. first guess
    ref = numbers_of_field(u_db, y_db, lx_db, lz_db)
    show("database field (spectral)        ", ref)
    u0 = to_cells(u_db, (nx, args.cells, nz))               # the database stores the fluctuation too
    on_cells = numbers_of_cells(u0 + laminar, d, lx, lz)
    show("database field on the cells      ", on_cells)
    yc = -1 + (2 * np.arange(args.cells) + 1) / args.cells
    if args.start:                                          # a state of this grid (total populations)
        x0 = np.load(args.start)["x"] - x_lam
    elif args.start_velocity:                               # the velocity of another grid
        file = np.load(args.start_velocity)
        coarse = file["u"]
        if "fluctuation" not in file:                       # a file of the first version: total velocity
            coarse[0] -= (-1 + (2 * np.arange(coarse.shape[2]) + 1) / coarse.shape[2])[None, :, None]
        x0 = state_of(np.moveaxis(resample(coarse, centres(nx), yc, centres(nz)), -1, 0))
    else:
        x0 = state_of(u0)
    size = nrm(x0)                                          # size of the difference from laminar flow

    # 3. symmetries of the first guess: shift-reflections s1, s2 of Gibson et al., the half-box
    # shift in x and z, s3 = s1 s2 (EQ9 to EQ11 have only this one), the point reflection
    # FlowMap.shift takes an FFT of every population, also for a shift by whole cells:
    # the half-box shifts are done by hand, on the state as an array (x, y, z, direction)
    grid = (nx, args.cells, nz, x0.size // (nx * args.cells * nz))

    def flip(axis):
        return lambda v: fmap.reflect(v, axis, same_boundaries=False)   # the two walls have different ids

    def half(axis):
        def f(v):
            xp = fmap.xp if not isinstance(v, np.ndarray) else np
            return xp.roll(v.reshape(grid), grid[axis] // 2, axis).reshape(-1)
        return f

    flip_x, flip_y, flip_z, half_x, half_z = flip(0), flip(1), flip(2), half(0), half(2)
    candidates = {"s1": lambda v: half_x(flip_z(v)),
                  "s2": lambda v: half_x(half_z(flip_x(flip_y(v)))),
                  "tau_xz": lambda v: half_x(half_z(v)),
                  "s3": lambda v: half_z(flip_x(flip_y(flip_z(v)))),
                  "sigma_xz": lambda v: flip_x(flip_y(flip_z(v)))}
    gens = {}
    xg = fmap.xp.asarray(x0)
    for name, g in candidates.items():
        miss = float(nrm(ecs_host(g(xg)) - x0)) / size
        print(f"symmetry {name}: |g x - x| / |x - laminar| = {miss:.2e}")
        if miss < 1e-6 and not (name == "s3" and {"s1", "s2"} <= set(gens)):   # s3 = s1 s2 is not independent
            gens[name] = g
    print("symmetries imposed: " + (", ".join(gens) or "none"), flush=True)

    def reflection(signs):
        """R = 2 P - 1, P the projection on the modes with g v = sign v for each symmetry."""
        def R(v):
            p = v
            for g, s in zip(gens.values(), signs):
                p = (p + s * g(p)) / 2
            return 2 * p - v
        return R if gens else None

    R = reflection([1] * len(gens))
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"eq{args.eq}_N{args.cells}"
    x, history, radius = x0, [], args.trust * size
    reuse = ecs.KrylovReuse(args.krylov_reuse) if args.krylov_reuse else 0
    for it in range(max(args.max_iter, 1)):                 # one Newton iteration per call: the state is kept
        r = ecs.newton(fmap, x, steps, tol=args.tol * size, max_iter=min(args.max_iter, 1), krylov_dim=args.krylov,
                       krylov_dim_min=10, trust_radius=radius, trust_radius_max=size, symmetry=R,
                       gmres_rel_tol=args.gmres_rel_tol, krylov_reuse=reuse, eps=args.eps)
        history += r.history if not history else r.history[1:]
        step, x = nrm(r.x - x), r.x
        radius = min(size, max(2 * step, 1e-4 * size))      # the next trust radius: twice the step taken
        np.savez(out / f"{tag}.npz", x=x + x_lam, u=velocity_of(x), fluctuation=True,
                 residual=r.residual / size, history=np.array(history) / size)
        print(f"Newton iteration {len(history) - 1}: residual / |x| {r.residual / size:.3e}, step / |x| "
              f"{step / size:.2e}, {time.time() - t0:.0f} s", flush=True)
        if r.success:
            break
    print(f"Newton: residuals / |x - laminar| " + " ".join(f"{h / size:.2e}" for h in history))
    print(f"Newton: converged {r.success}, {len(history) - 1} iterations, final residual "
          f"{r.residual / size:.3e} (tolerance {args.tol:g}), {time.time() - t0:.0f} s", flush=True)

    # 4. numbers of the converged state
    u = velocity_of(x)
    got = numbers_of_cells(u + laminar, d, lx, lz)
    show("converged state                  ", got)
    for name, v in (("the database field (spectral)", ref), ("the database field on the cells", on_cells)):
        print(f"difference from {name}: " + ", ".join(
            f"{k} {got[k] - v[k]:+.5f} ({100 * (got[k] / v[k] - 1):+.2f} %)" for k in v))
    print(f"field: |u - database field on the cells| / |database field - laminar| = "
          f"{nrm(u - u0) / nrm(u0):.4f}; I - D = {got['shear'] - got['dissipation']:+.5f}", flush=True)

    # the same on the points of the database field, with its quadrature (box stretched back)
    points = centres(u_db.shape[0]) - 0.5 / u_db.shape[0], y_db, centres(u_db.shape[2]) - 0.5 / u_db.shape[2]
    back = resample(u, *points)
    show("converged state on database points", numbers_of_field(back, y_db, lx_db, lz_db))
    first = resample(u0, *points)
    cc = clenshaw_curtis(len(y_db))
    l2 = lambda f: float(np.einsum("xyzi,y->", f ** 2, cc)) ** 0.5
    print(f"on the database points: |u - database| / |database| = {l2(back - u_db) / l2(u_db):.4f} "
          f"(first guess there and back: {l2(first - u_db) / l2(u_db):.4f})", flush=True)

    # 5. stability: one Arnoldi run per symmetry class (sign of the mode under each symmetry)
    if args.arnoldi:
        rows = ["class,real,imag,ritz_residual,density_share"]
        for signs in itertools.product((1, -1), repeat=len(gens)):
            t0 = time.time()
            st = ecs.stability(fmap, x, steps, n=args.arnoldi, tol=1e-6, nconv=args.nconv, nmodes=args.nconv,
                               symmetry=reflection(signs), project_neutral=True)
            lam = fmap.growth_rate(st.multiplier, steps) * per_unit
            rho = ecs.density_fraction(fmap, x + x_lam, st.modes)    # it reads the total populations
            name = " ".join(f"{g} {'+' if s > 0 else '-'}" for g, s in zip(gens, signs)) or "all modes"
            print(f"eigenvalues per h/U, class [{name}] ({time.time() - t0:.0f} s; Ritz residual, density share):")
            for i in range(min(args.nconv, len(lam))):
                share = f"{rho[i]:.3f}" if i < len(rho) else ""
                print(f"    {lam[i].real:+.6f} {lam[i].imag:+.6f}i   ({st.residual[i]:.1e}, {share})")
                rows.append(f"{name},{lam[i].real:.7f},{lam[i].imag:.7f},{st.residual[i]:.1e},{share}")
            print("", end="", flush=True)
            (out / f"{tag}_eigenvalues.csv").write_text("\n".join(rows) + "\n")
    print(f"total run time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--eq", type=int, default=1, help="number of the equilibrium (for the output names)")
    p.add_argument("--reference", required=True, help="folder with the database field (*.asc, *.geom)")
    p.add_argument("--cells", type=int, default=32, help="cells across the gap (even)")
    p.add_argument("--nx", type=int, help="cells along x (even; default: the nearest to the box of the database)")
    p.add_argument("--nz", type=int, help="cells along z (even)")
    p.add_argument("--device", default="auto")
    p.add_argument("--re", type=float, default=400.0, help="Reynolds number U h / nu")
    p.add_argument("--time", type=float, default=10.0, help="time of the flow map, h/U")
    p.add_argument("--lattice-velocity", type=float, default=0.1, help="wall speed in lattice units")
    p.add_argument("--collision", default="mrt")
    p.add_argument("--lattice", default="D3Q19")
    p.add_argument("--hrr-sigma", type=float, help="blending parameter of --collision hrr (solver default 0.995)")
    p.add_argument("--equilibrium", help="standard or corrected (D3Q19 only; with --collision trt or bgk)")
    p.add_argument("--window", type=float, default=2.0,
                   help="average the flow map over this many periods of the longest sound wave (0: plain flow map)")
    p.add_argument("--tol", type=float, default=1e-8, help="Newton residual / size of the difference from laminar")
    p.add_argument("--max-iter", type=int, default=25)
    p.add_argument("--krylov", type=int, default=150)
    p.add_argument("--gmres-rel-tol", type=float, default=None,
                   help="stop each linear solve at this relative residual (default: always --krylov vectors)")
    p.add_argument("--krylov-reuse", type=int, default=0,
                   help="Krylov directions kept from the earlier Newton iterations as a preconditioner (0: off)")
    p.add_argument("--eps", type=float, default=None,
                   help="size of the finite-difference perturbation (default: 1e-7 of the norm of the state)")
    p.add_argument("--arnoldi", type=int, default=60, help="Arnoldi steps per symmetry class (0: no stability)")
    p.add_argument("--nconv", type=int, default=8, help="eigenvalues wanted per class")
    p.add_argument("--trust", type=float, default=0.1, help="first trust radius / size of the difference from laminar")
    p.add_argument("--states", type=int, default=16, help="states in the average")
    p.add_argument("--verbose", action="store_true", help="print every GMRES step")
    p.add_argument("--laminar-stability", type=int, default=0,
                   help="only the laminar check and this many Arnoldi steps on laminar flow (a check of the viscosity)")
    p.add_argument("--start", help="start Newton from the state of an earlier run on this grid (*.npz)")
    p.add_argument("--start-velocity", help="start Newton from the velocity of an earlier run on another grid (*.npz)")
    p.add_argument("--tag", help="name of the output file (default eq<n>_N<cells>)")
    p.add_argument("--host-arrays", action="store_true", help="Krylov vectors in host memory, not on the GPU")
    p.add_argument("--out", default=".", help="folder for the converged state")
    main(p.parse_args())
