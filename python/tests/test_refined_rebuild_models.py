"""What new blocks get beyond density and velocity, for every collision model: the second and third
moments have their own factors from level to level, with LES those of the cell. As in
test_refined_rebuild.py with the compiled class, ``solver._c.rebuild(boxes)``."""
from types import SimpleNamespace

import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
LATTICES = ["D2Q9", "D3Q19", "D3Q27"]
MODELS = {"bgk": {}, "trt": dict(collision="trt"), "mrt": dict(collision="mrt"), "hrr": dict(collision="hrr"),
          "les": dict(smagorinsky=0.3), "trt-les": dict(collision="trt", smagorinsky=0.3)}
N, U = 16, 0.1

pytestmark = pytest.mark.filterwarnings("ignore::lattiflow.ExperimentalWarning")


def rebuild(s, level):
    """This level in the whole domain."""
    s._c.rebuild([((0.0,) * 3, tuple(map(float, s.shape)) + (0.0,) * (3 - s.dim), level)])


def shear(lattice, device, model):
    """The steady flow between a wall at rest (y < 1) and one that moves (y > N - 1)."""
    D = 2 if lattice == "D2Q9" else 3
    s = lf.RefinedSolver((N,) * D, lattice=lattice, tau=0.8, device=device, **MODELS[model])
    rest, moving = s.add_boundary("wall"), s.add_boundary("wall", velocity=(U,) + (0.0,) * (D - 1))
    s.build(geometry=lambda x, y, *z: np.where(y < 1, rest, np.where(y > N - 1, moving, 0)).astype(np.uint8))
    s.set_fields(1.0, lambda x, y, *z: (line(y),) + (0 * y,) * (D - 1))
    s.run(8000)
    return s


def line(y):
    return U * (y - 1) / (N - 2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model, lattice", [(m, x) for m in MODELS for x in LATTICES if (m, x) != ("mrt", "D3Q27")])
def test_shear_flow(device, lattice, model):
    """It is linear on every level, with the stress of the viscosity there (LES: also that of the
    eddies of its cells). So other levels in the whole domain change nothing: to round-off, or, with
    MRT and LES, up to what a wall changes in their profile without new blocks."""
    s = shear(lattice, device, model)
    limit = {"mrt": 2e-4 if s.dim == 2 else 2e-5, "les": 1e-6, "trt-les": 3e-6}.get(model, 1e-12)
    kicks = []
    for level in (1, 0, 2, 1, 0):
        rebuild(s, level)
        n = 2 ** level
        y = (np.arange(n * N) + 0.5) / n
        for steps in (0, 1, 3, 10):
            s.run(steps)
            u = np.moveaxis(s.velocity()[0], 1, -1)
            assert u.shape == (n * N,) * s.dim
            kicks.append(np.abs(u - line(y))[..., n:-n].max() / U)
    print(model, lattice, [f"{k:.0e}" for k in kicks])
    assert np.max(kicks) < limit


class Moments:
    """Raw moments before the collision, on one level, and what the collision model makes of them."""

    def __init__(self, lattice, tau0, trt, cs):
        D = self.D = 2 if lattice == "D2Q9" else 3
        self.tau0, self.trt, self.cs = tau0, trt, cs
        # The velocities c_i in the order of the lattice: in a uniform flow u the populations of
        # c_i and -c_i differ by 6 w_i c_i . u.
        s = lf.Solver((N,) * D, lattice=lattice, tau=tau0, device="cpu", refine=[])

        def populations(u):
            s.set_fields(1.0, tuple(u))
            return s.populations()[(0,) * D]
        self.c = [np.sign(np.round(populations(u) - populations(-u), 9)) for u in 0.1 * np.eye(D)]
        self.second = [(a, b) for a in range(D) for b in range(a, D)]
        self.third = [(a, b, b) for a in range(D) for b in range(D) if a != b] + ([(0, 1, 2)] if D == 3 else [])

    def split(self, m):
        """Density, momentum, and the second and third moments beyond the equilibrium."""
        rho, j = m[0], m[1:1 + self.D]
        p = m[1 + self.D:][:len(self.second)] - [(a == b) * rho / 3 + j[a] * j[b] / rho for a, b in self.second]
        q = m[1 + self.D + len(self.second):] - [(b == c) * j[a] / 3 for a, b, c in self.third]
        return rho, j, p, q

    def join(self, rho, j, p, q):
        p = p + [(a == b) * rho / 3 + j[a] * j[b] / rho for a, b in self.second]
        q = q + [(b == c) * j[a] / 3 for a, b, c in self.third]
        return np.concatenate([[rho], j, p, q])

    def tau(self, level):
        return 2 ** level * (self.tau0 - 0.5) + 0.5

    def odd(self, level, tau):
        """tau of the odd moments: Lambda = 3/16, less where tau is near 1/2 (docs/algorithms/collision.md)."""
        if not self.trt:
            return tau
        x = self.tau(level) - 0.5
        return 0.5 + min(3 / 16, x * (0.1 + 20 * x)) / (tau - 0.5)

    def eddies(self, level, rho, p):
        """tau with the eddy viscosity (Cs dx)^2 |S| of the cell, |S| from its stress."""
        size = np.sqrt(sum((1 + (a != b)) * v ** 2 for (a, b), v in zip(self.second, p)))
        return (self.tau(level) + np.sqrt(self.tau(level) ** 2 + 18 * 2 ** 0.5 * self.cs ** 2 * size / rho)) / 2

    def read(self, s, level):
        """From the populations of a solver, which are those after the collision."""
        f = np.moveaxis(s.populations(), -1, 0)
        c = self.c
        weight = [np.ones(len(f)), *c, *(c[a] * c[b] for a, b in self.second), *(c[a] * c[b] * c[d] for a, b, d in self.third)]
        rho, j, p, q = self.split(np.tensordot(np.array(weight), f, 1))
        tau0 = self.tau(level)
        size = np.sqrt(sum((1 + (a != b)) * v ** 2 for (a, b), v in zip(self.second, p)))
        # |P*| = (1 / tau - 1) |P| and tau (tau - tau0) = K |P|, for tau < 1
        tau = ((1 + tau0) - np.sqrt((1 - tau0) ** 2 - 18 * 2 ** 0.5 * self.cs ** 2 * size / rho)) / 2
        return self.join(rho, j, p / (1 - 1 / tau), q / (1 - 1 / self.odd(level, tau)))

    def collided(self, m, level):
        rho, j, p, q = self.split(m)
        tau = self.eddies(level, rho, p)
        return SimpleNamespace(rho=rho, j=j, second=(1 - 1 / tau) * p, third=(1 - 1 / self.odd(level, tau)) * q)

    def recursive(self, m):
        """The third moments that HRR makes from the others after the collision (Malaspinas 2015)."""
        u, stress = m.j / m.rho, dict(zip(self.second, m.second))

        def third(a, b, d):
            p = [stress[tuple(sorted(pair))] for pair in ((b, d), (a, d), (a, b))]
            return m.rho * u[a] * u[b] * u[d] + u[a] * p[0] + u[b] * p[1] + u[d] * p[2]
        # D3Q19 has no velocity along x, y and z at once
        return np.array([third(a, b, d) * np.any(self.c[a] * self.c[b] * self.c[d]) for a, b, d in self.third])

    def change(self, m, s, t):
        """In units of level t: a part beyond the equilibrium is as tau dx times the velocity
        gradient, and an eddy viscosity as the size of the cell."""
        rho, j, p, q = self.split(m)
        r, tau_s = 2.0 ** (s - t), self.eddies(s, rho, p)
        tau_t = self.tau(t) + r * (tau_s - self.tau(s))
        return self.join(rho, j, r * tau_t / tau_s * p, r * self.odd(t, tau_t) / self.odd(s, tau_s) * q)


def finer(a):
    """Values on cells half the size: with the slopes between the neighbours on both sides."""
    out = a
    for axis in range(a.ndim):
        out = out.repeat(2, axis)
    for axis in range(a.ndim):
        slope = (np.roll(a, -1, axis) - np.roll(a, 1, axis)) / 2
        for other in range(a.ndim):
            slope = slope.repeat(2, other)
        out = out + slope * np.tile([-0.25, 0.25], a.shape[axis]).reshape([-1 if k == axis else 1 for k in range(a.ndim)])
    return out


def coarser(a):
    """Means over 2^D cells."""
    for axis in range(a.ndim):
        a = a.reshape(a.shape[:axis] + (-1, 2) + a.shape[axis + 1:]).mean(axis=axis + 1)
    return a


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("model", ["bgk", "trt", "hrr", "les", "trt-les"])
def test_every_moment(device, lattice, model):
    """The moments of new blocks, one by one: with the slopes of the coarser cells, then as the mean
    of the finer ones, each part times its factor."""
    tau0 = 0.55
    M = Moments(lattice, tau0, "trt" in model, MODELS[model].get("smagorinsky", 0.0))
    shape = (2 * N,) * 2 if M.D == 2 else (N,) * 3
    options = dict(MODELS[model], hrr_sigma=1.0) if model == "hrr" else MODELS[model]  # no finite differences
    s = lf.Solver(shape, lattice=lattice, tau=tau0, device=device, refine=[], **options)
    k = 2 * np.pi / N

    def flow(x, y, z=0.0):
        u = (0.03 + 0.02 * np.sin(k * y + 1) + 0.02 * np.sin(k * z), 0.01 + 0.02 * np.sin(k * x + 2) + 0.01 * np.cos(k * z),
             0.02 * np.sin(k * x) + 0.015 * np.cos(k * y))
        return u[:M.D]

    s.set_fields(1.0, flow)
    s.run(20)
    changes = ((0, 1, finer), (1, 2, finer), (2, 1, coarser), (1, 0, coarser))
    for old, new, resample in changes if M.D == 2 else (changes[0], changes[-1]):
        before = M.read(s, old)
        rebuild(s, new)
        expected = M.collided(M.change(np.array([resample(a) for a in before]), old, new), new)
        if model == "hrr":
            expected.third = M.recursive(expected)
        got = M.collided(M.read(s, new), new)
        for part in ("rho", "j", "second", "third"):
            a, b = getattr(got, part), getattr(expected, part)
            assert np.abs(a - b).max() < 1e-13, (old, new, part, np.abs(a - b).max(), np.abs(b).max())
        assert np.abs(expected.third).max(axis=tuple(range(1, M.D + 1))).min() > (1e-7 if lattice != "D3Q19" else -1)
        s.run(2)
