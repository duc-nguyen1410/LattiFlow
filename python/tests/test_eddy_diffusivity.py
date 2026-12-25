"""Eddy diffusivity of a scalar with the Smagorinsky model, add_scalar(..., turbulent_prandtl=Pr_t):
the scalar diffuses with D + nu_t / Pr_t, where nu_t = (Cs dx)^2 |S| is the eddy viscosity that the flow
has in the same cell. Two exact solutions test it:

- uniform shear S between moving walls: |S| = S, so nu_t is constant, and a wave of the scalar across
  the shear decays at the rate (D + nu_t / Pr_t) k^2;
- D = nu and Pr_t = 1: in a parallel flow u_x(y, z, t) the scalar and u_x obey the same equation, so a
  scalar that starts as u_x stays u_x, however nu_t changes in space and time.

The grid is refined at a constant physical filter width and with time steps of the order dx^2: nu, D and
nu_t are the same in lattice units on every grid, and Cs is large."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])

every_device = pytest.mark.parametrize("device", DEVICES)
every_scheme = pytest.mark.parametrize("scheme", ["lattice", "fv", "weno5"])


def _solver(shape, box, **options):
    """The regular grid (box None), or one with cells of half the size in the box (lo, hi)."""
    return lf.Solver(shape, refine=None if box is None else [(*box, 1)], precision="double", **options)


def _on(s, f):
    """The function f(x, y[, z]) of the cell centres in the form that the solver takes for a field."""
    if isinstance(s, lf.RefinedSolver):
        return f
    return f(*np.meshgrid(*[np.arange(n) + 0.5 for n in s.shape], indexing="ij"))


def _centres(s, field):
    """Coordinates of the cell centres of an output field, in cells of the coarsest level."""
    return np.meshgrid(*[(np.arange(m) + 0.5) * n / m for m, n in zip(field.shape, s.shape)], indexing="ij")


def _channel(s, speed, **scalar):
    """Walls at the two ends of the y axis that move along x with -speed and +speed."""
    ids = np.zeros(s.shape, np.uint8)
    for j, u in ((0, -speed), (-1, speed)):
        ids[:, j] = s.add_boundary("wall", velocity=(u, 0.0, 0.0)[:s.dim], **scalar)
    s.geometry = ids


@every_device
@every_scheme
@pytest.mark.parametrize("grid, dim", [("regular", 2), ("regular", 3), ("fine", 2), ("fine", 3)])
def test_wave_across_uniform_shear(grid, dim, scheme, device):
    """2D: cos(pi (y - 1) / H) between insulated walls; 3D: cos(2 pi z / n), periodic. "fine": every
    cell is one of level 1, half as large, and so is the filter width of the model."""
    nu, nu_t, D, prandtl = 0.02, 0.01, 0.005, 0.5
    errors, sizes = [], (16, 32, 64) if (grid, dim) != ("fine", 3) else (16, 32)
    for n in sizes:
        shape = (4 if grid == "regular" else 16,) + ((n,) if dim == 2 else (16, n))
        H, shear, dx = shape[1] - 2, 0.0125 * (16 / n) ** 2, 1.0 if grid == "regular" else 0.5
        s = _solver(shape, None if grid == "regular" else ((0,) * dim, shape), tau=0.5 + 3 * nu,
                    smagorinsky=np.sqrt(nu_t / shear) / dx, device=device)
        _channel(s, shear * H / 2)
        i = s.add_scalar(D, scheme=scheme, turbulent_prandtl=prandtl)
        s.set_fields(_on(s, lambda x, *_: 1.0 + 0 * x),
                     _on(s, lambda x, y, *z: np.stack([shear * (y - 1 - H / 2)] + [0 * x] * (dim - 1))))
        s.run(int(H**2 / (8 * (nu + nu_t))))    # the stress of the uniform shear is there
        k = np.pi / H if dim == 2 else 2 * np.pi / n

        def wave(*x):
            return np.cos(k * (x[1] - 1 if dim == 2 else x[2]))

        s.set_scalar(_on(s, lambda *x: 1 + wave(*x)), i)

        def amplitude():
            c = s.scalar(i)
            x = _centres(s, c)
            inside = (x[1] > 1) & (x[1] < H + 1)
            return 2 * ((c - 1) * wave(*x))[inside].mean()

        s.run(3 * n)
        start, steps = amplitude(), int(0.3 / ((D + nu_t / prandtl) * k**2))
        s.run(steps)
        errors.append(np.log(start / amplitude()) / (steps * k**2) / (D + nu_t / prandtl) - 1)
    h = np.array(sizes) - (2 if dim == 2 else 0)
    order = np.log(np.abs(errors[:-1]) / np.abs(errors[1:])) / np.log(h[1:] / h[:-1])
    print(f"relative error of the diffusivity {np.array(errors)}, order {order}")
    assert order.min() > 1.8
    assert abs(errors[-1]) < 0.005
