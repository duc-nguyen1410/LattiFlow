"""Shared set-up of the ECS guide checks (docs/ecs-guide.md): a 2D
Rayleigh-Benard box, as examples/ecs_onset.py and ecs_rbc_validation.py.

Box 2H x H fluid cells between a hot wall (T = 1, below) and a cold wall
(T = 0, above), periodic in x, Pr = 1 (kappa = nu), tau = 0.8 (nu = 0.1).
The walls are half-way bounce-back, so the fluid layer is exactly H cells
deep and the box length 2H gives the horizontal wavenumber k = pi / H.
Ra = g beta dT H^3 / (nu kappa) is set through gravity (beta = 1, dT = 1).
"""
import numpy as np

OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}


def device():
    import lattiflow
    return "gpu" if lattiflow.gpu_available() else "cpu"


def box(ra, H=16, tau=0.8, precision="double", noise=0.0, seed=3, dev=None):
    """Solver of the box at Rayleigh number ra; the temperature starts from the
    conduction profile plus `noise` times a Gaussian random field."""
    import lattiflow
    nx, ny = 2 * H, H + 2
    s = lattiflow.Solver((nx, ny), tau=tau, device=dev or device(), precision=precision)
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((nx, ny), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)   # kappa = nu: Pr = 1
    set_ra(s, ra, H)
    rng = np.random.default_rng(seed)
    s.set_scalar(np.linspace(1, 0, ny)[None, :] + noise * rng.standard_normal((nx, ny)))
    return s


def set_ra(s, ra, H=16):
    """Gravity for Rayleigh number ra (Ra = g H^3 / (nu kappa) with beta dT = 1)."""
    s.gravity = (0.0, -ra * s.viscosity ** 2 / H ** 3)


def diffusive_time(s, H=16):
    """H^2 / kappa in time steps."""
    return H * H / s.viscosity


def nusselt(s):
    """Nu = 1 + <v T> H / kappa over the fluid cells (dT = 1, kappa = nu)."""
    H = s.shape[1] - 2
    v, T = s.velocity()[1][:, 1:-1], s.scalar()[:, 1:-1]
    return 1 + np.mean(v * T) * H / s.viscosity
