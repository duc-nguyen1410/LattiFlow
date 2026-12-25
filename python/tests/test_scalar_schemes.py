"""The schemes of a scalar: add_scalar(..., scheme=...) with a name or a lf.FiniteVolume. Each of
them against its formula in NumPy, stable without diffusion, on the regular and the refined grid;
checkpoints; what is refused. The promises of the default scheme: test_fv_scalar.py."""
import numpy as np
import pytest

import lattiflow as lf

SCHEMES = {
    "fv": lf.FiniteVolume(),
    "fv-minmod": lf.FiniteVolume(lf.MUSCL(limiter="minmod")),
    "weno5": lf.FiniteVolume(advection=lf.WENO()),
    "fv-upwind3": lf.FiniteVolume(lf.UpwindBiased()),
    "fv-upwind1": lf.FiniteVolume(lf.UpwindBiased(order=1)),
    "fv-centered2": lf.FiniteVolume(lf.Centered()),
}
DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
every_device = pytest.mark.parametrize("device", DEVICES)
every_scheme = pytest.mark.parametrize("name", SCHEMES)
BOX = ((16, 16), (32, 32), 1)


def _stream(name, refine=None, shape=(48, 48), diffusivity=1e-3, velocity=(0.07, 0.05), seed=1, device="cpu"):
    """Random values of 0 to 1 in a uniform stream."""
    s = lf.Solver(shape, tau=0.8, device=device, precision="double", refine=refine)
    s.add_scalar(diffusivity, scheme=name)
    s.set_uniform(1.0, velocity)
    s.set_scalar(np.random.default_rng(seed).random(shape))
    return s


@every_scheme
@pytest.mark.parametrize("refine", [None, [BOX]], ids=["regular", "refined"])
def test_an_object_is_the_scheme_of_that_name(name, refine):
    a, b = _stream(name, refine), _stream(SCHEMES[name], refine)
    if refine is None:
        assert a.scalar_scheme(0) == b.scalar_scheme(0) == name
    a.run(20), b.run(20)
    assert np.array_equal(a.scalar(0), b.scalar(0))


def test_defaults_and_mistakes():
    assert lf.FiniteVolume() == lf.FiniteVolume(advection=lf.MUSCL(limiter="van_albada"), bounds=None)
    s = lf.Solver((16, 16), device="cpu")
    assert s.scalar_scheme(s.add_scalar(1e-3)) == "lattice"
    for wrong in ("muscl", lf.MUSCL(), None):
        with pytest.raises(ValueError, match="'lattice', 'weno5', 'fv' or a lf.FiniteVolume"):
            s.add_scalar(1e-3, scheme=wrong)
    with pytest.raises(ValueError, match="'van_albada' or 'minmod'"):
        lf.MUSCL(limiter="superbee")
    with pytest.raises(ValueError, match="order must be 5"):
        lf.WENO(order=3)
    with pytest.raises(ValueError, match="order must be 3 or 1"):
        lf.UpwindBiased(order=5)
    with pytest.raises(ValueError, match="order must be 2"):
        lf.Centered(order=4)
    with pytest.raises(TypeError, match="advection must be"):
        lf.FiniteVolume(advection="weno5")
    with pytest.raises(NotImplementedError, match="not available yet"):
        lf.FiniteVolume(lf.WENO(), bounds=(0, 1))


# ---- the formulas, written a second time ------------------------------------------------------------

def _van_albada(b, c, d):
    p, q = c - b, d - c
    s = np.where(p * q > 0, 2 * p * q / np.maximum(p**2 + q**2, 1e-300), 0)
    return c + s / 4 * ((1 - s / 3) * p + (1 + s / 3) * q)


def _minmod(b, c, d):
    p, q = c - b, d - c
    return c + np.where(p * q > 0, np.sign(p) * np.minimum(abs(p), abs(q)), 0) / 2


FACES = {"fv": (_van_albada, 2), "fv-minmod": (_minmod, 2),
         "fv-upwind3": (lambda b, c, d: (-b + 5 * c + 2 * d) / 6, 2),
         "fv-upwind1": (lambda b, c, d: c, 2), "fv-centered2": (lambda b, c, d: (c + d) / 2, 3)}


@pytest.mark.parametrize("dim, axis", [(2, 0), (2, 1), (3, 2)])
@pytest.mark.parametrize("velocity", [0.06, -0.06])
@pytest.mark.parametrize("name", FACES)
@every_device
def test_formula(device, name, velocity, dim, axis):
    """Windows of 5 steps along one axis: face values from the upwind side, two or three stages."""
    face, stages = FACES[name]
    n, m, D = 40, 5, 0.015 / dim                       # 2 m |u| + 4 dim m D = 0.9: one step per window

    def change(c):                                     # by the fluxes through the faces i + 1/2
        up = np.roll(c, -1)
        cf = face(np.roll(c, 1), c, up) if velocity > 0 else face(np.roll(c, -2), up, c)
        f = m * velocity * cf - m * D * (up - c)
        return np.roll(f, 1) - f

    c = c0 = np.random.default_rng(2).random(n)
    for _ in range(4):
        c1 = c + change(c)
        if stages == 2:
            c = (c + c1 + change(c1)) / 2
        else:
            c2 = (3 * c + c1 + change(c1)) / 4
            c = (c + 2 * (c2 + change(c2))) / 3

    shape, u = [4] * dim, [0.0] * dim
    shape[axis], u[axis] = n, velocity
    s = lf.Solver(shape, tau=0.8, device=device, precision="double")
    s.add_scalar(D, scheme=name)
    s.fv_window = m
    s.set_uniform(1.0, u)
    line = [1] * dim
    line[axis] = n
    s.set_scalar(np.broadcast_to(c0.reshape(line), shape).copy())
    s.run(4 * m)
    assert np.abs(s.scalar(0) - c.reshape(line)).max() < 1e-14
    assert np.abs(c - c0).max() > 0.1


@pytest.mark.parametrize("name", ["fv", "fv-minmod", "fv-upwind1"])
@pytest.mark.parametrize("dim", [2, 3])
def test_too_long_a_window_is_split(dim, name):
    """Schemes that keep the bounds make two steps if a window is too long for one."""
    result = []
    for m in (10, 5):
        s = _stream(name, shape=(24, 20, 16)[:dim], diffusivity=0.015 / dim, velocity=(0.03, -0.02, 0.01)[:dim])
        s.fv_window = m
        s.run(40)
        result.append(s.scalar(0))
    assert np.abs(result[0] - result[1]).max() < 1e-14


@pytest.mark.parametrize("name", ["fv-upwind3", "fv-upwind1", "fv-centered2"])
def test_stable_without_diffusion(name):
    """No wave grows (linear schemes: the sum of the squares does not either) in 1000 windows at the
    longest window of run(). Centred values with two stages would grow by a factor of 2e3 there."""
    s = _stream(name, shape=(40, 40), diffusivity=1e-9, velocity=(0.0624, 0.0624))
    assert s.fv_adaptive_window() == 4                 # 4 (0.0624 + 0.0624) = 0.499
    size = [np.square(s.scalar(0) - 0.5).sum()]
    for _ in range(4):
        s.run(1000)
        size.append(np.square(s.scalar(0) - 0.5).sum())
    print(size)
    assert np.all(np.diff(size) < 1e-12)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("diffusivity", ["none", "largest"])
@pytest.mark.parametrize("name", ["weno5", "fv"])
@every_device
def test_random_data_at_the_longest_window(device, name, diffusivity, dim):
    """Random cells of 0 and 1 in a stream where every cell moves at the largest speed: in the longest
    windows of run() they only get smoother, without diffusion and with the largest one."""
    m, courant = 4, 0.25 if name == "fv" and diffusivity == "largest" else 0.5
    D = 1e-9 if diffusivity == "none" else {"weno5": 1, "fv": 0.5}[name] / (4 * dim * m) * (1 - 1e-6)
    s = _stream(name, shape=(32, 32, 16)[:dim], diffusivity=D, device=device,
                velocity=(courant / (m * dim) * (1 - 1e-6),) * dim)
    assert s.fv_adaptive_window() == m
    s.set_scalar(np.random.default_rng(3).integers(0, 2, s.shape) * 1.0)
    size, outside = [s.scalar(0).std()], []
    for _ in range(5):
        s.run(40 * m)
        c = s.scalar(0)
        size.append(c.std())
        outside.append(max(c.max() - 1, -c.min()))
    print(f"standard deviation {size}, outside [0, 1] {outside}")
    assert np.all(np.diff(size) < 0) and max(outside) < (0.05 if name == "weno5" else 1e-14)


@every_scheme
@pytest.mark.parametrize("refine", [None, [BOX]], ids=["regular", "refined"])
@every_device
def test_constant_and_total(device, name, refine):
    s = _stream(name, refine, device=device)
    i = s.add_scalar(1e-3, scheme=name)
    s.set_scalar(0.7, i)
    before = s.total_scalar(0)
    s.run(400)
    assert np.abs(s.scalar(i) - 0.7).max() < 1e-13
    assert abs(s.total_scalar(0) / before - 1) < 1e-12


@pytest.mark.parametrize("name", ["fv-minmod", "fv-upwind1"])
@pytest.mark.parametrize("refine", [None, [BOX]], ids=["regular", "refined"])
@every_device
def test_limited_schemes_keep_the_bounds(device, name, refine):
    s = _stream(name, refine, diffusivity=1e-9, velocity=(0.0624, 0.0624), device=device)
    s.set_scalar(np.random.default_rng(3).integers(0, 2, s.shape) * 1.0)
    for _ in range(100):
        s.run(4)
        assert s.scalar(0).min() > -1e-14 and s.scalar(0).max() < 1 + 1e-14


@every_scheme
def test_checkpoint_of_a_refined_grid(name, tmp_path):
    """Goes on with the same bits; only into a solver with the same schemes."""
    path = str(tmp_path / "s.lfc")
    a = _stream(name, [BOX])
    a.run(24), a.save_checkpoint(path), a.run(24)
    b = _stream(name, [BOX], seed=2)
    b.load_checkpoint(path), b.run(24)
    assert np.array_equal(a.scalar(0), b.scalar(0))
    other = _stream("fv-minmod" if name == "fv" else "fv", [BOX])
    with pytest.raises(RuntimeError, match="scalar schemes"):
        other.load_checkpoint(path)


def test_letters_of_the_schemes_in_a_checkpoint(tmp_path):
    """Files of 0.3.x have l and w: the letters must stay."""
    s = lf.RefinedSolver((32, 32), device="cpu")
    for scheme in ("weno5", "lattice", "fv"):
        s.add_scalar(1e-3, scheme=scheme)
    s.build()
    s.save_checkpoint(str(tmp_path / "s.lfc"))
    data = (tmp_path / "s.lfc").read_bytes()
    after = data[data.index(b"scalar schemes") + len(b"scalar schemes"):][:16]
    assert b"wlm" in after


@pytest.mark.parametrize("refine", [None, [((0.25, 0.25), (0.75, 0.75), 1)]], ids=["regular", "refined"])
def test_simulation(refine):
    """The front end in physical units: a sharp blob of dye keeps its bounds and its amount."""
    sim = lf.Simulation(size=(1.0, 1.0), length=1.0, cells=64, velocity=1.0, viscosity=2e-3, density=1.0,
                        periodic=(True, True), lattice_velocity=0.05, device="cpu", refine=refine)
    sim.add_scalar(1e-6, name="dye", scheme="fv")
    sim.add_scalar(1e-6, name="sharp", scheme=lf.FiniteVolume(lf.WENO()))
    sim.set_velocity(lambda x, y: np.stack([np.sin(2 * np.pi * y), np.sin(2 * np.pi * x)]))
    for name in ("dye", "sharp"):
        sim.set_scalar(lambda x, y: (np.hypot(x - 0.4, y - 0.5) < 0.2) * 1.0, name)
    sim.run(steps=400)
    dye, sharp = sim["dye"], sim["sharp"]
    assert dye.min() > -1e-14 and dye.max() < 1 + 1e-14
    assert sharp.max() > 1 + 1e-6                      # WENO5 does not keep them
    assert abs(dye.mean() / sharp.mean() - 1) < 1e-3
    assert np.abs(dye - sharp).max() < 0.5


def test_exact_coherent_structures_take_it_on_a_uniform_grid():  # test_ecs_weno.py
    from lattiflow import ecs
    assert ecs.FlowMap(_stream(lf.FiniteVolume(lf.Centered()), None)).fv_window > 0
    with pytest.raises(NotImplementedError, match="fv"):
        ecs.FlowMap(_stream("fv", [BOX]))
