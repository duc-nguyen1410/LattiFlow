"""add_scalar(..., bounds=(lower, upper)): schemes that do not keep bounds by themselves do so with
flux-corrected transport. No value outside, with walls, inlets, diffusion and across level faces; the
total and a constant are kept; smooth waves that touch the bounds stay as accurate, and where nothing
would leave them the results are the same bits as without bounds."""
import numpy as np
import pytest

import lattiflow as lf
from test_fv_scalar import (EPS, _cells, _mixing_flow, _on, _outside, _solver, _values, every_device,
                            every_dim, every_grid, every_precision)

every_scheme = pytest.mark.parametrize("scheme", ["weno5", "fv-upwind3", "fv-centered2"])


def _add_both(s, scheme, diffusivity):
    """The scalar with the bounds [0, 1] and the same one without."""
    return s.add_scalar(diffusivity, scheme=scheme, bounds=(0, 1)), s.add_scalar(diffusivity, scheme=scheme)


@every_precision
@every_device
@every_scheme
@pytest.mark.parametrize("diffusivity", [1e-9, 0.01, "largest"])
@every_dim
@every_grid
def test_square_wave(grid, dim, diffusivity, scheme, device, precision):
    """In single precision round-off moves a constant by up to 128 eps in this stream, on the refined grid and
    without bounds: a part of the square leaves [0, 1] by no more than that."""
    n = {2: 48, 3: 32}[dim]
    box = {2: ((16, 16), (32, 32)), 3: ((16, 0, 0), (32, 16, 16))}[dim]
    s = _solver(grid, (n,) * dim, box, tau=0.8, device=device, precision=precision)
    largest = 1 / (4 * dim * (2 if grid == "refined" else 1))
    diffusivity = largest if diffusivity == "largest" else diffusivity
    i, free = _add_both(s, scheme, diffusivity)
    one = s.add_scalar(diffusivity, scheme=scheme)
    s.set_uniform(1.0, (0.07, 0.05, 0.03)[:dim])
    s.set_scalar(1.0, one)
    for k in (i, free):
        s.set_scalar(np.all([(x > n / 4) & (x < 3 * n / 4) for x in _cells(s.shape)], axis=0) * 1.0, k)
    worst = without = 0.0
    for _ in range({2: 25, 3: 2}[dim]):
        s.run(20)
        worst, without = np.maximum(worst, _outside(s, i)), np.maximum(without, _outside(s, free))
    drift = np.abs(_values(s, one) - 1).max() if precision == "single" else 0.0
    print(f"largest excursion {worst / EPS[precision]:.1f} eps, without bounds {without:.1e}, "
          f"a constant drifts by {drift / EPS[precision]:.1f} eps")
    assert worst < 20 * EPS[precision] + drift
    assert without > 1e-2 or scheme == "weno5" or diffusivity != 1e-9     # WENO5: 2e-6 along a grid line


@every_device
@every_scheme
@pytest.mark.parametrize("diffusivity", [1e-9, 1e-4, 1e-3])
@every_dim
def test_random_squares_across_levels(dim, diffusivity, scheme, device):
    """Fronts of every direction beside the level faces, as in test_fv_scalar.py."""
    shape = {2: (80, 80), 3: (48, 48, 32)}[dim]
    refine = {2: [((16, 16), (48, 64), 1), ((16, 16), (64, 48), 1), ((24, 24), (40, 40), 2)],
              3: [((16, 16, 0), (32, 48, 32), 1), ((16, 16, 0), (48, 32, 16), 1)]}[dim]
    fine, worst = {2: 4, 3: 2}[dim], 0.0
    for seed in range({2: 3, 3: 1}[dim]):
        rng = np.random.default_rng(seed)
        s = lf.Solver(shape, refine=refine, tau=0.8, device=device, precision="double")
        i = s.add_scalar(diffusivity, scheme=scheme, bounds=(0, 1))
        u = rng.normal(size=dim)
        s.set_uniform(1.0, u * rng.uniform(0.03, 0.125) / np.abs(u).sum())
        for size in {2: (1, 2, 3, 5, 8), 3: (2, 5)}[dim]:
            table = rng.integers(0, 2, [n * fine // size + 1 for n in shape]) * 1.0
            s.set_scalar(lambda *x, t=table, m=size: t[tuple(np.floor(c * fine / m).astype(int) for c in x)], i)
            for _ in range({2: 8, 3: 3}[dim]):
                s.run(int(rng.integers(1, 6)))
                worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS['double']:.1f} eps")
    assert worst < 20 * EPS["double"]


@every_precision
@every_device
@every_scheme
@pytest.mark.parametrize("diffusivity", [1e-9, 0.03])
@every_dim
@every_grid
def test_walls_and_a_sponge(grid, dim, diffusivity, scheme, device, precision):
    """Random cells of 0 and 1 in a sheared flow between walls at 0 and 1, with a block at 1 and a layer
    that relaxes to 0."""
    shape = (48, 32, 16)[:dim]
    s = _solver(grid, shape, ((16, 0, 0)[:dim], (32, 16, 16)[:dim]), tau=0.6, device=device,
                precision=precision)
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = s.add_boundary("wall", scalar=(0.0, 0.0))
    ids[:, -1] = s.add_boundary("wall", velocity=(0.1, 0.0, 0.0)[:dim], scalar=(1.0, 1.0))
    ids[34:38, 8:12] = s.add_boundary("wall", scalar=(1.0, 1.0))
    s.geometry = ids
    i, free = _add_both(s, scheme, diffusivity)
    s.set_sponge(_on(s, lambda x, *y: 0.02 * (x > 40)), velocity=(0.08, 0.03, 0.02)[:dim], scalars=(0.0, 0.0))
    s.set_uniform(1.0, (0.08, 0.03, 0.02)[:dim])
    for k in (i, free):
        s.set_scalar(np.random.default_rng(3).integers(0, 2, shape) * 1.0, k)
    worst = without = 0.0
    for _ in range({2: 50, 3: 6}[dim]):
        s.run(10)
        worst, without = np.maximum(worst, _outside(s, i)), np.maximum(without, _outside(s, free))
    print(f"largest excursion {worst / EPS[precision]:.1f} eps, without bounds {without:.1e}")
    assert worst < 20 * EPS[precision]
    assert without > 1e-4 or diffusivity > 0.01


@every_precision
@every_device
@every_scheme
@pytest.mark.parametrize("diffusivity", [1e-6, 0.03])
@every_dim
@every_grid
def test_walls_with_exchange_or_a_given_flux(grid, dim, diffusivity, scheme, device, precision):
    """The flow of test_fv_walls.py::test_bounds. Walls that exchange with 0 and with 1, weakly or strongly, take
    no value out of [0, 1]. A given flux is not held back: into the fluid it takes the scalar above 1 but never
    below 0, out of it below 0 but never above 1."""
    shape = (48, 32, 16)[:dim]
    s = _solver(grid, shape, ((16, 0, 0)[:dim], (32, 16, 16)[:dim]), tau=0.6, device=device,
                precision=precision)
    rules = dict(scalar_bc=["robin", "flux", "flux", "robin"])
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = s.add_boundary("wall", scalar=[0.0, 2e-3, -2e-3, 0.0], scalar_transfer=10.0, **rules)
    ids[:, -1] = s.add_boundary("wall", velocity=(0.1, 0.0, 0.0)[:dim], scalar=[1.0, 2e-2, -2e-2, 1.0],
                                scalar_transfer=0.01, **rules)
    ids[34:38, 8:12] = s.add_boundary("wall", scalar=[1.0, 1e-4, -1e-4, 1.0], scalar_transfer=1.0, **rules)
    s.geometry = ids
    s.set_uniform(1.0, (0.08, 0.03, 0.02)[:dim])
    for i in range(4):
        s.add_scalar(diffusivity, scheme=scheme, bounds=(0, 1) if i < 3 else None)
        s.set_scalar(np.random.default_rng(3).integers(0, 2, shape) * 1.0, i)
    low, high = np.zeros(4), np.ones(4)
    for _ in range({2: 50, 3: 6}[dim]):
        s.run(10)
        for i in range(4):
            c = _values(s, i)
            low[i], high[i] = np.minimum(low[i], c.min()), np.maximum(high[i], c.max())
    print(f"robin {low[0]:.1e} and 1 + {high[0] - 1:.1e} (without bounds {low[3]:.1e} and 1 + {high[3] - 1:.1e}), "
          f"flux in {low[1]:.1e} to {high[1]:.2f}, flux out {low[2]:.2f} to 1 + {high[2] - 1:.1e}")
    assert np.max([-low[0], -low[1], high[0] - 1, high[2] - 1]) < 20 * EPS[precision]
    assert high[1] > 1.01 and low[2] < -0.01            # the fluxes have acted
    assert max(-low[3], high[3] - 1) > 1e-4 or diffusivity > 0.01


@every_device
@every_scheme
@every_dim
@every_grid
def test_a_stream_that_hits_a_wall(grid, dim, scheme, device):
    """The flow starts at once and turns round, so that windows are split into parts (test_fv_scalar.py)."""
    shape, worst = {2: (48, 32), 3: (32, 16, 32)}[dim], 0.0
    fine = 2 if grid == "refined" else 1
    for seed in range({2: 20, 3: 4}[dim]):
        rng = np.random.default_rng(seed)
        s = _solver(grid, shape, ((16,) + (0,) * (dim - 1), (32,) + shape[1:]), tau=0.6, device=device,
                    precision="double")
        ids = np.zeros(shape, np.uint8)
        ids[..., 0], ids[..., -1] = s.add_boundary("wall", scalar=0.0), s.add_boundary("wall", scalar=1.0)
        s.geometry = ids
        i = s.add_scalar(1e-9, scheme=scheme, bounds=(0, 1))
        s.set_uniform(1.0, (0.0,) * (dim - 1) + (0.124 * (-1) ** seed,))
        table = rng.integers(0, 2, [n * fine for n in shape]) * 1.0
        s.set_scalar(_on(s, lambda *x, t=table: t[tuple(np.floor(c * fine).astype(int) for c in x)]), i)
        for _ in range(3):
            s.run(4 // fine)
            worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS['double']:.1f} eps")
    assert worst < 20 * EPS["double"]


@every_device
@every_scheme
@pytest.mark.parametrize("what", ["inlet", "body"])
@every_dim
@every_grid
def test_a_flow_that_speeds_up(grid, dim, what, scheme, device):
    """An inlet that brings the value 1 into fluid at rest; a stream that meets a body. The value 1 fills the
    channel in the end, and a constant drifts there by round-off, by up to 95 eps with the same schemes without
    bounds: hence the limit of test_constant_stays_constant."""
    shape = (48, 32, 16)[:dim]
    s = _solver(grid, shape, ((16, 0, 0)[:dim], (32, 16, 16)[:dim]), tau=0.6, device=device,
                precision="double")
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("free_slip")
    ids[0] = s.add_boundary("velocity", velocity=(0.12, 0.0, 0.0)[:dim], scalar=1.0)
    ids[-1] = s.add_boundary("outflow")
    if what == "body":
        ids[8:12, 8:24] = s.add_boundary("wall")
    s.geometry = ids
    i = s.add_scalar(1e-5, scheme=scheme, bounds=(0, 1))
    if what == "body":
        s.set_uniform(1.0, (0.12, 0.0, 0.0)[:dim])
        s.set_scalar(np.random.default_rng(4).integers(0, 2, shape) * 1.0, i)
    worst, windows = 0.0, {2: 100, 3: 40}[dim]
    for _ in range(windows):
        s.run(4)
        worst = np.maximum(worst, _outside(s, i))
    print(f"largest excursion {worst / EPS['double']:.1f} eps, mean {_values(s, i).mean():.2f}")
    assert worst < 100 * EPS["double"]
    assert _values(s, i).mean() > 0.2


def _errors_after_a_period(grid, shape, box, c0, u, steps, scheme, device):
    """Mean and largest error of a wave that has come back to its start, with bounds and without, and how far
    it left [0, 1] without."""
    s = _solver(grid, shape, box, tau=1.0, device=device, precision="double")
    both = _add_both(s, scheme, 1e-12)
    s.set_uniform(1.0, u)
    field = (lambda i: s.scalar(i)) if grid == "regular" else (lambda i: s.scalar(i, level=0))
    for i in both:
        s.set_scalar(_on(s, c0), i)
    start = field(both[0])
    s.run(steps)
    assert _outside(s, both[0]) < 20 * EPS["double"]
    errors = [np.abs(field(i) - start) for i in both]
    return np.array([(e.mean(), e.max()) for e in errors]), _outside(s, both[1])


@every_device
@pytest.mark.parametrize("scheme, order", [("weno5", 2.8), ("fv-upwind3", 1.9)])
@pytest.mark.parametrize("dim, along", [(2, (1, 0)), (2, (1, 1)), (3, (0, 0, 1))])
def test_order_of_a_wave_that_touches_the_bounds(dim, along, scheme, order, device):
    """A sine wave between 0 and 1: as accurate as without bounds, at its crests too. (Its first cells can lie
    on the bounds only in the limit of a fine grid; a square of the sine is flat there.)"""
    result = []
    for n in (32, 64):
        shape = tuple(n if a else 4 for a in along)

        def c0(*x):
            return np.sin(np.pi * sum(a * c for a, c in zip(along, x)) / n) ** 2

        result.append(_errors_after_a_period("regular", shape, None, c0, [0.1 * a for a in along], 10 * n, scheme,
                                             device)[0])
    orders = np.log2(result[0] / result[1])
    print(f"errors (mean, largest) with bounds {result[1][0]}, without {result[1][1]}; orders {orders[0]}")
    assert np.all(result[1][0] < 1.05 * result[1][1])
    assert orders[0].min() > order


@every_device
@every_scheme
def test_a_wave_across_the_level_faces_that_touches_the_bounds(scheme, device):
    """The interpolation between the levels takes the scalar out of the bounds beside the faces, by about its
    error there: the limiter takes that back and nothing more."""
    n = 128

    def c0(x, y):
        return np.sin(2 * np.pi * (x + y) / n) ** 2

    (bounded, free), outside = _errors_after_a_period("refined", (n, n), ((n // 4,) * 2, (3 * n // 4,) * 2), c0,
                                                      (0.1, 0.1), 5 * n, scheme, device)
    print(f"errors (mean, largest) with bounds {bounded}, without {free}, which is outside by {outside:.1e}")
    assert bounded[0] < 1.05 * free[0] and bounded[1] < free[1] + outside


@every_precision
@every_device
@every_scheme
@pytest.mark.parametrize("value", [0.7, 1.0, 0.0])
@pytest.mark.parametrize("dim, walls", [(2, True), (3, True)])
@every_grid
def test_constant_stays_constant(grid, dim, walls, value, scheme, device, precision):
    s = _mixing_flow(grid, dim, device, precision, walls)
    i = s.add_scalar(1e-3, scheme=scheme, bounds=(0, 1))
    s.set_scalar(value, i)
    s.run({2: 200, 3: 40}[dim])
    error = np.abs(_values(s, i) - value).max()
    print(f"largest change {error / EPS[precision]:.1f} eps")
    assert error < 100 * EPS[precision]


@every_device
@every_scheme
@pytest.mark.parametrize("walls", [False, True], ids=["periodic", "walls"])
@every_dim
def test_total_is_kept(dim, walls, scheme, device):
    s = _mixing_flow("regular", dim, device, "double", walls)
    i = s.add_scalar(1e-3, scheme=scheme, bounds=(0, 1))
    s.set_scalar(np.random.default_rng(5).integers(0, 2, s.shape) * 1.0, i)
    before, steps = s.total_scalar(i), {2: 1000, 3: 200}[dim]
    s.run(steps)
    drift = abs(s.total_scalar(i) / before - 1)
    print(f"relative change of sum(rho C) in {steps} steps: {drift:.1e}")
    assert drift < 1e-12


@every_device
@every_scheme
@every_dim
def test_total_is_kept_across_level_faces(dim, scheme, device):
    """In a uniform stream, as in test_fv_scalar.py."""
    shape = {2: (48, 48), 3: (32, 32, 32)}[dim]
    s = _solver("refined", shape, ((16, 16, 0)[:dim], (32, 32, 16)[:dim]), tau=0.8, device=device,
                precision="double")
    i = s.add_scalar(1e-3, scheme=scheme, bounds=(0, 1))
    s.set_uniform(1.0, {2: (0.07, 0.05), 3: (0.05, 0.04, 0.03)}[dim])
    s.set_scalar(np.random.default_rng(5).integers(0, 2, shape) * 1.0, i)
    before, steps = s.total_scalar(i), {2: 1000, 3: 60}[dim]
    s.run(steps)
    drift = abs(s.total_scalar(i) / before - 1)
    print(f"relative change of sum(rho C) in {steps} steps: {drift:.1e}")
    assert drift < 1e-12


@every_precision
@every_device
@every_scheme
@every_dim
@every_grid
def test_the_same_bits_where_nothing_is_limited(grid, dim, scheme, device, precision):
    """In one solver, so that both have the same time steps. On a GPU, "weno5" without bounds runs in the short
    form of the stage (weno_inner.hpp; FvStage), whose results are the same to round-off only."""
    s = _mixing_flow(grid, dim, device, precision, True)
    both = _add_both(s, scheme, 1e-3)
    for i in both:
        s.set_scalar(_on(s, lambda *x: 0.5 + 0.2 * np.sin(2 * np.pi * sum(x) / s.shape[0])), i)
    s.run(40)
    difference = np.abs(s.scalar(both[0]) - s.scalar(both[1])).max()
    print(f"largest difference {difference / EPS[precision]:.1f} eps")
    short = device == "gpu" and scheme == "weno5"
    assert difference == 0 or (short and difference < 20 * EPS[precision])


@every_device
@every_grid
def test_one_side_and_other_bounds(grid, device):
    """None leaves one side free. The limiter has no scale of its own: the bounds and the values times
    2^20 give the same bits, times 2^20."""
    s = _solver(grid, (48, 48), ((16, 16), (32, 32)), tau=0.8, device=device, precision="double")
    big = 2.0**20
    square = np.all([(x > 12) & (x < 36) for x in _cells(s.shape)], axis=0) * 1.0
    every = [s.add_scalar(1e-9, scheme="fv-upwind3", bounds=b) for b in ((0, 1), (0, None), (None, 1), (0, big))]
    s.set_uniform(1.0, (0.07, 0.05))
    for i in every:
        s.set_scalar(square * (big if i == every[-1] else 1), i)
    s.run(200)
    both, lower, upper, scaled = (_values(s, i) for i in every)
    eps = 20 * EPS["double"]
    assert -eps < both.min() and both.max() < 1 + eps
    assert -eps < lower.min() and lower.max() > 1.01
    assert upper.min() < -0.01 and upper.max() < 1 + eps
    assert np.array_equal(scaled, both * big)


@every_device
@every_grid
def test_values_outside_are_not_cut_off(grid, device):
    """A start outside the bounds, and a source: the total is what was put in."""
    s = _solver(grid, (48, 48), ((16, 16), (32, 32)), tau=0.8, device=device, precision="double")
    i, j = (s.add_scalar(1e-3, scheme="weno5", bounds=(0, 1)) for _ in range(2))
    s.set_uniform(1.0, (0.07, 0.05))
    square = np.all([(x > 12) & (x < 36) for x in _cells(s.shape)], axis=0) * 1.0
    s.set_scalar(1.5 * square, i)
    s.set_scalar(square, j)
    s.set_scalar_source(j, rate=1e-3)
    before = s.total_scalar(i), s.total_scalar(j)
    s.run(200)
    after = s.total_scalar(i), s.total_scalar(j)
    assert abs(after[0] / before[0] - 1) < 1e-12
    assert abs((after[1] - before[1]) / (0.2 * 48**2) - 1) < 1e-10
    assert 1 < _values(s, i).max() < 1.5 + 1e-14 and _values(s, i).min() > -1e-14
    assert 1.1 < _values(s, j).max() < 1.2 + 1e-12


@pytest.mark.parametrize("refine", [None, [((16, 16), (32, 32), 1)]], ids=["regular", "refined"])
def test_the_ways_to_give_them(refine):
    square = np.all([(x > 12) & (x < 36) for x in _cells((48, 48))], axis=0) * 1.0
    fields = []
    for options in ({"scheme": "weno5", "bounds": (0, 1)}, {"scheme": lf.FiniteVolume(lf.WENO(), bounds=(0, 1))},
                    {"scheme": "fv"}, {"scheme": "fv", "bounds": (0, 1)}, {"scheme": lf.FiniteVolume(bounds=(0, 1))},
                    {"scheme": "weno5"}, {"scheme": "weno5", "bounds": (None, None)}):
        s = lf.Solver((48, 48), refine=refine, tau=0.8, device="cpu", precision="double")
        i = s.add_scalar(1e-6, **options)
        s.set_uniform(1.0, (0.07, 0.05))
        s.set_scalar(square, i)
        s.run(40)
        fields.append(s.scalar(i))
    weno, same, fv, fv_a, fv_b, free, free_a = fields
    assert np.array_equal(weno, same) and not np.array_equal(weno, free)
    assert np.array_equal(fv, fv_a) and np.array_equal(fv, fv_b)     # "fv" keeps them by itself
    assert np.array_equal(free, free_a)

    s = lf.Solver((48, 48), refine=refine, device="cpu")
    for wrong, message in ((dict(bounds=(0, 1)), 'needs a finite-volume scheme'),
                           (dict(scheme="weno5", bounds=(1, 0)), "must be below"),
                           (dict(scheme="weno5", bounds=(1, 1)), "must be below"),
                           (dict(scheme="weno5", bounds=(0, np.nan)), "must be below"),
                           (dict(scheme="weno5", bounds=0), "two numbers"),
                           (dict(scheme="weno5", bounds=(0, 1, 2)), "two numbers"),
                           (dict(scheme=lf.FiniteVolume(bounds=(0, 1)), bounds=(0, 1)), "give them once")):
        with pytest.raises(ValueError, match=message):
            s.add_scalar(1e-3, **wrong)
    assert s.num_scalars == 0
    with pytest.raises(ValueError, match="must be below"):
        lf.FiniteVolume(bounds=(1, 0))


@pytest.mark.parametrize("refine", [None, [((0.25, 0.25), (0.75, 0.75), 1)]], ids=["regular", "refined"])
def test_simulation(refine):
    """In the unit of the scalar: salinity between 34 and 36."""
    sim = lf.Simulation(size=(1.0, 1.0), length=1.0, cells=64, velocity=1.0, viscosity=2e-3, density=1.0,
                        periodic=(True, True), lattice_velocity=0.05, device="cpu", refine=refine)
    sim.add_scalar(1e-6, name="S", scheme="weno5", bounds=(34, 36))
    sim.add_scalar(1e-6, name="free", scheme="weno5")
    sim.set_velocity(lambda x, y: np.stack([np.sin(2 * np.pi * y), np.sin(2 * np.pi * x)]))
    for name in ("S", "free"):
        sim.set_scalar(lambda x, y: 34 + 2.0 * (np.hypot(x - 0.4, y - 0.5) < 0.2), name)
    sim.run(steps=400)
    S, free = sim["S"], sim["free"]
    assert S.min() > 34 - 1e-12 and S.max() < 36 + 1e-12
    assert free.max() > 36 + 1e-6
    assert abs(S.mean() / free.mean() - 1) < 1e-4
    assert np.abs(S - free).max() < 0.2
