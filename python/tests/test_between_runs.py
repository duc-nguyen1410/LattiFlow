"""A change of an input between two calls of run(): the outputs are those of the step that is done until the
next step, on both grids, and a state that was just set is the same however it was reached."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
SHAPE = (32, 32)
BOX = [((8, 8), (24, 24), 1)]
GRIDS = {"regular": {}, "one level": dict(refine=[]), "two levels": dict(refine=BOX)}


def zone(s):
    s.zone = s.add_porous(0.5, 4.0, forchheimer=0.5)
    ids = s.geometry
    ids[:, 12:20] = s.zone
    s.geometry = ids


def field(s, value):
    return np.full(s.shape, value)


# name -> (what the solver has at the start, the change)
CHANGES = {
    "porous": (zone, lambda s: s.update_porous(s.zone, 0.4, 2.0, forchheimer=0.0)),
    "tau": (lambda s: None, lambda s: s.set_tau(0.7)),
    "brinkman": (lambda s: s.set_brinkman(field(s, 0.01)), lambda s: s.set_brinkman(field(s, 0.05))),
    "body force": (lambda s: None, lambda s: setattr(s, "body_force", (-1e-4, 1e-4))),
    "force field": (lambda s: s.set_body_force_field(np.full((2, *s.shape), 1e-5)),
                    lambda s: s.set_body_force_field(np.full((2, *s.shape), -1e-4))),
    "force formula": (lambda s: s.set_body_force_field(lf.formula(lambda u, v: (1e-5 - 0.01 * u, -0.01 * v))),
                      lambda s: s.set_body_force_field(lf.formula(lambda u, v: (-1e-4 - 0.1 * u, -0.1 * v)))),
    "gravity": (lambda s: None, lambda s: setattr(s, "gravity", (0.0, -5e-3))),
    "buoyancy": (lambda s: None, lambda s: s.set_buoyancy(0, 0.5, 0.2)),
    "viscosity": (lambda s: s.set_viscosity(lambda y: 0.05 + 0.002 * y),
                  lambda s: s.set_viscosity(lambda y: 0.1 - 0.002 * y)),
    "sponge": (lambda s: s.set_sponge(field(s, 0.01)), lambda s: s.set_sponge(field(s, 0.1), velocity=(0.05, 0.0))),
    "drag": (lambda s: s.set_drag(0.01), lambda s: s.set_drag(0.1)),
}


def channel(device, grid, start, **kw):
    """Forced channel with a buoyant scalar; walls at the first and last row."""
    s = lf.Solver(SHAPE, tau=0.8, device=device, precision="double", **GRIDS[grid], **kw)
    wall = s.add_boundary("wall")
    ids = np.zeros(SHAPE, dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.add_scalar(0.05, expansion=0.1)
    start(s)
    s.body_force = (1e-5, 0.0)
    s.gravity = (0.0, -1e-3)
    s.set_uniform(1.0, (0.02, 0.0))
    x = (np.arange(SHAPE[0]) + 0.5)[:, None]
    s.set_scalar(1 + 0.5 * np.sin(2 * np.pi * x / SHAPE[0]) * np.ones(SHAPE), 0)
    return s, wall


def outputs(s, wall):
    out = [s.density(), s.velocity(), s.scalar(0), np.hstack(s.boundary_force(wall))]
    if hasattr(s, "zone"):
        out.append(np.hstack(s.boundary_force(s.zone)))
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("what", CHANGES)
def test_outputs_stay_those_of_the_last_step(device, grid, what):
    start, change = CHANGES[what]
    s, wall = channel(device, grid, start)
    s.run(20)
    before = outputs(s, wall)
    change(s)
    after = outputs(s, wall)
    assert max(np.abs(a - b).max() for a, b in zip(before, after)) < 1e-15
    s.run(20)
    other, _ = channel(device, grid, start)  # the change acts from the next step on
    other.run(40)
    assert np.abs(s.velocity() - other.velocity()).max() > 1e-6
    assert np.isfinite(s.velocity()).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
def test_two_changes_of_a_zone_are_the_last_one(device, grid):
    """update_porous() twice between two steps, and a change back: the run goes on as without it."""
    one, _ = channel(device, grid, zone)
    two, _ = channel(device, grid, zone)
    one.run(20)
    two.run(20)
    two.update_porous(two.zone, 0.9, 1.0, forchheimer=0.0)
    two.update_porous(two.zone, 0.5, 4.0, forchheimer=0.5)
    one.run(5)
    two.run(5)
    assert np.array_equal(one.velocity(), two.velocity())


@pytest.mark.parametrize("device", DEVICES)
def test_velocity_after_the_bodies_are_removed(device):
    s = lf.Solver((48, 48), tau=0.8, device=device, precision="double")
    s.add_geometry(lf.circle(centre=(24.2, 24.3), radius=8.0), velocity=(0.0, 0.0), method="ibm")
    s.set_uniform(1.0, (0.05, 0.0))
    s.run(20)
    u = s.velocity()
    s.geometry = np.zeros(s.shape, dtype=np.uint8)
    assert np.abs(s.velocity() - u).max() < 1e-15
    s.run(1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
def test_a_buoyant_scalar_starts_with_the_flux_of_the_flow(device, grid):
    """Fluid at rest: the populations of the scalar that move are equal, at step 0 and after a run."""
    s = lf.Solver(SHAPE, tau=0.8, device=device, precision="double", **GRIDS[grid])
    s.gravity = (0, -1e-3)
    s.add_scalar(0.05, expansion=0.1)

    def spread():
        s.set_scalar(1.0)
        s.set_uniform(1.0, (0.0, 0.0))
        return np.ptp(s.populations(0)[4, 4, 1:])

    first = spread()
    s.run(1)
    assert first < 1e-15 and spread() < 1e-15


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("law", ["viscosity", "force"])
def test_a_checkpoint_of_a_state_that_was_just_set(device, grid, law, tmp_path):
    """Nothing has run between set_fields() and the checkpoint: the restart gives the same bits."""
    def make():
        s = lf.Solver(SHAPE, tau=0.8, device=device, precision="double", **GRIDS[grid])
        if law == "viscosity":
            s.set_viscosity(lambda shear_rate: 0.02 + 0.1 / (1 + 2000 * shear_rate))
        else:
            s.set_body_force_field(lf.formula(lambda u, v: (-0.05 * u, -0.05 * v)))
        return s

    u = np.zeros((2, *SHAPE))
    u[0] = 0.05 * np.sin(2 * np.pi * (np.arange(SHAPE[1]) + 0.5) / SHAPE[1])
    a, b = make(), make()
    a.set_uniform(1.0, (0.01, 0.0))
    a.run(3)  # the shear rate and the force of another flow
    a.set_fields(np.ones(SHAPE), u)
    a.save_checkpoint(tmp_path / "a.chk")
    b.set_uniform(1.0, (0.0, 0.0))
    b.run(1)
    b.load_checkpoint(tmp_path / "a.chk")
    a.run(5)
    b.run(5)
    assert np.array_equal(a.velocity(), b.velocity())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["bgk", "mrt", "hrr", "porous", "body"])
def test_a_constant_scalar_with_a_reference_under_a_force_that_switches(device, case):
    """C = 300 = its reference everywhere stays so on two levels, whatever the force does."""
    s = lf.Solver((64, 64), tau=0.8, device=device, precision="double", refine=[((16, 16), (48, 48), 1)],
                  collision=case if case in ("bgk", "mrt", "hrr") else "bgk")
    s.add_scalar(0.05, reference=300.0)
    if case == "porous":
        s.add_geometry(np.array([(24.0, 24.0), (40.0, 24.0), (40.0, 40.0), (24.0, 40.0)]), porosity=0.6, permeability=2.0)
    if case == "body":
        s.add_geometry(lf.circle(centre=(32.0, 32.0), radius=6.0), velocity=(0.0, 0.0), method="ibm")
    s.set_uniform(1.0, (0.0, 0.0))
    s.set_scalar(300.0, 0)
    s.run(4)
    for n in range(20):
        s.body_force = (1e-5 * (n % 2 == 0), 0.0)
        s.run(1)
    assert max(np.abs(s.scalar(0, level=k) - 300.0).max() for k in range(2)) < 1e-10


@pytest.mark.parametrize("device", DEVICES)
def test_adaptive_refinement_with_a_body_and_a_force_of_the_time(device):
    """The levels of a body above max_level of the flow: the force of t = 0 is set on the right grid."""
    def case(refine, adaptive):
        sim = lf.Simulation(size=(1.0, 1.0), ref_length=1.0, cells=64, ref_velocity=0.2, viscosity=0.01,
                            device=device, precision="double", refine=refine)
        if adaptive:
            sim.set_adaptive_refinement(vorticity=0.1, max_level=1)
        sim.add_geometry(lf.circle(centre=(0.5, 0.5), radius=0.1), method="ibm", velocity=(0.0, 0.0),
                         **dict(max_level=2) if adaptive else {})
        sim.set_body_force(acceleration=lambda t: (0.1 * np.cos(20 * t), 0.0))
        sim.run(steps=50)
        return sim

    a = case([], True)
    b = case([((0.0, 0.0), (1.0, 1.0), 1), ((0.2, 0.2), (0.8, 0.8), 2)], False)
    u, v = a.velocity(level=0), b.velocity(level=0)
    assert np.abs(v).max() > 1e-3
    assert np.abs(u - v).max() < 0.05 * np.abs(v).max()
