"""Names for the fields of a Simulation: ``add_scalar(..., name="T")``, the name in
every call that takes a scalar, and ``sim["u"]``, ``sim["T"]``. A script with names
gives bit for bit the result of the same script with numbers."""
import numpy as np
import pytest

import lattiflow

REFINE = [((0.5, 0.25), (1.5, 0.75), 1)]


def case(named, refine=None, **kw):
    """Two scalars between walls, with noise, a source, fluxes and a sponge."""
    sim = lattiflow.Simulation((2.0, 1.0), length=1.0, cells=32, velocity=0.5, viscosity=0.01,
                               density=1.0, periodic=(True, False), device="cpu", refine=refine)
    T = sim.add_scalar(0.01, buoyancy=(0.0, 1.0), **({"name": "T"} if named else {}))
    S = sim.add_scalar(0.005, buoyancy=(0.0, -0.5), **({"name": "S"} if named else {}))
    y = sim.coordinates(level=0)[1] if refine else sim.coordinates()[1]
    start = np.broadcast_to(1.0 - y, sim.shape)
    if named:
        T, S = "T", "S"
        sim.set_boundary("y-", "wall", scalar={"S": 0.0, "T": 1.0})
        sim.set_boundary("y+", "wall", scalar={"T": 0.02, "S": 0.5}, scalar_bc={"T": "flux"})
        sim.set_sponge(np.full(sim.shape, 0.1), scalars={"S": 0.25})
        noise = {"T": 1e-2}
    else:
        sim.set_boundary("y-", "wall", scalar=[1.0, 0.0])
        sim.set_boundary("y+", "wall", scalar=[0.02, 0.5], scalar_bc=["flux", "auto"])
        sim.set_sponge(np.full(sim.shape, 0.1), scalars=[None, 0.25])
        noise = [1e-2, None]
    sim.set_scalar(start, T)
    sim.set_scalar(0.3, S)
    sim.set_scalar_source(S, rate=0.01)
    sim.add_noise(scalars=noise)
    sim.run(steps=60)
    return sim


@pytest.mark.parametrize("refine", [None, REFINE])
def test_names_give_the_result_of_numbers(refine):
    a, b = case(False, refine), case(True, refine)
    assert np.ptp(a.scalar(0)) > 0.1 and np.abs(a.velocity()).max() > 0
    for i, name in enumerate("TS"):
        assert np.array_equal(a.scalar(i), b.scalar(name))
        assert np.array_equal(b[name], b.scalar(i))
    assert np.array_equal(a.velocity(), b["u"])
    assert np.array_equal(a.pressure(), b["p"])
    assert np.array_equal(a.density(), b["rho"])


def simple():
    return lattiflow.Simulation((1.0, 1.0), length=1.0, cells=16, velocity=0.1, viscosity=0.01,
                                density=1.0, periodic=(True, False), device="cpu")


def test_one_kind_of_boundary_for_the_named_scalars_only():
    """scalar_bc="flux" with a name holds for that scalar; the other wall stays insulated."""
    sims = []
    for named in (True, False):
        sim = simple()
        sim.add_scalar(0.01, name="T")
        sim.add_scalar(0.01, initial=1.0, name="S")
        if named:
            sim.set_boundary("y-", "wall", scalar={"T": 0.1}, scalar_bc="flux")
        else:
            sim.set_boundary("y-", "wall", scalar=[0.1, None], scalar_bc=["flux", "auto"])
        sim.run(steps=50)
        sims.append(sim)
    assert np.array_equal(sims[0]["T"], sims[1]["T"]) and sims[0]["T"].max() > 0
    assert np.allclose(sims[0]["S"], 1.0, rtol=0, atol=1e-12)


def test_background_gradient_by_name():
    sim = simple()
    sim.add_scalar(0.01, background_gradient=(0.0, 2.0), name="b")
    assert np.array_equal(sim.scalar("b", total=True), sim.scalar(0, total=True))
    assert np.ptp(sim.scalar("b", total=True)) > 1.5        # the background is added
    assert "scalar b:" in repr(sim)


def test_wrong_names():
    sim = simple()
    with pytest.raises(KeyError, match="no field 'T'"):
        sim["T"]
    for bad in ("u", "p", "rho", "", 3):
        with pytest.raises(ValueError, match="name"):
            sim.add_scalar(0.01, name=bad)
    assert sim.solver.num_scalars == 0                      # nothing was added
    sim.add_scalar(0.01, name="T")
    with pytest.raises(ValueError, match="already"):
        sim.add_scalar(0.01, name="T")
    with pytest.raises(KeyError, match="no field 'S'.*T"):
        sim.set_scalar(1.0, "S")
    with pytest.raises(KeyError, match="no field 'S'"):
        sim.set_boundary("y-", "wall", scalar={"S": 1.0})
    with pytest.raises(ValueError, match="by name"):
        sim.set_boundary("y-", "wall", scalar=1.0, scalar_bc={"T": "flux"})
    with pytest.raises(TypeError):
        sim[0]
