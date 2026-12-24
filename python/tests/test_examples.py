"""Runs the examples of the collection (examples/README.md) briefly on the CPU.

Each script runs in its own process, in an empty folder, with small arguments
and a time limit. The test asks for exit code 0 and, where the script prints
a checked number, for a loose bound on it. The runs are short, so the bounds
say only what a short run can show; the values measured when the test was
written are in the comments (8 CPU threads).

Not run here (long, 3D, or made for the GPU): convection3d.py, render3d.py,
make_3d_animation.py, ecs_cylinder.py, ecs_cylinder_mode.py,
ecs_cylinder_modes.py, ecs_cylinder_orbit.py, ecs_rbc_validation.py,
ecs_rbc_mode.py.
"""
import importlib.util
import pathlib
import re
import subprocess
import sys

import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
pytestmark = pytest.mark.skipif(not EXAMPLES.is_dir(), reason="no examples folder next to the tests")


def run(tmp_path, script, *args, timeout=120):
    """Run examples/<script> --device cpu <args> in tmp_path; return what it printed."""
    r = subprocess.run([sys.executable, str(EXAMPLES / script), "--device", "cpu", *args],
                       cwd=tmp_path, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, f"{script} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    return r.stdout


def picture(path):
    """The example drew its picture (it draws none without Matplotlib)."""
    assert path.exists() or importlib.util.find_spec("matplotlib") is None


def numbers(pattern, text):
    """The numbers caught by the groups of `pattern` in the last matching line."""
    found = re.findall(pattern, text)
    assert found, f"no line matches {pattern!r} in:\n{text[-1500:]}"
    last = found[-1] if isinstance(found[-1], tuple) else (found[-1],)
    return [float(v) for v in last]


NUM = r"([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)"


def test_cylinder(tmp_path):
    out = run(tmp_path, "cylinder.py", "--cells", "10", "--time", "20")
    (drag,) = numbers(rf"drag coefficient {NUM}", out)
    assert 1.5 < drag < 2.6                                # measured 2.028


def test_channel_physical(tmp_path):
    out = run(tmp_path, "channel_physical.py", "--cells", "16")
    (error,) = numbers(rf"largest error\s+{NUM} of u_max", out)
    assert error < 1e-2                                    # measured 5.4e-13


def test_cavity(tmp_path):
    out = run(tmp_path, "cavity.py", "--cells", "32")
    (deviation,) = numbers(rf"max \|u - u_Ghia\| / U = {NUM}", out)
    assert deviation < 0.03                                # measured 0.0098 (0.0054 with 64 cells)
    picture(tmp_path / "cavity.png")


def test_rayleigh_benard(tmp_path):
    out = run(tmp_path, "rayleigh_benard.py", "--rayleigh", "1e4", "--cells", "16",
              "--length", "2", "--time", "40")
    volume, wall = numbers(rf"Nu = {NUM} \(volume average\), {NUM} \(at the walls\)", out)
    assert 2.3 < volume < 2.9 and 2.3 < wall < 2.9         # measured 2.6000 and 2.6314


def test_salt_fingers(tmp_path):
    out = run(tmp_path, "salt_fingers.py", "--cells", "32", "--length", "2", "--time", "80")
    nusselt, sherwood = numbers(rf"Nu = {NUM}, Sherwood number Sh = {NUM}", out)
    (gamma,) = numbers(rf"\(Sh - 1\) = {NUM}", out)
    assert sherwood > nusselt > 1.0                        # measured 1.001 and 1.006: the fingers start
    assert 0.0 < gamma < 1.0                               # measured 0.829


def test_salt_fingers_gradient(tmp_path):
    out = run(tmp_path, "salt_fingers_gradient.py", "--cells", "32", "--time", "110")
    rate, gamma = numbers(rf"growth rate of the fingers {NUM} U / H, flux ratio gamma = {NUM}", out)
    assert 0.05 < rate < 0.13                              # measured 0.0889
    assert 0.5 < gamma < 1.0                               # measured 0.788


def test_magnetoconvection(tmp_path):
    out = run(tmp_path, "magnetoconvection.py", "--rayleigh", "5000", "--chandrasekhar", "100",
              "--rolls", "1", "--length", "2", "--cells", "24", "--time", "200")
    rate, exact = numbers(rf"growth rate of the rolls {NUM} per free-fall time, exact {NUM}", out)
    (nusselt,) = numbers(rf"Nusselt number Nu = {NUM}", out)
    assert abs(rate / exact - 1) < 0.02                    # measured 0.15772, exact 0.15786
    assert abs(nusselt - 2.04) < 0.02                      # measured 2.0393, 2.0404 with 48 cells


def test_stokes_ekman(tmp_path):
    out = run(tmp_path, "stokes_ekman.py", "--cells", "16", "--time", "16")
    wind, drift = numbers(rf"wind alone {NUM}, with the drift {NUM}", out)
    assert wind < 1.8e-3 and drift < 3.4e-3               # measured 1.67e-3, 3.17e-3
    picture(tmp_path / "stokes_ekman.png")


def test_lee_waves(tmp_path):
    out = run(tmp_path, "lee_waves.py", "--cells", "8", "--time", "20")
    (ratio,) = numbers(rf"ratio {NUM}\)", out)
    assert 0.8 < ratio < 1.6                               # measured 1.162


def test_double_diffusive_wake(tmp_path):
    out = run(tmp_path, "double_diffusive_wake.py", "--time", "10", timeout=400)
    (drag,) = numbers(rf"drag coefficient {NUM}", out)
    assert 1.0 < drag < 1.7                                # measured 1.416
    picture(tmp_path / "double_diffusive_wake.png")


def test_kelvin_helmholtz(tmp_path):
    out = run(tmp_path, "kelvin_helmholtz.py", "--time", "40", timeout=400)
    (rate,) = numbers(rf"growth rate {NUM}", out)
    assert 0.07 < rate < 0.11                              # measured 0.0857
    picture(tmp_path / "kelvin_helmholtz.png")


def test_rayleigh_taylor(tmp_path):
    out = run(tmp_path, "rayleigh_taylor.py", "--width", "32", "--time", "2")
    bubble, spike = numbers(rf"t\* = 2: bubble {NUM} L, spike {NUM} L", out)
    assert bubble > 0.1 and spike < -0.1                   # measured +0.394 and -0.508


def test_adjoint_bend(tmp_path):
    out = run(tmp_path, "adjoint_bend.py", "--cells", "16", "--iterations", "5")
    adjoint, difference = numbers(rf"adjoint {NUM}, finite difference {NUM}", out)
    assert adjoint == pytest.approx(difference, rel=1e-3)  # measured 7.88813e-02 and 7.88812e-02
    (fraction,) = numbers(rf"fluid fraction {NUM}", out)
    assert fraction == pytest.approx(0.25, abs=0.02)       # measured 0.247


def test_adjoint_shape(tmp_path):
    pytest.importorskip("scipy")
    out = run(tmp_path, "adjoint_shape.py", "--cells", "24", "--iterations", "3")
    adjoint, difference = numbers(rf"adjoint {NUM}, finite difference {NUM}", out)
    assert adjoint == pytest.approx(difference, rel=1e-4)  # measured -3.171782e+01 and -3.171785e+01
    before, after = numbers(rf"C_D {NUM} -> {NUM}", out)
    assert after <= before                                 # measured 26.0614 and 20.9445
    area_before, area_after = numbers(rf"area {NUM} -> {NUM}", out)
    assert area_after == pytest.approx(area_before, rel=1e-6)


def test_ecs_onset(tmp_path):
    pytest.importorskip("scipy")
    out = run(tmp_path, "ecs_onset.py", "--cells", "8")
    below = numbers(rf"Ra 1500: Newton converged .* growth rate {NUM}", out)[0]
    above = numbers(rf"Ra 1900: Newton converged .* growth rate {NUM}", out)[0]
    assert below < 0 < above                               # measured -1.928 and +1.140
    (critical,) = numbers(rf"growth rate zero at Ra = {NUM}", out)
    assert 1600 < critical < 1850                          # measured 1751 (1724 with 16 cells)


def test_viv_cylinder(tmp_path):
    out = run(tmp_path, "viv_cylinder.py", "--cells", "8", "--time", "40")
    (amplitude,) = numbers(rf"A/D = {NUM}", out)
    assert 0.05 < amplitude < 0.6                          # measured 0.210
    out = run(tmp_path, "viv_cylinder.py", "--cells", "8", "--time", "40", "--refine")
    (refined,) = numbers(rf"A/D = {NUM}", out)
    assert abs(refined - amplitude) < 0.1 * amplitude      # measured 0.211


def test_cylinder_refined(tmp_path):
    out = run(tmp_path, "cylinder_refined.py", "--steps", "1000", "--levels", "2")
    (uniform,) = numbers(rf"uniform\s+{NUM}", out)
    (refined,) = numbers(rf"refined\s+{NUM}", out)
    assert 0.2 < uniform < 0.5 and abs(refined - uniform) < 0.02  # measured 0.3358 and 0.3371


def test_cylinder_refined_ibm(tmp_path):
    run(tmp_path, "cylinder_refined_ibm.py", "--steps", "1000")


def test_cylinder_refined_si(tmp_path):
    out = run(tmp_path, "cylinder_refined_si.py", "--time", "10")
    cells, levels = numbers(rf"{NUM} cells on {NUM} levels", out)
    (drag,) = numbers(rf"drag coefficient {NUM}", out)
    assert (cells, levels) == (27136, 2)                   # 106 blocks of 16 x 16 cells
    assert 1.5 < drag < 2.6                                # measured 1.922 (start of the run)


def test_porous_channel(tmp_path):
    out = run(tmp_path, "porous_channel.py", "--cells", "32", "--darcy", "1e-2", "1e-3")
    coarse = [float(e) for e in re.findall(rf"largest error {NUM} of u_max", out)]
    assert len(coarse) == 2 and max(coarse) < 0.02         # measured 0.0014 and 0.0082


def test_stl_body(tmp_path):
    out = run(tmp_path, "stl_body.py", "--cells", "8", "--time", "12", timeout=400)
    surface, balance = numbers(rf"drag coefficient {NUM} from the surface, {NUM} from the momentum", out)
    assert 1.1 < surface < 1.7                             # measured 1.3961
    assert abs(balance - surface) < 0.03 * surface         # measured 1.3913


def test_oscillating_cylinder(tmp_path):
    out = run(tmp_path, "oscillating_cylinder.py", "--cells", "12", "--time", "3", timeout=400)
    added, added_exact = numbers(rf"added mass C_a = {NUM} \(Stokes {NUM}\)", out)
    friction, friction_exact = numbers(rf"friction C_v = {NUM} \(Stokes {NUM}\)", out)
    assert abs(added - added_exact) < 0.3                  # measured 1.752 and 1.506
    assert abs(friction - friction_exact) < 0.2            # measured 0.528 and 0.566


def test_taylor_green_turbulence(tmp_path):
    out = run(tmp_path, "taylor_green_turbulence.py", "--cells", "24", "--time", "10", timeout=400)
    assert "bgk: stopped" in out
    for model in ("mrt", "les", "hrr"):                    # mrt: stable since its Lambda is bounded
        (energy,) = numbers(rf"{model}: ran to t = 10.0, energy {NUM} of the start", out)
        assert 0.1 < energy < 0.99                         # measured 0.3218 and 0.4684


def test_long_run(tmp_path):
    pytest.importorskip("h5py")
    out = run(tmp_path, "long_run.py", "--cells", "8", "--time", "10", timeout=400)
    assert "picked up from" in out
    (difference,) = numbers(rf"largest difference of the velocity {NUM} U", out)
    assert difference == 0.0
    snapshots, first = numbers(rf"HDF5 file: {NUM} snapshots from .*, {NUM} of them from job 1", out)
    assert (snapshots, first) == (40, 20)                  # every 0.25 D / U, in both jobs


def test_statistics(tmp_path):
    run(tmp_path, "statistics.py", "--n", "64", "--steps", "400")


def test_wake2d(tmp_path):
    pytest.importorskip("matplotlib")
    run(tmp_path, "wake2d.py", "--cells", "10", "--warmup", "2", "--frames", "2")


def test_gif(tmp_path):
    """--gif writes an animated GIF with more than one frame."""
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("matplotlib")
    run(tmp_path, "rayleigh_taylor.py", "--width", "32", "--time", "1", "--gif", "movie.gif")
    with Image.open(tmp_path / "movie.gif") as movie:
        assert movie.format == "GIF" and movie.n_frames > 1    # 13 frames
