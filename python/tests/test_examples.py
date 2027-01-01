"""Runs the examples of the collection (examples/README.md) briefly on the CPU.

Each script runs in its own process, in an empty folder, with small arguments
and a time limit. The test asks for exit code 0 and, where the script prints
a checked number, for a loose bound on it. The runs are short, so the bounds
say only what a short run can show; the values measured when the test was
written are in the comments (8 CPU threads).

Not run here (long, 3D, or made for the GPU): convection3d.py, render3d.py,
make_3d_animation.py, ecs_cylinder.py, ecs_cylinder_mode.py,
ecs_cylinder_modes.py, ecs_cylinder_orbit.py.
"""
import importlib.util
import json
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
    run(tmp_path, "cavity.py", "--cells", "16", "--time", "0.5")   # shorter than the time between two checks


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
    out = run(tmp_path, "salt_fingers_gradient.py", "--cells", "32", "--time", "110", timeout=400)
    rate, gamma = numbers(rf"growth rate of the fingers {NUM} U / H, flux ratio gamma = {NUM}", out)
    assert 0.05 < rate < 0.13                              # measured 0.0889
    assert 0.5 < gamma < 1.0                               # measured 0.788


def test_salt_fingers_unbounded(tmp_path):
    out = run(tmp_path, "salt_fingers_unbounded.py", "--cells", "32", "--time", "0.09", timeout=400)
    period, _, _, nusselt, _, sherwood, _ = numbers(
        rf"period {NUM} \(DECS {NUM}\), distance to the start {NUM}; mean Nu = {NUM} \(DECS {NUM}\), "
        rf"mean Sh = {NUM} \(DECS {NUM}\)", out)
    assert abs(period - 0.0738) < 0.002                    # measured 0.07318
    assert abs(nusselt - 1.2864) < 0.04                    # measured 1.2796
    assert abs(sherwood - 2304) < 200                      # measured 2272
    picture(tmp_path / "salt_fingers_unbounded.png")


def test_salt_fingers_unbounded_fv(tmp_path):
    out = run(tmp_path, "salt_fingers_unbounded.py", "--scheme", "fv", "--cells", "32", "--time", "0.09", timeout=400)
    period, sherwood = numbers(rf"period {NUM} \(DECS.*mean Sh = {NUM} \(DECS", out)
    assert abs(period - 0.0738) < 0.006                    # measured 0.07713
    assert 1700 < sherwood < 2304                          # measured 1986: the limiter blurs the salt on so few cells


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
    assert 1.0 < ratio < 1.35                              # measured 1.162


def test_double_diffusive_wake(tmp_path):
    out = run(tmp_path, "double_diffusive_wake.py", "--time", "10", timeout=400)
    (drag,) = numbers(rf"drag coefficient {NUM}", out)
    assert 1.0 < drag < 1.7                                # measured 1.380
    picture(tmp_path / "double_diffusive_wake.png")


def test_double_diffusive_wake_fv(tmp_path):
    out = run(tmp_path, "double_diffusive_wake.py", "--tau", "0.01", "--scheme", "fv", "--cells", "4", "--time", "9",
              timeout=400)
    assert "salt by scheme fv" in out
    (drag,) = numbers(rf"drag coefficient {NUM}", out)
    assert 1.0 < drag < 1.7                                # measured 1.322


def test_kelvin_helmholtz(tmp_path):
    out = run(tmp_path, "kelvin_helmholtz.py", "--time", "40", timeout=400)
    (rate,) = numbers(rf"growth rate {NUM}", out)
    assert 0.07 < rate < 0.11                              # measured 0.0857
    picture(tmp_path / "kelvin_helmholtz.png")


def test_rayleigh_taylor(tmp_path):
    out = run(tmp_path, "rayleigh_taylor.py", "--width", "32", "--time", "2")
    bubble, spike = numbers(rf"t\* = 2: bubble {NUM} L, spike {NUM} L", out)
    assert bubble > 0.1 and spike < -0.1                   # measured +0.381 and -0.497
    out = run(tmp_path, "rayleigh_taylor.py", "--width", "32", "--time", "7")   # up to the lower wall
    bubble, spike = numbers(rf"bubble {NUM} L, spike {NUM} L", out)
    assert bubble > 1.0 and spike < -1.9                   # measured +1.317 and -1.984


def test_drop_on_a_wall(tmp_path):
    out = run(tmp_path, "drop_on_a_wall.py", "--cells", "12", "--angles", "60", "--time", "0.003")
    (angle,) = numbers(rf"the drop at rest has {NUM} degrees", out)
    assert 55 < angle < 65                                 # measured 57.8 (58.8 with 24 cells per radius)
    picture(tmp_path / "drop_on_a_wall.png")


def test_dam_break(tmp_path):
    out = run(tmp_path, "dam_break.py", "--cells", "16", "--reynolds", "200", "--time", "3")
    front, change = numbers(rf"Z = {NUM}; the amount of water changed by {NUM} %", out)
    assert 3.2 < front < 3.6 and abs(change) < 1e-9         # measured 3.377
    picture(tmp_path / "build" / "dam_break.png")


def test_dam_break_3d(tmp_path):
    out = run(tmp_path, "dam_break.py", "--cells", "12", "--reynolds", "150", "--time", "1.5", "--width", "0.5")
    front, change = numbers(rf"Z = {NUM}; the amount of water changed by {NUM} %", out)
    assert 1.5 < front < 1.61 and abs(change) < 1e-9        # measured 1.555 (2D, without side walls: 1.683)
    picture(tmp_path / "build" / "dam_break.png")


def test_rising_bubble(tmp_path):
    out = run(tmp_path, "rising_bubble.py", "--cells", "16", "--time", "1")
    speed, _, _, _, height, _, round_start = numbers(
        rf"result: V_c,max = {NUM} at t = {NUM}, c_min = {NUM} at t = {NUM}, "
        rf"y_c\(1\) = {NUM}, area change {NUM} %, c\(0\) = {NUM}", out)
    assert 0.2 < speed < 0.29 and 0.6 < height < 0.7       # measured 0.2366 and 0.6463 (benchmark: 0.2419)
    assert round_start > 0.99                              # measured 0.9991 (a circle: 1)
    picture(tmp_path / "build" / "rising_bubble.png")


def test_rising_bubble_at_density_ratio_1000(tmp_path):
    out = run(tmp_path, "rising_bubble.py", "--case", "2", "--cells", "16", "--time", "1")
    speed, when = numbers(rf"result: V_c,max = {NUM} at t = {NUM}", out)
    assert 0.24 < speed < 0.28 and 0.6 < when < 0.9        # measured 0.2554 at 0.764 (benchmark: 0.250 to 0.252 at 0.73)


def test_rising_bubble_with_blocks_that_follow_it(tmp_path):
    out = run(tmp_path, "rising_bubble.py", "--cells", "32", "--time", "0.5", "--adaptive",
              "--gif", "bubble.gif")
    speed, _, _, _, height = numbers(rf"result: V_c,max = {NUM} at t = {NUM}, c_min = {NUM} at t = {NUM}, "
                                     rf"y_c\(0.5\) = {NUM}", out)
    assert speed == pytest.approx(0.1856, abs=1e-3)        # the uniform grid; with blocks 0.1857
    assert height == pytest.approx(0.5509, abs=1e-3)       # both
    (part,) = numbers(rf"cell updates: {NUM} % of the uniform grid", out)
    assert part < 85
    picture(tmp_path / "build" / "rising_bubble.png")
    picture(tmp_path / "bubble.gif")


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
    assert adjoint == pytest.approx(difference, rel=1e-4)  # measured -8.559727 and -8.559745
    before, after = numbers(rf"C_D {NUM} -> {NUM}", out)
    assert after < 0.8 * before                            # measured 5.2893 and 3.4214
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


def test_ecs_rbc_mode(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    out = run(tmp_path, "ecs_rbc_mode.py", "--H", "8")
    (rate,) = numbers(rf"growth rate {NUM}", out)
    assert 0.9 < rate < 1.4                                # measured 1.1399
    u, v = numbers(rf"T' max 1\): {NUM}, {NUM}", out)      # largest velocities of the mode, in kappa / H
    assert 20 < u < 25 and 20 < v < 25                     # measured 22.702 and 22.174


def test_ecs_rbc_validation(tmp_path):
    pytest.importorskip("scipy")
    run(tmp_path, "ecs_rbc_validation.py", "--H", "8")
    result = json.loads((tmp_path / "rbc_onset_H8" / "results.json").read_text())
    assert 1600 < result["ra_c"] < 1850                    # measured 1746.6 (1718.7 with 16 cells)
    roll = result["roll"]
    assert roll["success"] and abs(roll["nu_newton"] - roll["nu_dns"]) < 1e-3     # measured 1.482494, 1.482364


def test_dye_in_convection(tmp_path):
    out = run(tmp_path, "dye_in_convection.py", "--cells", "16", "--time", "10", "--particles", "500")
    mean, largest = numbers(rf"off their streamline: mean {NUM}, largest {NUM}", out)
    assert mean < 5e-3 and largest < 0.03                  # measured 1.9e-3 and 9.5e-3
    assert "into the other roll: 0 of 1000" in out
    picture(tmp_path / "dye_in_convection.png")


def test_settling_grains(tmp_path):
    out = run(tmp_path, "settling_grains.py", "--cells", "16", "--spin-up", "200", "--time", "300", "--grains", "16")
    silt, sand = (numbers(rf"\n{name}, .*mm/s: {NUM} % still up after 300 s, closed lines hold {NUM} %", out)
                  for name in ("silt", "sand"))
    assert 20 < silt[0] < 60 and abs(silt[0] - silt[1]) < 5 and sand == [0, 0]
    picture(tmp_path / "settling_grains.png")


def test_viv_cylinder(tmp_path):
    # at 40 time units the motion still grows, and the two grids start it at slightly different times
    out = run(tmp_path, "viv_cylinder.py", "--cells", "8", "--time", "100", timeout=900)
    (amplitude,) = numbers(rf"A/D = {NUM}", out)
    assert 0.45 < amplitude < 0.57                         # measured 0.509
    out = run(tmp_path, "viv_cylinder.py", "--cells", "8", "--time", "100", "--refine", timeout=900)
    (refined,) = numbers(rf"A/D = {NUM}", out)
    assert abs(refined - amplitude) < 0.1 * amplitude      # measured 0.513


def test_cylinder_refined(tmp_path):
    out = run(tmp_path, "cylinder_refined.py", "--steps", "1000", "--levels", "2", timeout=400)
    (uniform,) = numbers(rf"uniform\s+{NUM}", out)
    (refined,) = numbers(rf"refined\s+{NUM}", out)
    assert 0.2 < uniform < 0.5 and abs(refined - uniform) < 0.02  # measured 0.3358 and 0.3371


def test_cylinder_refined_follow(tmp_path):
    out = run(tmp_path, "cylinder_refined.py", "--steps", "1000", "--adaptive", "--gif", "wake.gif",
              timeout=400)
    (uniform,) = numbers(rf"uniform\s+{NUM}", out)
    (refined,) = numbers(rf"refined\s+{NUM}", out)
    assert 0.2 < uniform < 0.5 and abs(refined - uniform) < 0.02
    picture(tmp_path / "wake.gif")


def test_cylinder_refined_ibm(tmp_path):
    out = run(tmp_path, "cylinder_refined_ibm.py", "--steps", "1000")
    (drag,) = numbers(rf"mean C_D \(second half\) = {NUM}", out)
    assert 1.6 < drag < 1.9                                # measured 1.7467 (start of the run)


def test_cylinder_refined_si(tmp_path):
    out = run(tmp_path, "cylinder_refined_si.py", "--time", "10")
    cells, levels = numbers(rf"{NUM} cells on {NUM} levels", out)
    (drag,) = numbers(rf"drag coefficient {NUM}", out)
    assert (cells, levels) == (27136, 2)                   # 106 blocks of 16 x 16 cells
    assert 1.5 < drag < 2.6                                # measured 1.922 (start of the run)


def test_porous_channel(tmp_path):
    out = run(tmp_path, "porous_channel.py", "--cells", "32", "--darcy", "1e-2", "1e-3",
              "--snapshot", "flow.png")
    coarse = [float(e) for e in re.findall(rf"largest error {NUM} of u_max", out)]
    assert len(coarse) == 2 and max(coarse) < 0.02         # measured 0.0014 and 0.0082
    picture(tmp_path / "flow.png")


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
    assert abs(added - 1.752) < 0.05                       # so that a change is seen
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
    out = run(tmp_path, "statistics.py", "--n", "64", "--steps", "400")
    first, last = numbers(rf"energy {NUM} -> {NUM} over", out)
    assert 0.04 < last < first < 0.08                      # measured 0.066263 and 0.050618 U^2 L^2
    (ratio,) = numbers(rf"2 nu enstrophy / eps = {NUM}", out)
    assert abs(ratio - 1) < 0.01                           # measured 0.999017


# The add-ons, one example for each

def test_blood_vessel(tmp_path):
    out = run(tmp_path, "blood_vessel.py", "--cells", "16", "--beats", "0.2")
    for law in ("Carreau", "Casson", "constant"):
        assert numbers(rf"{law}: largest error {NUM} of u_max", out)[0] < 0.02


def test_branching_vessel(tmp_path):
    out = run(tmp_path, "branching_vessel.py", "--cells", "8", "--beats", "0.15")
    assert 90 < numbers(rf"in all {NUM} %", out)[0] < 102
    middle, high = numbers(rf"middle value {NUM} Pa, 99 % below {NUM} Pa", out)
    assert 0 < middle < high


def test_yield_stress_channel(tmp_path):
    out = run(tmp_path, "yield_stress_channel.py", "--cells", "16")
    for law in ("power law", "Cross", "Bingham", "Herschel-Bulkley"):
        assert numbers(rf"{law}: .* largest error {NUM} of u_max", out)[0] < 0.03


def test_water_layer(tmp_path):
    out = run(tmp_path, "water_layer.py", "--cells", "16")
    volume, walls = numbers(rf"Nu = {NUM} \(volume average\), {NUM} \(at the walls\)", out)
    assert 2.7 < volume < 3.5 and 2.7 < walls < 3.5


def test_cold_water(tmp_path):
    out = run(tmp_path, "cold_water.py", "--cells", "32", "--time", "800")
    low, high, volume, _, middle = numbers(
        rf"Nu = {NUM} \(bottom\), {NUM} \(top\), {NUM} \(volume average\), Re = {NUM}, middle at {NUM} dT", out)
    assert 6 < volume < 8 and 6 < low < 9 and 5 < high < 8 and 0.6 < middle < 0.7    # published: 7.05 and 0.649


def test_stirred_reaction(tmp_path):
    out = run(tmp_path, "stirred_reaction.py", "--cells", "64", "--time", "2")
    assert numbers(rf"stirred: product .*, change of a \+ product {NUM}", out)[0] < 1e-11
    assert numbers(rf"stirring makes {NUM} times", out)[0] > 1.5


def test_plankton_bloom(tmp_path):
    out = run(tmp_path, "plankton_bloom.py", "--cells", "24", "--time", "20")
    assert numbers(rf"stirred: .*, change of the total {NUM}", out)[0] < 1e-11
    assert 0.8 < numbers(rf"stirred water has {NUM} times", out)[0] < 2.0


def test_gray_scott(tmp_path):
    out = run(tmp_path, "gray_scott.py", "--check", "--time", "250")
    assert numbers(rf"largest difference to finite differences {NUM}", out)[0] < 0.05    # measured 0.0323
    assert numbers(rf"largest V {NUM}", out)[0] > 0.2


def test_ocean_surface(tmp_path):
    out = run(tmp_path, "ocean_surface.py", "--cells", "16", "--time", "300")
    for line in ("mean current", "cooling"):
        got, exact = numbers(rf"{line} {NUM} .*\(exact {NUM}\)", out)
        assert abs(got / exact - 1) < 0.01


def test_mantle_convection(tmp_path):
    out = run(tmp_path, "mantle_convection.py", "--cells", "24")
    assert abs(numbers(rf"Nu = {NUM} \(volume average\)", out)[0] / 4.884 - 1) < 0.05


def test_smoke_plume(tmp_path):
    out = run(tmp_path, "smoke_plume.py", "--cells", "32", "--time", "15")
    assert abs(numbers(rf"{NUM} % of the released smoke is in the box", out)[0] - 100) < 1


def test_heated_channel(tmp_path):
    out = run(tmp_path, "heated_channel.py", "--cells", "16")
    got, exact = numbers(rf"Nu = {NUM} near the outlet \(exact {NUM}\)", out)
    assert abs(got / exact - 1) < 0.03


def test_packed_bed(tmp_path):
    out = run(tmp_path, "packed_bed.py", "--cells", "50")
    for line in ("slope of the pressure in the bed", "c behind the bed"):
        got, exact = numbers(rf"{line} {NUM} .*\(exact {NUM}\)" if "slope" in line else rf"{line} {NUM} \(exact {NUM}\)", out)
        assert abs(got / exact - 1) < 0.02


def test_micro_mixer(tmp_path):
    out = run(tmp_path, "micro_mixer.py", "--cells", "24")
    assert numbers(rf"no friction: largest error {NUM}", out)[0] < 0.03


def test_room_air(tmp_path):
    out = run(tmp_path, "room_air.py", "--cells", "16")
    got, exact = numbers(rf"in the outlet {NUM} ppm \(exact {NUM}\)", out)
    assert abs(got / exact - 1) < 0.03


def test_river_outfall(tmp_path):
    out = run(tmp_path, "river_outfall.py", "--cells", "24")
    assert abs(numbers(rf"difference {NUM} %", out)[0]) < 1


def test_heart_waves(tmp_path):
    out = run(tmp_path, "heart_waves.py", "--cells", "96", "--size", "12", "--time", "0.5")
    got, exact = numbers(rf"flat front: speed {NUM} \(exact {NUM}\)", out)
    assert abs(got / exact - 1) < 0.02


def test_wind_farm(tmp_path):
    out = run(tmp_path, "wind_farm.py", "--cells", "6", "--turbines", "1")
    speed, power, theory, _ = numbers(rf"turbine 1: speed at the disc {NUM} .* power {NUM} .*theory {NUM} and {NUM}\)", out)
    assert 0 < speed - theory < 0.04 and abs(power / (4 / 3 * speed**3) - 1) < 0.02


def test_capillary_pulse(tmp_path):
    out = run(tmp_path, "capillary_pulse.py", "--cells", "12", "--time", "0.6")
    got, exact = numbers(rf"D_eff / D = {NUM} \(exact {NUM}\)", out)
    assert abs(got / exact - 1) < 0.07    # the error goes with the square of the cell size


def test_planet_core(tmp_path):
    out = run(tmp_path, "planet_core.py", "--cells", "16", "--time", "2")
    inner, outer = numbers(rf"Ra = 100: Nu = {NUM} in the inner half, {NUM} in the outer half", out)
    assert abs(inner - 1) < 0.05 and abs(outer - 1) < 0.05


def test_wake2d(tmp_path):
    pytest.importorskip("matplotlib")
    out = run(tmp_path, "wake2d.py", "--cells", "10", "--warmup", "2", "--frames", "2")
    assert "2 frames;" in out
    first, second = ((tmp_path / f"build/media/wake2d/frame_{k:03d}.png").read_bytes() for k in range(2))
    assert first != second                                 # values that are not finite are left blank in both


def test_gif(tmp_path):
    """--gif writes an animated GIF with more than one frame."""
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("matplotlib")
    run(tmp_path, "rayleigh_taylor.py", "--width", "32", "--time", "1", "--gif", "movie.gif")
    with Image.open(tmp_path / "movie.gif") as movie:
        assert movie.format == "GIF" and movie.n_frames > 1    # 13 frames


def test_heated_cylinder(tmp_path):
    out = run(tmp_path, "heated_cylinder.py", "--cells", "16", "--time", "20")
    (nusselt,) = numbers(rf"Nusselt number {NUM}", out)
    assert 5.2 < nusselt < 5.8                             # measured 5.480; 5.26 with 32 cells, published 5.02 and 5.09
    picture(tmp_path / "heated_cylinder.png")


@pytest.mark.parametrize("salinity", ["0", "0.5"])
def test_melting_ice(tmp_path, salinity):
    out = run(tmp_path, "melting_ice.py", "--cells", "32", "--time", "8", "--salinity", salinity)
    (melted,), (share,) = numbers(rf"ice melted: {NUM} %", out), numbers(rf"heat lost by the water: {NUM}", out)
    assert 2 < melted < 6 and abs(share - 1) < 1e-3           # measured 3.10 without salt, 3.71 with it
    assert all(float(v) < 1e-10 for v in re.findall(rf"changed by {NUM}", out))
    picture(tmp_path / "melting_ice.png")
