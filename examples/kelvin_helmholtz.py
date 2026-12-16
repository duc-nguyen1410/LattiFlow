"""Kelvin-Helmholtz billow in a stratified shear layer, on a grid refined around the layer.

    python examples/kelvin_helmholtz.py [--device gpu|cpu] [--reynolds 1000] [--prandtl 1]
                                        [--richardson 0.1] [--cells 9] [--band 3] [--waves 1]
                                        [--time 100] [--gif PATH]

Two streams slide over each other, light fluid above, heavy fluid below. The
shear rolls the layer between them up into a billow; the stratification works
against it. The inputs are

    Re = U d / nu           Reynolds number (1000)
    Pr = nu / kappa         Prandtl number (1)
    Ri = N^2 d^2 / U^2      Richardson number (0.1); without viscosity the
                            layer is stable everywhere for Ri > 1/4

with d half the depth of the layer, U half the velocity difference and N the
buoyancy frequency. The background is the velocity profile tanh(z) and a
buoyancy that grows linearly with the height z. With lengths in d, velocities
in U and times in d / U the equations are

    du/dt + u.grad u = -grad p + (1 / Re) lap u + Ri b e_z + f(z) e_x
    db/dt + u.grad b = 1 / (Re Pr) lap b - w

b is the perturbation about the background, u the full velocity. The force
f = -(1 / Re) d^2/dz^2 tanh(z) balances the viscosity, so that the background
stays as it is and only the billow changes.

The domain is periodic in x, about 2 sqrt(2) pi long (the wave number is
0.71), and goes from z = -10 to 10 with free-slip walls. The grid has --cells
cells per unit length, and twice as many in the band |z| < --band, where the
billow is. Each further number after --band adds a band with cells half as
large again.

With --waves 4 the domain is four wavelengths long and the start is a sum of
waves of random size and phase. The billows then pair, and at a high Reynolds
number and a weak stratification the flow becomes chaotic. It is still
two-dimensional, so this is not turbulence.

The profile is given once, as background_velocity. The simulation starts from
it, finds the force f that holds it, and gives the velocity without it with
velocity(total=False): that is the billow.

Saves kelvin_helmholtz.png (buoyancy and vorticity at the end) and prints the
growth rate of the small wave and the largest kinetic energy of the
perturbation. The default prints 0.0857 and 5.557e-03 at t = 62;
it takes about 80 s on 8 CPU threads.
With --gif PATH it also saves an animation (needs Pillow). The finer case is
made for a GPU:

    python examples/kelvin_helmholtz.py --cells 18 --device gpu

and so is the chaotic one:

    python examples/kelvin_helmholtz.py --waves 4 --reynolds 4000 --richardson 0.05 \
        --cells 18 --band 6 4 --time 160 --device gpu
"""
import argparse
import math

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--reynolds", type=float, default=1000.0, help="U d / nu")
p.add_argument("--prandtl", type=float, default=1.0, help="nu / kappa")
p.add_argument("--richardson", type=float, default=0.1, help="stratification, see above")
p.add_argument("--cells", type=int, default=9, help="cells per unit length outside the band")
p.add_argument("--band", type=float, nargs="+", default=[3.0],
               help="half the height of the refined band; more numbers: finer bands inside it")
p.add_argument("--waves", type=int, default=1, help="wavelengths in the domain")
p.add_argument("--time", type=float, default=100.0, help="length of the run in d / U")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the billow")
args = p.parse_args()

nu = 1.0 / args.reynolds                 # viscosity: the coefficient in front of lap u
kappa = nu / args.prandtl                # diffusivity of the buoyancy
# The length 2 sqrt(2) pi, rounded to whole blocks of 16 cells (a refined grid is made of blocks).
length = 16 * max(1, round(args.waves * 2 * math.sqrt(2) * math.pi * args.cells / 16)) / args.cells

sim = lattiflow.Simulation(x=(0, length), y=(-10, 10), length=1.0, cells=args.cells, velocity=1.0,
                           viscosity=nu, density=1.0, periodic=(True, False),
                           refine=[((0, -h), (length, h), n + 1) for n, h in enumerate(args.band)],
                           background_velocity=lambda x, z: (np.tanh(z), 0.0),
                           device=args.device, precision=args.precision)
sim.add_scalar(kappa, buoyancy=(0.0, args.richardson), background_gradient=(0.0, 1.0), name="b")
sim.set_boundary("y-", "free_slip")
sim.set_boundary("y+", "free_slip")

k = 2.0 * math.pi / length


# Waves of the start: number in the domain, size, phase.
modes = [(1, 0.01, 0.0)]
if args.waves > 1:
    random = np.random.default_rng(1)
    modes = [(n, 0.01 * random.uniform(0.3, 1), 2 * math.pi * random.random())
             for n in range(1, 3 * args.waves + 1)]


def wave(x, z):
    """Small start disturbance (u, w): stream functions size exp(-z^2 / 2) cos(n k x + phase)."""
    u, w = 0.0, 0.0
    for n, size, phase in modes:
        psi = size * np.exp(-z**2 / 2)
        u = u - z * psi * np.cos(n * k * x + phase)
        w = w + n * k * psi * np.sin(n * k * x + phase)
    return u, w


sim.set_velocity(wave, total=False)                          # on top of the background
print(sim)
print(f"Kelvin-Helmholtz billow, Re = {args.reynolds:g}, Pr = {args.prandtl:g}, "
      f"Ri = {args.richardson:g}: {2**len(args.band) * args.cells} cells per unit length in the shear layer")

history, frames = [], []


def energy(run):
    """Kinetic energy of the perturbation, mean over the domain."""
    u, w = sim.velocity(level=0, total=False)
    history.append((sim.time, 0.5 * np.mean(u**2 + w**2)))


def fields():
    """Total buoyancy and vorticity du/dz - dw/dx."""
    u, w = sim["u"]
    h = sim.cell_size()
    return sim.scalar("b", total=True), np.gradient(u, h, axis=1) - np.gradient(w, h, axis=0)


run = runner.Runner(sim, stop_time=args.time)                # prints the progress lines
run.add_callback(energy, runner.EveryTime(0.5))
if args.gif:
    run.add_callback(lambda run: frames.append((sim.time, *(f.astype("f4") for f in fields()))),
                     runner.EveryTime(args.time / 50))
run.run()

# Growth rate: while the wave is small its energy grows as exp(2 rate t).
t, e = np.array(history).T
small = (e > 1e-5) & (e < 1e-4) & (t <= t[e.argmax()])
if args.waves == 1:
    rate = np.polyfit(t[small], np.log(e[small]), 1)[0] / 2 if small.sum() > 4 else math.nan
    print(f"growth rate {rate:.4f} U / d")
print(f"largest kinetic energy of the perturbation {e.max():.3e} U^2 "
      f"at t = {t[e.argmax()]:.0f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    wide = args.waves > 1                                    # pictures above each other
    fig, axes = plt.subplots(2 if wide else 1, 1 if wide else 2, figsize=(8, 5.6 if wide else 3.9),
                             sharex=wide, sharey=True, layout="constrained")
    height = args.band[0] + (-0.1 if wide else 0.5)
    images = []
    for ax, field, title, colours, lo, hi in zip(axes, fields(), ("buoyancy", "vorticity"),
                                                 ("RdYlBu_r", "RdBu_r" if wide else "viridis"),
                                                 (-4.0, -2.5) if wide else (-3.0, 0.0),
                                                 (4.0, 2.5) if wide else (3.0, 1.5)):
        images.append(ax.imshow(field.T, origin="lower", cmap=colours, vmin=lo, vmax=hi,
                                extent=(0, length, -10, 10)))
        ax.set(xlabel="x / d", ylim=(-height, height), title=title)
        fig.colorbar(images[-1], ax=ax, shrink=0.8)
    axes[0].set_ylabel("z / d")
    heading = fig.suptitle(f"t = {sim.time:.0f} d / U")
    fig.savefig("kelvin_helmholtz.png", dpi=110)
    print("saved kelvin_helmholtz.png")

    if args.gif:                                             # the same colours in every frame
        from matplotlib.animation import FuncAnimation, PillowWriter

        def draw(frame):
            heading.set_text(f"t = {frame[0]:.0f} d / U")
            for image, field in zip(images, frame[1:]):
                image.set_data(field.T)

        FuncAnimation(fig, draw, frames).save(args.gif, writer=PillowWriter(fps=10), dpi=80)
        print(f"saved {args.gif}")
