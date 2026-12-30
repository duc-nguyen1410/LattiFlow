"""Ice melts above warm water: the cold melt water sinks and stirs the water below.

    python examples/melting_ice.py [--device gpu|cpu] [--rayleigh 1e6] [--prandtl 7] [--latent-heat 4]
                                   [--salinity 0] [--cells 64] [--time 60] [--gif PATH]

A closed box of height H, periodic in x with length 2 H: warm water below, ice at its
melting point above y = 0.6 H. No heat goes through the walls. In units of H, of the
temperature difference between water and ice and of the free-fall speed U:

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) lap u + (T - R S) e_y
    dT/dt + u.grad T = 1 / sqrt(Ra Pr) lap T
    at the surface of the ice: u = 0, T = 0, and L times the melting speed = the heat that arrives

T = 1 in the water and T = 0 in the ice at the start. L is the latent heat over the heat
capacity and the temperature difference: 4 for water of 20 degrees Celsius. Water that is
cooled at the ice sinks in plumes, and warm water takes its place. The density is a straight
line in T; that real fresh water is heaviest at 4 degrees is left out (cold_water.py has it).

The script prints the share of the ice that melted, and two checks: the heat of water and
ice together, with the latent heat, stays the same, and the ice took as much heat as the
water gave: L * (water gained) = (heat that the water lost).

With --salinity R the water is salty: S = 1 at the start, R is the density added by the
salt over the density lost by the heat, salt diffuses 10 times slower than heat, and the
melting point is -0.1 S. The melt water is then fresh, so it is lighter than the salty
water around it, and with much salt it stays below the ice and keeps the warm water away.

The default, for 128 x 64 cells, melts 17.5 % of the ice; 17.1 and 17.7 % with 96 and 128
cells. With 96 cells and R = 0.5 it is 17.9 %, hardly another value; with R = 2 it is 15.3 %.

Saves melting_ice.png (the temperature at three times; black line: surface of the ice);
with --gif PATH also an animation (60 frames; needs Pillow).
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--rayleigh", type=float, default=1e6)
p.add_argument("--prandtl", type=float, default=7.0)
p.add_argument("--latent-heat", type=float, default=4.0)
p.add_argument("--salinity", type=float, default=0.0, help="R: effect of the salt on the density over that of the heat")
p.add_argument("--cells", type=int, default=64, help="cells across the height of the box")
p.add_argument("--time", type=float, default=60.0, help="in free-fall times H / U")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the temperature")
args = p.parse_args()

Ra, Pr = args.rayleigh, args.prandtl
nu = (Pr / Ra) ** 0.5            # viscosity: the coefficient in front of lap u
kappa = (Ra * Pr) ** -0.5        # diffusivity: the coefficient in front of lap T
length, bottom_of_ice = 2.0, 0.6

sim = lf.Simulation((length, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=1.0, viscosity=nu,
                    periodic=(True, False),                 # periodic in x, walls in y
                    device=args.device, precision=args.precision)
sim.set_boundary("y-", "wall")                              # no heat and no salt through the walls
sim.set_boundary("y+", "wall")


def ice(x, y):
    return y > bottom_of_ice + 0.01 * np.cos(np.pi * x) + 0.005 * np.cos(5 * np.pi * x)


sim.add_scalar(kappa, buoyancy=(0.0, 1.0), name="T")
sim.set_scalar(lambda x, y: np.where(ice(x, y), 0.0, 1.0), "T")
if args.salinity:
    sim.add_scalar(kappa / 10, buoyancy=(0.0, -args.salinity), scheme="weno5", name="S")
    sim.set_scalar(1.0, "S")
    sim.add_ice(ice, temperature="T", latent_heat=args.latent_heat, salt="S", melting_point=lambda S: -0.1 * S)
else:
    sim.add_ice(ice, temperature="T", latent_heat=args.latent_heat)
print(sim)

names = ["T", "S"] if args.salinity else ["T"]
totals = [sim.solver.total_scalar(i) for i in range(len(names))]
water, warmth = sim.liquid_fraction().mean(), sim["T"].mean()

run = runner.Runner(sim, stop_time=args.time)
snaps = [(0.0, sim["T"], sim.liquid_fraction())]            # for the picture and the animation
run.add_callback(lambda run: snaps.append((sim.time, sim["T"], sim.liquid_fraction())), runner.EveryTime(args.time / 60))
run.run()

gained = sim.liquid_fraction().mean() - water
print(f"ice melted: {100 * gained / (1 - water):.2f} % (largest speed {np.abs(sim['u']).max():.3f})")
print(f"heat for the melting over heat lost by the water: {args.latent_heat * gained / (warmth - sim['T'].mean()):.4f}")
for i, name in enumerate(names):
    print(f"total {'heat' if name == 'T' else 'salt'}: changed by {abs(sim.solver.total_scalar(i) / totals[i] - 1):.1e} of its value")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    x, y = (c.ravel() for c in sim.coordinates())

    def draw(ax, snap):
        """The temperature, and the surface of the ice as a black line."""
        _, T, share = snap
        image = ax.imshow(T.T, origin="lower", cmap="RdYlBu_r", vmin=0, vmax=1, extent=(0, length, 0, 1))
        ax.contour(x, y, share.T, levels=[0.5], colors="k", linewidths=1.5)
        return image

    fig, axes = plt.subplots(1, 3, figsize=(13, 2.7), constrained_layout=True, sharey=True)
    for ax, snap in zip(axes, (snaps[0], snaps[len(snaps) // 4], snaps[-1])):
        image = draw(ax, snap)
        ax.set_title(f"after {snap[0]:.0f} H / U"), ax.set_xlabel("x / H")
    axes[0].set_ylabel("y / H")
    fig.colorbar(image, ax=axes, label="temperature")
    fig.savefig("melting_ice.png", dpi=130)
    print("saved melting_ice.png")

    if args.gif:
        from matplotlib import animation
        fig = plt.figure(figsize=(4.8, 2.4), dpi=100)       # 480 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])

        def frame(k):
            ax.clear()
            ax.set_axis_off()
            draw(ax, snaps[k])

        movie = animation.FuncAnimation(fig, frame, frames=len(snaps))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(snaps)} frames)")
