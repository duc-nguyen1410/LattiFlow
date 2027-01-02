"""What changes the drag of a post? One gradient answers for every input at once (docs/adjoint-guide.md, section 12).

    python docs/adjoint/simulation_gradient.py            # about 30 s on a CPU, writes simulation_gradient.png

Steady flow past a square post in a channel, Re = 20, with lengths in sides of the post and speeds in inlet speeds.
sim.gradient gives how the drag changes with a small resistance in each cell, with the inlet velocity and with the
outlet pressure. Two checks: the inlet velocity changed by 1 %, and a screen in the cells that lower the drag most.
"""
from pathlib import Path

import numpy as np

import lattiflow as lf
from lattiflow import adjoint

Re = 20.0


def flow(inlet_speed=1.0, rate=None):
    """Steady flow past the post; rate: resistance of each cell (1/time), the force on the fluid is -rho rate u."""
    sim = lf.Simulation((8.0, 4.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=1.0 / Re, density=1.0,
                        periodic=(False, False))
    inlet = sim.set_boundary("x-", "velocity", velocity=(inlet_speed, 0.0))
    outlet = sim.set_boundary("x+", "pressure", pressure=0.0)
    sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "wall")
    post = sim.add_boundary("wall")
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    ids = sim.geometry()
    ids[(abs(x - 2.5) < 0.5) & (abs(y - 2.0) < 0.5)] = post
    sim.set_geometry(ids)
    if rate is not None:                                   # the solver has one more layer of cells at each boundary
        sim.solver.set_brinkman(np.pad(rate, 1) * sim.units.dt)
    sim.set_velocity((inlet_speed, 0.0))
    sim.run(time=60.0)
    return sim, inlet, outlet, post


def plot(sim, gradient, screen, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = np.ma.masked_where(sim.geometry() != 0, gradient / sim.units.dx ** 2)
    top = np.percentile(abs(cells.compressed()), 99)
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    ax.set_facecolor("0.35")                               # the post
    im = ax.imshow(cells.T, origin="lower", extent=(0, 8, 0, 4), cmap="RdBu_r", vmin=-top, vmax=top)
    ax.contour(screen.T, levels=[0.5], origin="lower", extent=(0, 8, 0, 4), colors="k", linewidths=1.2)
    fig.colorbar(im, label="change of the drag with the\nresistance, per area")
    ax.set(xlabel="x", ylabel="y", title="Blue: a little resistance here lowers the drag of the post")
    fig.savefig(path, dpi=150)


def main():
    sim, inlet, outlet, post = flow()
    r = sim.gradient(adjoint.force(post, (1.0, 0.0)))
    print(f"drag {r['objective']:.5f}, sim.force {sim.force(post)[0]:.5f}, converged {r['converged']} after {r['steps']} steps")
    by_speed = r["boundary_gradient"][inlet, 0]
    print(f"d(drag)/d(inlet velocity) = {by_speed:.4f}, d(drag)/d(outlet pressure) = {r['boundary_gradient'][outlet, 3]:.4f}")
    low, high = (s.force(p)[0] for s, _, _, p in (flow(0.99), flow(1.01)))
    print(f"two runs with the inlet velocity 0.99 and 1.01: {(high - low) / 0.02:.4f}")

    gradient = np.where(sim.geometry() == 0, r["gradient"], 0.0)
    screen = gradient < np.sort(gradient, axis=None)[100]  # the 100 cells that lower the drag most
    rate = np.where(screen, 0.1, 0.0)
    with_screen, _, _, post = flow(rate=rate)
    print(f"a screen of rate 0.1 in {screen.sum()} cells: change of the drag {(gradient * rate).sum():.5f} by the gradient, "
          f"{with_screen.force(post)[0] - sim.force(post)[0]:.5f} by a run")
    plot(sim, gradient, screen, Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
