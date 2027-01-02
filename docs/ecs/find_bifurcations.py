"""Find the onset of convection and go on to the rolls behind it (docs/ecs-guide.md, section 5.2).

    python docs/ecs/find_bifurcations.py          # 10 s on a CPU

Box of rbc_box.py with H = 16 cells. ecs.continuation follows the layer at rest in the Rayleigh number,
ecs.bifurcations finds where rolls begin, ecs.switch_branch gives the first rolls, and ecs.continuation
follows them. ecs.find_symmetries then lists the mirrors and shifts of both states.
"""
import numpy as np

import rbc_box


def main():
    import lattiflow as lf
    from lattiflow import ecs
    lf.initialize(num_threads=1)                             # so small a grid is slower with more threads
    sim = rbc_box.box(1600)
    set_ra = lambda ra: rbc_box.set_ra(sim, ra)
    steps = int(0.2 * rbc_box.diffusive_time(sim)) | 1       # time of the flow map: odd
    fmap = ecs.FlowMap(sim)
    x0 = fmap.state()
    newton = dict(tol=1e-10 * np.linalg.norm(x0), krylov_dim=40)

    def nusselt(p):
        set_ra(p.mu)                                         # the velocity includes half the force of this point
        fmap.set_state(p.x)
        return rbc_box.nusselt(sim)

    rest = ecs.continuation(fmap, set_ra, x0, 1600.0, 100.0, steps, mu_end=1850.0, compute_stability=True,
                            stability_kw=dict(n=40, nconv=2, nmodes=3), **newton)
    for p in rest:
        print(f"at rest: Ra {p.mu:7.2f}, growth rate {p.stability.growth_rate[0].real * rbc_box.diffusive_time(sim):+.4f} kappa/H^2")
    b = ecs.bifurcations(rest)[0]
    print(f"{b.kind} at Ra {b.mu:.2f}")

    first = ecs.switch_branch(fmap, set_ra, b, **newton)
    rolls = ecs.continuation(fmap, set_ra, first.x, first.mu, first.mu - b.mu, steps, mu_end=2000.0, **newton)
    for p in rolls:
        print(f"rolls:   Ra {p.mu:7.2f}, Nu {nusselt(p):.6f}")

    for name, p in (("at rest", b), ("rolls", first)):
        set_ra(p.mu)
        found = ecs.find_symmetries(fmap, p.x)
        print(f"symmetries of the state {name}: {found}")
    again = ecs.newton(fmap, first.x, steps, symmetry=found, **newton)
    print(f"Newton with the symmetries of the rolls: converged {again.success}, "
          f"distance to the first rolls {ecs.symmetry_distance(fmap, first.x, again.x):.1e}")


if __name__ == "__main__":
    main()
