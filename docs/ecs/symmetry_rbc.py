"""Symmetries in the ECS layer, checked on the Rayleigh-Benard box
(docs/ecs-guide.md section 6).

    python docs/ecs/symmetry_rbc.py        # about 20 s on a GPU; prints only

R = fmap.reflect(., 0): mirror x -> L - x (cell i -> nx - 1 - i, each
population to the direction with c_x reversed). S(a) = fmap.shift(., a, 0).
1. R R = I, R F^T = F^T R, S(a) S(-a) = I, S(3) = np.roll by 3 cells, on a
   state with growing rolls (not symmetric itself).
2. Conduction state at Ra = 1900: the double unstable eigenvalue splits into
   one mode with R v = v and one with R v = -v (symmetry=R and symmetry=-R).
3. Newton with symmetry=R from (x + R x)/2 of the unsymmetric state: a
   poor guess. The roll at Ra = 2500 by Newton in the subspace R x = x; the neutral
   translation mode d x / d s: present in the full spectrum (multiplier 1),
   removed by project_neutral=True, absent in the R-symmetric subspace (it
   is antisymmetric).
"""
import numpy as np

import rbc_box


def main():
    from lattiflow import ecs
    s = rbc_box.box(2500, noise=0.02)
    t_diff = rbc_box.diffusive_time(s)
    T = int(0.2 * t_diff) | 1
    s.run(int(1.0 * t_diff))
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    R = lambda v: fmap.reflect(v, 0)
    nrm = np.linalg.norm
    print(f"state not symmetric: |R x - x| / |x| = {nrm(R(x) - x) / nrm(x):.1e}")
    print(f"R R x = x:           {nrm(R(R(x)) - x) / nrm(x):.1e}")
    print(f"R F(x) = F(R x):     {nrm(R(fmap(x, T)) - fmap(R(x), T)) / nrm(x):.1e}")
    print(f"S(0.37) S(-0.37) x = x: {nrm(fmap.shift(fmap.shift(x, 0.37, 0), -0.37, 0) - x) / nrm(x):.1e}")
    roll = lambda v, k: np.concatenate([np.roll(p.reshape(32, 16, -1), -k, axis=0).ravel()
                                         for p in (v[:fmap.n_flow], v[fmap.n_flow:])])
    print(f"S(3) x = roll by -3:   {nrm(fmap.shift(x, 3, 0) - roll(x, 3)) / nrm(x):.1e}")
    print(f"S(a) F(x) = F(S(a) x), a = 3: {nrm(fmap.shift(fmap(x, T), 3, 0) - fmap(fmap.shift(x, 3, 0), T)) / nrm(x):.1e}")

    # 2. conduction state at Ra 1900
    c = rbc_box.box(1900)
    fc = ecs.FlowMap(c)
    xc = fc.state()
    eq = ecs.newton(fc, xc, T, tol=1e-11 * nrm(xc), krylov_dim=40, krylov_dim_min=5)
    Rc = lambda v: fc.reflect(v, 0)
    for name, sym in (("full space", None), ("R v = v", Rc), ("R v = -v", lambda v: -Rc(v))):
        st = ecs.stability(fc, eq.x, T, n=40, tol=1e-8, nconv=2, nmodes=2, symmetry=sym)
        lam = st.growth_rate[:2].real * t_diff
        par = ecs.parity(Rc, st.modes[:, :2])
        print(f"conduction, Ra 1900, {name:10s}: growth rates {lam[0]:+.6f}, {lam[1]:+.6f}; "
              f"parity {par[0]:+.3f}, {par[1]:+.3f}")

    # what not to do: symmetrise a guess that is far from symmetric
    bad = ecs.newton(fmap, x, T, tol=1e-11 * nrm(x), krylov_dim=40, krylov_dim_min=5, symmetry=R)
    st = ecs.stability(fmap, bad.x, T, n=40, tol=1e-8, nconv=2, nmodes=1)
    print(f"Newton from (x + R x) / 2 of the unsymmetric state: converged {bad.success}, leading multiplier "
          f"{abs(st.multiplier[0]):.3f}, mass change {fmap.mass(bad.x) - fmap.mass(x):+.2f}")

    # 3. symmetric roll at Ra 2500: Newton without symmetry, move the roll to the
    # phase where it is mirror-symmetric, then Newton in the subspace R x = x
    r = ecs.newton(fmap, x, T, tol=1e-11 * nrm(x), krylov_dim=40, krylov_dim_min=5)
    a = np.linspace(0, 16, 321)
    asym = [nrm(R(fmap.shift(r.x, ai, 0)) - fmap.shift(r.x, ai, 0)) for ai in a]
    a0 = a[int(np.argmin(asym))]
    xs = fmap.shift(r.x, a0, 0)
    print(f"roll (no symmetry imposed): |R x - x| / |x| = {nrm(R(r.x) - r.x) / nrm(r.x):.1e}; "
          f"after a shift of {a0:.2f} cells {nrm(R(xs) - xs) / nrm(xs):.1e}")
    r = ecs.newton(fmap, xs, T, tol=1e-11 * nrm(x), krylov_dim=40, krylov_dim_min=5, symmetry=R)
    xr = r.x
    print(f"roll with symmetry=R: converged {r.success} in {len(r.history) - 1} iterations, residuals "
          + ", ".join(f"{h / nrm(xr):.1e}" for h in r.history)
          + f"; |R x - x| / |x| = {nrm(R(xr) - xr) / nrm(xr):.1e}; mass change {fmap.mass(xr) - fmap.mass(x):+.1e}")
    ds = fmap.shift_derivative(xr, 0)
    print(f"  d x / d s: parity {ecs.parity(R, ds[:, None])[0]:+.3f}; "
          f"|DF ds - ds| / |ds| = {nrm(ecs.jacobian_vector(fmap, xr, ds, T) - ds) / nrm(ds):.1e}")
    for name, kw in (("full space", {}), ("project_neutral", dict(project_neutral=True)),
                     ("symmetry=R", dict(symmetry=R))):
        st = ecs.stability(fmap, xr, T, n=40, tol=1e-8, nconv=2, nmodes=2, **kw)
        mu = st.multiplier[:3]
        print(f"  roll, {name:15s}: leading multipliers " + ", ".join(f"{abs(m):.6f}" for m in mu)
              + "; growth rates " + ", ".join(f"{v.real * t_diff:+.4f}" for v in st.growth_rate[:3]))


if __name__ == "__main__":
    main()
