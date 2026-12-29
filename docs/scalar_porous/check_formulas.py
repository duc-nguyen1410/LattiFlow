"""Code against formula: one time step of LattiFlow vs NumPy.

    python docs/scalar_porous/check_formulas.py

Every formula of the guide (docs/scalar-porous-guide.md) is coded here again
in NumPy, independently of LattiFlow, and one time step from random
populations is compared with LattiFlow's step (CPU, double precision):

  1. scalar  : D2Q5 and D3Q7 streaming, equilibrium h_eq = w C (1 + c.(rho u)/cs2),
               BGK relaxation with tau_s = D / cs2 + 1/2, two scalars at once;
  2. walls   : the three scalar boundary rules (value, zero flux, outflow);
  3. buoyancy: F = F_body - g sum_s beta_s (C_s - C0_s), C_s from the previous step;
  4. porous  : Guo & Zhao (2002) velocity, drag, equilibrium and forcing with
               1/eps, the pressure at the surface of the zone, plus the
               velocity that velocity() reports.

Prints the largest difference for each; all are round-off (1e-16 .. 1e-15).
"""
import numpy as np

import lattiflow as lf

rng = np.random.default_rng(7)


# ---- velocity sets, in LattiFlow's order (include/lattiflow/detail/cell/stencils.hpp)
def d2q9():
    c = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
    w = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
    return c, w


def d3q27_c():
    cx = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1]
    cy = [0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1]
    cz = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1]
    return np.array([cx, cy, cz]).T


def d3q19():
    return d3q27_c()[:19], np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)


def d2q5():
    return d2q9()[0][:5], np.array([1 / 3] + [1 / 6] * 4), 1 / 3


def d3q7():
    return d3q27_c()[:7], np.array([1 / 4] + [1 / 8] * 6), 1 / 4


def opposite(c):
    return np.array([np.flatnonzero((c == -ci).all(axis=1))[0] for ci in c])


# ---- the formulas of the guide ---------------------------------------------
def stream(p, c):
    """Pull streaming, periodic: p_i(x) <- p*_i(x - c_i)."""
    out = np.empty_like(p)
    for i, ci in enumerate(c):
        out[..., i] = np.roll(p[..., i], shift=tuple(ci), axis=tuple(range(len(ci))))
    return out


def upstream_is(ids, c, i, pred):
    """Mask of cells whose upstream neighbour x - c_i satisfies pred(id)."""
    return pred(np.roll(ids, shift=tuple(c[i]), axis=tuple(range(c.shape[1]))))


def feq(rho, u, c, w, inv_eps=1.0):
    """f_eq = w rho [1 + 3 c.u + (4.5 (c.u)^2 - 1.5 u.u) / eps]   (guide eq. P4)."""
    cu = np.einsum("id,d...->...i", c, u)
    usq = (u * u).sum(axis=0)[..., None]
    return w * rho[..., None] * (1 + 3 * cu + inv_eps[..., None] * (4.5 * cu**2 - 1.5 * usq))


def guo(u, F, c, w, inv_eps):
    """F_i = w [3 c.F + (9 (c.u)(c.F) - 3 u.F) / eps]   (guide eq. P5)."""
    cu = np.einsum("id,d...->...i", c, u)
    cF = np.einsum("id,d...->...i", c, F)
    uF = (u * F).sum(axis=0)[..., None]
    return w * (3 * cF + inv_eps[..., None] * (9 * cu * cF - 3 * uF))


def scalar_feq(C, j, c, w, cs2, C0):
    """h_eq = w [C + (C - C0) c.j / cs2], j = rho u, C0: the reference value   (guide eq. S3)."""
    cj = np.einsum("id,d...->...i", c, j)
    return w * (C[..., None] + (C[..., None] - C0) * cj / cs2)


def porous_velocity(rho, j, Fb, eps, nuk, fe):
    """Guo & Zhao (2002): superficial velocity and total force (guide eqs. P6, P7)."""
    v = (j + 0.5 * eps * Fb) / rho
    vm = np.sqrt((v * v).sum(axis=0))
    c0 = 0.5 * (1 + 0.5 * eps * nuk)
    c1 = 0.5 * eps * fe
    u = v / (c0 + np.sqrt(c0**2 + c1 * vm))
    um = np.sqrt((u * u).sum(axis=0))
    F = -rho * eps * (nuk + fe * um) * u + eps * Fb
    return u, F


def zone_surface(f, fs, ids, c, w, nu, Fb, porous):
    """What the links through the surface of a porous zone add to the streamed populations fs (guide eqs. P10, P11)."""
    dim, opp = c.shape[1], opposite(c)
    eps, nuk, fk = np.ones(ids.shape), np.zeros(ids.shape), np.zeros(ids.shape)
    for pid, (e, K, fe) in porous.items():
        eps[ids == pid], nuk[ids == pid], fk[ids == pid] = e, nu / K, fe / np.sqrt(K)
    # j = rho u and F of every cell from f*: eq. P8 with a + b |w|, at most 1/2, for a + b |u|
    rho, js = f.sum(axis=-1), np.einsum("...i,id->d...", f, c)
    jw = js - 0.5 * eps * Fb
    j = jw / (1 - np.minimum(0.5 * eps * (nuk + fk * np.sqrt((jw * jw).sum(axis=0)) / rho), 0.5))
    cj, cF = np.einsum("id,d...->...i", c, j), np.einsum("id,d...->...i", c, 2 * (js - j))
    Q = (4.5 * cj**2 - 1.5 * (j * j).sum(axis=0)[..., None]) / (rho * eps)[..., None]
    wall, add = (ids > 0) & (ids < 128), np.zeros_like(f)
    for i in range(1, len(w)):
        up = lambda a: np.roll(a, shift=tuple(c[i]), axis=tuple(range(dim)))  # the value at x - c_i
        h = c[i] @ c[i] - 1 - (dim - 1) / 3
        E = (fs[..., i] + f[..., opp[i]] - 2 * w[i] - w[i] * (Q[..., i] + up(Q[..., i]))
             + 18 * w[i] * nu * (cj[..., i] - up(cj[..., i])) + 27 / 8 * w[i] * h * (cF[..., i] - up(cF[..., i])))
        add[..., i] = np.where(wall | up(wall), 0, E * (eps - up(eps)) / (eps + up(eps)))
    return add


def reference_step(f, hs, ids, c, w, cs, ws, cs2, tau, taus, Fb, bc, porous, C0s):
    """One full step of the guide's algorithm. bc: id -> (u_w, [(type, value) per scalar]).
    porous: id -> (eps, K, F_eps). Fb: force per cell (buoyancy + body), shape (dim, *shape).
    C0s: reference value of each scalar."""
    dim = c.shape[1]
    opp, opps = opposite(c), opposite(cs)
    nu = (tau - 0.5) / 3
    # flow: streaming + half-way bounce-back from boundary cells, with the density of the cell
    fs = stream(f, c)
    for b, (uw, _) in bc.items():
        for i in range(len(w)):
            m = upstream_is(ids, c, i, lambda a: a == b)
            fs[m, i] = f[m, opp[i]] + 6 * w[i] * f[m].sum(axis=-1) * (c[i] @ np.asarray(uw[:dim]))
    fs = fs + zone_surface(f, fs, ids, c, w, nu, Fb, porous)
    rho = fs.sum(axis=-1)
    j = np.einsum("...i,id->d...", fs, c)
    u = (j + 0.5 * Fb) / rho
    F = Fb.copy()
    inv_eps = np.ones(ids.shape)
    for pid, (eps, K, fe) in porous.items():
        m = ids == pid
        up, Fp = porous_velocity(rho[m], j[:, m], Fb[:, m], eps, nu / K, fe / np.sqrt(K))
        u[:, m], F[:, m], inv_eps[m] = up, Fp, 1 / eps
    om = 1 / tau
    f_new = fs - om * (fs - feq(rho, u, c, w, inv_eps)) + (1 - om / 2) * guo(u, F, c, w, inv_eps)
    # scalars: streaming + scalar boundary rules, relaxation with the mass flux rho u
    h_new = []
    for s, (h, ts) in enumerate(zip(hs, taus)):
        hst = stream(h, cs)
        for b, (_, sbc) in bc.items():
            kind, val = sbc[s]
            for i in range(len(ws)):
                m = upstream_is(ids, cs, i, lambda a: a == b)
                if kind == "value":
                    hst[m, i] = -h[m, opps[i]] + 2 * ws[i] * val
                elif kind == "zero_flux":
                    hst[m, i] = h[m, opps[i]]
                else:  # outflow
                    hst[m, i] = h[m, i]
        C = hst.sum(axis=-1)
        h_new.append(hst - (hst - scalar_feq(C, rho * u, cs, ws, cs2, C0s[s])) / ts)
    return f_new, h_new, u, F


def random_state(shape, c, w, cs, ws, nscalars, amp=0.02):
    dim = len(shape)
    rho = 1 + 0.01 * rng.standard_normal(shape)
    u = 0.03 * rng.standard_normal((dim, *shape))
    f = feq(rho, u, c, w, np.ones(shape)) * (1 + amp * rng.standard_normal((*shape, len(w))))
    hs = [ws * (0.5 + rng.random((*shape, len(ws)))) for _ in range(nscalars)]
    return f, hs


def check(title, shape, lattice, cs_set, tau, diffs, setup=None, gravity=None, body=None,
          porous=None, layout_walls=False):
    """Run one step in LattiFlow and in NumPy; print the largest differences."""
    dim = len(shape)
    c, w = d2q9() if dim == 2 else d3q19()
    cs, ws, cs2 = cs_set
    sim = lf.Solver(shape, lattice=lattice, tau=tau, device="cpu")
    ids = np.zeros(shape, np.uint8)
    bc = {}
    if layout_walls:  # bottom: value wall (moving), top: zero-flux wall, a block of outflow cells
        b1 = sim.add_boundary("wall", velocity=(0.02, 0, 0), scalar=[1.0, 0.3],
                              scalar_bc=["value", "value"])
        b2 = sim.add_boundary("wall", scalar_bc=["zero_flux", "outflow"])
        b3 = sim.add_boundary("wall", scalar_bc=["outflow", "zero_flux"])
        ids[:, 0], ids[:, -1] = b1, b2
        ids[shape[0] // 2, shape[1] // 2] = b3
        bc = {b1: ((0.02, 0, 0), [("value", 1.0), ("value", 0.3)]),
              b2: ((0, 0, 0), [("zero_flux", 0), ("outflow", 0)]),
              b3: ((0, 0, 0), [("outflow", 0), ("zero_flux", 0)])}
    pz = {}
    if porous is not None:
        pid = sim.add_porous(*porous)
        ids[..., : shape[1] // 2] = np.where(ids[..., : shape[1] // 2] == 0, pid, ids[..., : shape[1] // 2])
        eps, K, fe = porous
        pz = {pid: (eps, K, 1.75 / np.sqrt(150 * eps**3) if fe is None else fe)}
    sim.geometry = ids
    D = [0.04, 0.11]
    for d in D:
        sim.add_scalar(d)
    taus = [d / cs2 + 0.5 for d in D]
    f, hs = random_state(shape, c, w, cs, ws, len(D))
    Fbody = np.zeros((dim, *shape))
    if body is not None:
        sim.body_force = body
        Fbody += np.asarray(body, float).reshape((dim,) + (1,) * dim)
    beta, C0 = 0.7, 0.4

    def force(h0):  # body force + buoyancy of scalar 0 (scalar 1 stays passive)
        if gravity is None:
            return Fbody
        g = np.asarray(gravity, float).reshape((dim,) + (1,) * dim)
        return Fbody - g * beta * (h0.sum(axis=-1) - C0)

    if gravity is not None:
        sim.gravity = gravity
        sim.set_buoyancy(0, beta, C0)
    Fb = force(hs[0])  # C from the populations entering the step
    sim.set_populations(f, -1)
    for s, h in enumerate(hs):
        sim.set_populations(h, s)
    sim.run(1)
    C0s = (0 if gravity is None else C0, 0)
    f_ref, h_ref, _, _ = reference_step(f, hs, ids, c, w, cs, ws, cs2, tau, taus, Fb, bc, pz, C0s)
    fluid = (ids == 0) | (ids >= 128)
    df = np.abs(sim.populations(-1)[fluid] - f_ref[fluid]).max()
    dh = max(np.abs(sim.populations(s)[fluid] - h_ref[s][fluid]).max() for s in range(len(D)))
    line = f"{title:44s} flow {df:.1e}   scalars {dh:.1e}"
    if porous is not None:
        # velocity() after the step: rho u = j* - F/2 solved for u (guide eq. P8)
        du = np.abs(sim.velocity()[:, fluid] - velocity_post(sim, c, force(sim.populations(0)), pz, ids, tau)[:, fluid]).max()
        line += f"   velocity() {du:.1e}"
    print(line)
    diffs.append(max(df, dh))


def velocity_post(sim, c, Fb, pz, ids, tau):
    """Velocity from post-collision populations, as the guide's eq. P8."""
    f = sim.populations(-1)
    rho = f.sum(axis=-1)
    jp = np.einsum("...i,id->d...", f, c)
    u = (jp - 0.5 * Fb) / rho
    nu = (tau - 0.5) / 3
    for pid, (eps, K, fe) in pz.items():
        m = ids == pid
        v = (jp[:, m] - 0.5 * eps * Fb[:, m]) / rho[m]
        wv = np.sqrt((v * v).sum(axis=0))
        a, b = 1 - 0.5 * eps * nu / K, 0.5 * eps * fe / np.sqrt(K)
        mag = 2 * wv / (a + np.sqrt(np.maximum(a * a - 4 * b * wv, 0))) if a > 0 else \
            2 * wv / (-a + np.sqrt(a * a + 4 * b * wv))
        u[:, m] = v / (a - b * mag)
    return u


if __name__ == "__main__":
    diffs = []
    print("max |LattiFlow - formula| after one step (fluid and porous cells):")
    check("D2Q5 scalars, periodic, body force", (12, 10), "D2Q9", d2q5(), 0.8, diffs, body=(1e-4, -2e-4))
    check("D3Q7 scalars, periodic, body force", (6, 5, 4), "D3Q19", d3q7(), 0.7, diffs, body=(1e-4, 0, 2e-4))
    check("D2Q5 walls: value / zero flux / outflow", (12, 10), "D2Q9", d2q5(), 0.9, diffs,
          layout_walls=True)
    check("D3Q7 walls: value / zero flux / outflow", (6, 7, 4), "D3Q19", d3q7(), 0.75, diffs,
          layout_walls=True)
    check("D2Q9 buoyancy from scalar 0", (12, 10), "D2Q9", d2q5(), 0.7, diffs, gravity=(0, -1e-3),
          body=(2e-5, 0))
    check("D3Q19 buoyancy from scalar 0", (6, 5, 4), "D3Q19", d3q7(), 0.7, diffs,
          gravity=(0, 0, -1e-3))
    check("D2Q9 porous zone (Ergun F_eps) + walls", (12, 10), "D2Q9", d2q5(), 0.9, diffs,
          porous=(0.45, 0.8, None), body=(3e-4, 1e-4), layout_walls=True)
    check("D2Q9 porous zone, Darcy only, + buoyancy", (12, 10), "D2Q9", d2q5(), 1.2, diffs,
          porous=(0.7, 3.0, 0.0), gravity=(0, -1e-3))
    check("D3Q19 porous zone (F_eps = 0.3)", (6, 6, 4), "D3Q19", d3q7(), 0.8, diffs,
          porous=(0.6, 0.5, 0.3), body=(1e-4, 2e-4, 0))
    worst = max(diffs)
    print(f"largest difference: {worst:.1e}  ->  {'OK' if worst < 1e-13 else 'MISMATCH'}")
    raise SystemExit(bool(worst >= 1e-13))
