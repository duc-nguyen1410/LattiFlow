"""Hybrid compressible lattice Boltzmann method on D2Q9: a small NumPy prototype.

Mass and momentum: f_i on D2Q9 with a recursive-regularized (HRR) collision.
Energy: the entropy s = ln(T)/(gamma-1) - ln(rho), solved by finite volumes
(MUSCL, van Albada limiter, upwind face values) with Heun's method (RK2), on
the same grid and the same time step. Ideal gas p = rho T (lattice units,
gas constant r = 1, so T = theta * cs^2 with theta = p / (rho cs^2)).

Lattice units: dx = dt = 1, cs^2 = 1/3, periodic grid of nx x ny cells.
Formulas and their sources are in docs/compressible/design.md, section 3.
energy="total" (FV total energy) and "lbm_total" (population-based flux) are
the variants compared in section 4.5; both are unstable in 2D as written.

One time step (`Hybrid.step`):
  1. rho, u from f; theta from rho and s;
  2. HRR collision with the correction term psi (missing third-order moments
     and the trace correction), then streaming;
  3. rho, u at the new time; s advanced with RK2 (stage 1 uses the fields at
     t, stage 2 the fields at t + 1); theta at t + 1.

    sim = Hybrid(rho, ux, uy, T, gamma=1.4, mu=1e-3, sigma=0.5)
    sim.run(100)
    sim.rho, sim.ux, sim.uy, sim.T, sim.p
"""
import numpy as np

CS2 = 1.0 / 3.0
C = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
CX = C[:, 0, None, None].astype(float)
CY = C[:, 1, None, None].astype(float)
WQ = W[:, None, None]
# Hermite polynomials of the velocity set, shape (9, 1, 1)
HXX, HYY, HXY = CX * CX - CS2, CY * CY - CS2, CX * CY
HXXY, HXYY = HXX * CY, CX * HYY


# ---------------------------------------------------------------- differences
def shift(a, i, axis):
    """a at the neighbour i cells away along axis (periodic)."""
    return np.roll(a, -i, axis=axis)


def d_central(a, axis):
    return 0.5 * (shift(a, 1, axis) - shift(a, -1, axis))


def d_iso(a):
    """Isotropic gradient (1/cs^2) sum_i w_i c_i a(x + c_i), second order."""
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    for (cx, cy), w in zip(C[1:], W[1:]):
        an = np.roll(a, (-cx, -cy), axis=(0, 1))
        gx += w * cx * an
        gy += w * cy * an
    return gx / CS2, gy / CS2


def d_upwind(a, u, axis):
    """First-order upwind derivative of a, upwind on the sign of u."""
    back = a - shift(a, -1, axis)
    fwd = shift(a, 1, axis) - a
    return np.where(u > 0, back, fwd)


def muscl_faces(s, axis, kappa=1.0 / 3.0, eps=1e-12):
    """Left and right states at the face i+1/2 (MUSCL, van Albada)."""
    dm = s - shift(s, -1, axis)          # s_i - s_{i-1}
    dp = shift(s, 1, axis) - s           # s_{i+1} - s_i
    lim = (2 * dm * dp + eps) / (dm * dm + dp * dp + eps)
    lim = np.maximum(lim, 0.0)
    sl = s + 0.25 * lim * ((1 - kappa * lim) * dm + (1 + kappa * lim) * dp)
    # right state of face i+1/2 is the "minus" side of cell i+1
    sr_cell = s - 0.25 * lim * ((1 - kappa * lim) * dp + (1 + kappa * lim) * dm)
    return sl, shift(sr_cell, 1, axis)


# --------------------------------------------------------------- equilibrium
def feq(rho, ux, uy, theta):
    """Third-order Hermite equilibrium with the local temperature (D2Q9 keeps
    the xxy and xyy terms; xxx and yyy are missing and corrected by psi)."""
    t1 = CS2 * (theta - 1.0)
    axx, ayy, axy = ux * ux + t1, uy * uy + t1, ux * uy
    axxy, axyy = (ux * ux + t1) * uy, ux * (uy * uy + t1)
    cu = CX * ux + CY * uy
    return WQ * rho * (1 + cu / CS2
                       + (axx * HXX + ayy * HYY + 2 * axy * HXY) / (2 * CS2**2)
                       + (axxy * HXXY + axyy * HXYY) / (2 * CS2**3))


def hermite2(a_xx, a_yy, a_xy, ux=None, uy=None):
    """Populations w_i [H2:a/(2cs^4) + recursive third-order terms/(2cs^6)]."""
    out = (a_xx * HXX + a_yy * HYY + 2 * a_xy * HXY) / (2 * CS2**2)
    if ux is not None:  # recursive a1_xxy, a1_xyy (Coreixas et al. 2017)
        a_xxy = 2 * ux * a_xy + uy * a_xx
        a_xyy = 2 * uy * a_xy + ux * a_yy
        out = out + (a_xxy * HXXY + a_xyy * HXYY) / (2 * CS2**3)
    return WQ * out


# -------------------------------------------------------------------- solver
class Hybrid:
    def __init__(self, rho, ux, uy, T, gamma=1.4, mu=1e-3, Pr=0.71, sigma=0.5,
                 upwind_psi=True, trace_fix=True, energy="entropy"):
        self.g, self.mu, self.Pr, self.sigma = gamma, mu, Pr, sigma
        self.upwind_psi, self.trace_fix = upwind_psi, trace_fix
        self.psi_on, self.traceless, self.recursive = True, True, True  # switches for tests
        self.energy = energy  # "entropy": s = ln T/(gamma-1) - ln rho; "total": E
        self.lam_adv = True   # total energy: Rusanov speed gamma |u| (else |u| + c)
        self.beta = 0.0       # lbm_total: weight of the upwind link value
        self.cp = gamma / (gamma - 1.0)
        self.kappa = mu * self.cp / Pr
        rho, ux, uy, T = (np.array(a, dtype=float) for a in (rho, ux, uy, T))
        if energy == "entropy":
            self.s = np.log(T) / (gamma - 1.0) - np.log(rho)
        else:
            self.s = rho * (T / (gamma - 1.0) + 0.5 * (ux * ux + uy * uy))
        self.f = feq(rho, ux, uy, T / CS2)
        self.time = 0
        self._moments()

    # rho, u from f; T from rho, u and the energy variable (self.s: s or E)
    def _moments(self):
        f = self.f
        self.rho = f.sum(0)
        self.ux = (CX * f).sum(0) / self.rho
        self.uy = (CY * f).sum(0) / self.rho
        self.T = self._temperature(self.rho, self.s, self.ux, self.uy)

    def _temperature(self, rho, s, ux, uy):
        if self.energy == "entropy":
            return np.exp((self.g - 1.0) * (s + np.log(rho)))
        return (self.g - 1.0) * (s / rho - 0.5 * (ux * ux + uy * uy))

    @property
    def p(self):
        return self.rho * self.T

    @property
    def theta(self):
        return self.T / CS2

    # velocity gradients (isotropic, second order)
    @staticmethod
    def _grad_u(ux, uy):
        dxux, dyux = d_iso(ux)
        dxuy, dyuy = d_iso(uy)
        return dxux, dyux, dxuy, dyuy

    def collide_stream(self):
        rho, ux, uy, th = self.rho, self.ux, self.uy, self.theta
        p = rho * self.T
        tau = self.mu / p + 0.5
        dxux, dyux, dxuy, dyuy = self._grad_u(ux, uy)
        div = dxux + dyuy

        # correction term psi: second moments Psi_xx, Psi_yy
        gx = rho * ux * (1.0 - th - ux * ux)  # Gamma_x = rho u_x (1 - theta - u_x^2)
        gy = rho * uy * (1.0 - th - uy * uy)
        if self.upwind_psi:
            psi_xx, psi_yy = d_upwind(gx, ux, 0), d_upwind(gy, uy, 1)
        else:
            psi_xx, psi_yy = d_central(gx, 0), d_central(gy, 1)
        if self.trace_fix:  # E2 = p ((D+2)/D - gamma) div u: zero bulk viscosity
            e2 = p * (2.0 - self.g) * div
            psi_xx, psi_yy = psi_xx + e2, psi_yy + e2
        if not self.psi_on:
            psi_xx, psi_yy = 0 * psi_xx, 0 * psi_yy
        zero = np.zeros_like(rho)
        psi = hermite2(psi_xx, psi_yy, zero)

        fe = feq(rho, ux, uy, th)
        # off-equilibrium second moments: projection (+ psi/2) and finite differences
        fn = self.f - fe
        pi_xx = (HXX * fn).sum(0) + 0.5 * psi_xx
        pi_yy = (HYY * fn).sum(0) + 0.5 * psi_yy
        pi_xy = (HXY * fn).sum(0)
        tr = 0.5 * (pi_xx + pi_yy) * self.traceless  # keep the projected part traceless too
        pi_xx, pi_yy = pi_xx - tr, pi_yy - tr
        fd = -tau * p
        fd_xx, fd_yy = fd * (dxux - dyuy), fd * (dyuy - dxux)
        fd_xy = fd * (dyux + dxuy)
        s = self.sigma
        a_xx = s * pi_xx + (1 - s) * fd_xx
        a_yy = s * pi_yy + (1 - s) * fd_yy
        a_xy = s * pi_xy + (1 - s) * fd_xy

        fpost = fe + (1 - 1 / tau) * hermite2(a_xx, a_yy, a_xy, *((ux, uy) if self.recursive else ())) \
            + 0.5 * psi  # a1 already holds +psi/2: total (1 - 1/(2 tau)) psi on f-bar
        self.fpost = fpost
        for i, (cx, cy) in enumerate(C):
            self.f[i] = np.roll(fpost[i], (cx, cy), axis=(0, 1))

    def _energy_lbm_flux(self, E, rho, ux, uy, beta):
        """Conservative E update with the convective flux rho u H carried by the
        post-collision populations (Zhao et al. 2020): on the link x -> x + c_i
        the flux is f*_i(x) H_link, H = (E + p)/rho, H_link a blend of the centred
        and the upwind (source-cell) value with weight beta on upwind.
        Returns -div(rho u H) per step."""
        T = self._temperature(rho, E, ux, uy)
        H = (E + rho * T) / rho
        out = np.zeros_like(E)
        fp = self.fpost
        for i, (cx, cy) in enumerate(C[1:], start=1):
            Hn = np.roll(H, (-cx, -cy), axis=(0, 1))           # H(x + c_i)
            link = fp[i] * ((1 - beta) * 0.5 * (H + Hn) + beta * H)  # flux x -> x + c_i
            out -= link - np.roll(link, (cx, cy), axis=(0, 1))     # out minus in
        return out

    # right-hand side of the energy equation: conservative total energy E
    def _rhs_total(self, E, rho, ux, uy):
        g = self.g
        T = self._temperature(rho, E, ux, uy)
        p = rho * T
        lam_c = np.sqrt(g * np.maximum(T, 0))
        div = np.zeros_like(E)
        for axis, u in ((0, ux), (1, uy)):
            El, Er = muscl_faces(E, axis)
            pl, pr = muscl_faces(p, axis)
            ul, ur = muscl_faces(u, axis)
            lam = self.g * np.abs(u) if self.lam_adv else np.abs(u) + lam_c
            lam = np.maximum(lam, shift(lam, 1, axis))       # Rusanov speed at the face
            F = 0.5 * ((El + pl) * ul + (Er + pr) * ur) - 0.5 * lam * (Er - El)
            div += F - shift(F, -1, axis)
        return -div + self._energy_diffusive(T, ux, uy)

    def _energy_diffusive(self, T, ux, uy):
        """Viscous work div(tau . u) and conduction div(kappa grad T), centred."""
        dxux, dyux, dxuy, dyuy = self._grad_u(ux, uy)
        txx = self.mu * (dxux - dyuy)                         # traceless viscous stress
        txy = self.mu * (dyux + dxuy)
        work = d_central(txx * ux + txy * uy, 0) + d_central(txy * ux - txx * uy, 1)
        lap = (shift(T, 1, 0) + shift(T, -1, 0) + shift(T, 1, 1) + shift(T, -1, 1) - 4 * T)
        return work + self.kappa * lap

    # right-hand side of the entropy equation
    def _rhs(self, s, rho, ux, uy):
        if self.energy != "entropy":
            return self._rhs_total(s, rho, ux, uy)
        g = self.g
        T = self._temperature(rho, s, ux, uy)
        adv = np.zeros_like(s)
        for axis, u in ((0, ux), (1, uy)):
            sl, sr = muscl_faces(s, axis)
            uf = 0.5 * (u + shift(u, 1, axis))
            sf = np.where(uf > 0, sl, sr)          # upwind (Rusanov with |u|)
            adv += u * (sf - shift(sf, -1, axis))
        # conduction: div(kappa grad T), compact second-order
        lap = (shift(T, 1, 0) + shift(T, -1, 0) + shift(T, 1, 1) + shift(T, -1, 1) - 4 * T)
        dxux, dyux, dxuy, dyuy = self._grad_u(ux, uy)
        div = dxux + dyuy
        phi = self.mu * (2 * dxux**2 + 2 * dyuy**2 + (dxuy + dyux)**2 - div**2)
        return -adv + (self.kappa * lap + phi) / (rho * T)

    def step(self):
        rho0, ux0, uy0, s0 = self.rho, self.ux, self.uy, self.s
        if self.energy == "lbm_total":  # conservative E, flux from the populations
            diff = self._energy_diffusive(self.T, ux0, uy0)
            self.collide_stream()
            self.s = s0 + self._energy_lbm_flux(s0, rho0, ux0, uy0, self.beta) + diff
            self._moments()
            self.time += 1
            return
        L1 = self._rhs(s0, rho0, ux0, uy0)
        self.collide_stream()
        f = self.f
        rho1 = f.sum(0)
        ux1, uy1 = (CX * f).sum(0) / rho1, (CY * f).sum(0) / rho1
        s1 = s0 + L1
        L2 = self._rhs(s1, rho1, ux1, uy1)
        self.s = s0 + 0.5 * (L1 + L2)
        self._moments()
        self.time += 1

    def run(self, n):
        for _ in range(n):
            self.step()
        return self

    def finite(self):
        return bool(np.isfinite(self.f).all() and (self.T > 0).all() and (self.rho > 0).all())
