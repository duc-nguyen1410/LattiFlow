// Finite-volume scalars (ScalarScheme::Weno5: fifth-order WENO-Z face values;
// ScalarScheme::Muscl: limited face values that make no new maxima or minima; and a few
// simple ones; docs/algorithms/weno_scalar.md), beside the lattice Boltzmann flow. The
// scalar is one value C per cell; the flow is unchanged.
//
//   d(rho C)/dt + div(J C) = D lap C + Q
//
// J is the mass flux that the links of the lattice carry through the faces
// (link_flux.hpp), so that rho(t + 1) - rho(t) = - div J holds to round-off. What
// is stored and output is C; what is moved between the cells is rho C. A constant
// C therefore stays constant to round-off in any flow, and the kept total is
// sum rho C.
//
// Time: the flow makes a window of m steps, J is summed over them, and one
// SSP-RK3 or SSP-RK2 step of the scalar (fv_stages) covers the window
// (solver_impl.hpp, advance_fv). Stage: a (rho C)_0 + b (rho C + R(C)), divided by the
// density at the time of the stage, which goes linearly from rho_0 to rho_1 = rho_0 - div J,
//   R = Q - sum_axes (F_{i+1/2} - F_{i-1/2}),
//   F_{i+1/2} = J_{i+1/2} C_f - D (C_{i+1} - C_i),
// C_f the value at the face from the upwind side (sign of J): WenoFaces, MusclFaces.
//
// Walls (boundary cells next to the fluid along an axis): the diffusive flux is 0
// (zero flux) or that to the wall value C_w over half a cell, -2 D (C_w - C) (sign
// along the axis). The faces near a wall read ghost values beyond it, mirrored
// about the wall face: C_ghost = C_mirror (zero flux) or 2 C_w - C_mirror (value),
// or C_w where the flow comes in, and with limited face values (the mirrored value would
// double the slope, and a cell could give away more than it has).
// With a fixed flux q, or a Robin condition q = h (C_inf - C_w), all that crosses the face
// is q into the fluid, as for a lattice scalar (scalar.hpp). The ghost values continue the
// slope at the wall, C_ghost = C_mirror + n q / D, n the distance between the two cells
// (less where the grid does not resolve that slope: FvWall::rise).
// Mass through the boundaries of a cell: E = rho_0 - rho_1 - div J of the faces
// between fluid cells, whatever the rule of the boundary is. fv_divergence() gives
// it to the faces with a normal velocity or a pressure; it carries C_w in and C out
// (fixed value), C both ways (outflow, so that backflow brings no new value in) or
// nothing (zero flux). Without such a face (a body with an interpolated wall, where
// the flow does not keep the mass exactly) it carries the C of the cell.
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/eddy_diffusivity.hpp"
#include "lattiflow/detail/cell/grid.hpp"

namespace lattiflow::detail {

// Periodic wrap for shifts of up to three cells (any grid size).
KOKKOS_FORCEINLINE_FUNCTION int fv_wrap(int v, int n) {
  v %= n;
  return v < 0 ? v + n : v;
}

template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_sq(Real x) {
  return x * x;
}

// WENO5-Z value at the face between c and d, upwind cell c (Borges et al.
// 2008, weights with the square of tau5 / (beta + eps), eps = 1e-20). In single
// precision the ratio is capped at 1e15, so that its square cannot overflow
// next to a flat region (beta = 0); the cap leaves the weights unchanged in
// practice (the capped weight dominates either way).
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real weno5z_face(Real a, Real b, Real c, Real d, Real e) {
  const Real k13 = Real(13.0 / 12.0), q = Real(0.25), eps = Real(1e-20);
  const Real b0 = k13 * fv_sq(a - 2 * b + c) + q * fv_sq(a - 4 * b + 3 * c);
  const Real b1 = k13 * fv_sq(b - 2 * c + d) + q * fv_sq(b - d);
  const Real b2 = k13 * fv_sq(c - 2 * d + e) + q * fv_sq(3 * c - 4 * d + e);
  const Real t = Kokkos::fabs(b0 - b2);
  Real r0 = t / (b0 + eps), r1 = t / (b1 + eps), r2 = t / (b2 + eps);
  if constexpr (sizeof(Real) < 8) {
    const Real cap = Real(1e15);
    r0 = r0 < cap ? r0 : cap;
    r1 = r1 < cap ? r1 : cap;
    r2 = r2 < cap ? r2 : cap;
  }
  const Real w0 = Real(0.1) * (1 + fv_sq(r0)), w1 = Real(0.6) * (1 + fv_sq(r1)),
             w2 = Real(0.3) * (1 + fv_sq(r2));
  return (w0 * (2 * a - 7 * b + 11 * c) + w1 * (-b + 5 * c + 2 * d) + w2 * (2 * c + 5 * d - e)) /
         (6 * (w0 + w1 + w2));
}

// Limiter of van Albada, van Leer & Roberts (1982) for two differences in a row,
// s = 2 p q / (p^2 + q^2), and 0 where p and q have opposite signs (a maximum or minimum).
// It is found from their ratio: no small number is needed that would set a scale for C.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real van_albada(Real p, Real q) {
  if (!((p > 0 && q > 0) || (p < 0 && q < 0))) return Real(0);
  const Real r = Kokkos::fabs(p) < Kokkos::fabs(q) ? p / q : q / p;
  return 2 * r / (1 + r * r);
}

// MUSCL value at the face between c and d, upwind cell c, b the cell behind it: kappa = 1/3,
//   C_f = c + s/4 [(1 - s/3) p + (1 + s/3) q],  p = c - b, q = d - c, s = van_albada(p, q).
// It lies between c and d: C_f - c is at most 0.547 q and at most 0.663 p.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real muscl_face(Real b, Real c, Real d) {
  const Real p = c - b, q = d - c, s = van_albada(p, q), t = s * Real(1.0 / 3.0);
  return c + Real(0.25) * s * ((1 - t) * p + (1 + t) * q);
}

// Whether the face values of a scheme make no new maxima or minima, as long as a cell keeps
// enough (fv_loss).
KOKKOS_INLINE_FUNCTION bool fv_limited(ScalarScheme scheme) {
  return scheme == ScalarScheme::Muscl || scheme == ScalarScheme::MusclMinmod ||
         scheme == ScalarScheme::Upwind1;
}

// The value at the face between v[reach - 1] and v[reach], of 2 reach values along
// the axis (ghost values beyond walls); forward: the flow goes towards v[reach].
// parts: the kernels can cover a part of a window (fv_parts).
struct WenoFaces {
  static constexpr int reach = 3;
  static constexpr bool parts = false;
  static constexpr const char* label = "lattiflow::weno_stage";
  static constexpr ScalarScheme scheme = ScalarScheme::Weno5;
  template <class Real>
  KOKKOS_FORCEINLINE_FUNCTION Real operator()(const Real* v, bool forward) const {
    return forward ? weno5z_face(v[0], v[1], v[2], v[3], v[4])
                   : weno5z_face(v[5], v[4], v[3], v[2], v[1]);
  }
};
// WenoFaces for a part of a window: a scalar on cells finer than those of the flow.
struct FineWenoFaces : WenoFaces {
  static constexpr bool parts = true;
  static constexpr const char* label = "lattiflow::fine_weno_stage";
};
// All other schemes: one kernel, since they are cheap beside the rest of it.
struct MusclFaces {
  static constexpr int reach = 2;
  static constexpr bool parts = true;
  static constexpr const char* label = "lattiflow::muscl_stage";
  ScalarScheme scheme = ScalarScheme::Muscl;
  template <class Real>
  KOKKOS_FORCEINLINE_FUNCTION Real operator()(const Real* v, bool forward) const {
    const Real b = forward ? v[0] : v[3], c = forward ? v[1] : v[2], d = forward ? v[2] : v[1];
    if (scheme == ScalarScheme::Muscl) return muscl_face(b, c, d);
    switch (scheme) {
      case ScalarScheme::MusclMinmod: {
        const Real p = c - b, q = d - c;
        return (p > 0) != (q > 0) ? c : c + Real(0.5) * (Kokkos::fabs(p) < Kokkos::fabs(q) ? p : q);
      }
      case ScalarScheme::Upwind3: return c + (c - b) * Real(1.0 / 6.0) + (d - c) * Real(1.0 / 3.0);
      case ScalarScheme::Upwind1: return c;
      default: return Real(0.5) * (c + d);  // Centered2
    }
  }
};
// Flux through that face: mass flux jf, diffusivity D.
template <class Faces, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_flux(const Faces& faces, const Real* v, Real jf, Real D) {
  const Real cf = faces(v, jf > 0);
  return jf * cf - D * (v[Faces::reach] - v[Faces::reach - 1]);
}

// Runge-Kutta stages of a scheme (fv_rk below). Without diffusion a wave grows with two stages if
// the face values are centred, or close to it (Weno5): by 7.8e-3 and 1.2e-3 per window at
// m sum_a |j_a| / rho = 1/2. With three stages both decay, and the upwind ones with two.
inline int fv_stages(ScalarScheme scheme) {
  return scheme == ScalarScheme::Weno5 || scheme == ScalarScheme::Centered2 ? 3 : 2;
}
inline std::string fv_name(ScalarScheme scheme) {  // for messages
  constexpr const char* names[] = {"Lattice", "Weno5",   "Muscl",    "MusclMinmod",
                                   "Upwind3", "Upwind1", "Centered2"};
  return std::string("ScalarScheme::") + names[int(scheme)];
}

// Largest CFL number of a window of Weno5. Not more: from 0.65 on, round-off grows at a front that moves with the
// stream (three stages; at 0.8 to 3e-3 and at 1 to 0.3 of a step), far below the 1.43 of a single wave.
constexpr double kFvCfl = 0.5;
// Largest (C_f - c) / (c - b) of muscl_face; at the face of a finer level with the
// distance of c to the nearest value around it instead: 0.3 + 0.663 * 0.6 = 0.698 (FvBoundCoarse).
constexpr double kFvUp = 0.663, kFvSlope = 0.703;
// Bounds of a scheme with limited face values. Each stage is an average of the values around a
// cell, so that it makes no new maximum or minimum, as long as the weight of the cell itself,
//   rho - (1 + kFvSlope) (mass that leaves the cell) - 2 dim D m - rate m,
// is not negative (a face at a wall with a fixed value counts 2 D instead of D: at most 4 dim D m).
// fv_loss: what a cell can lose per flow step, from flux = sum over the axes of the largest |j|,
// with 2 for 1 + kFvSlope; the window m is chosen so that m fv_loss <= 1.
template <int Dim>
inline double fv_loss(double flux, double diffusivity, double rate) {
  return 2.0 * flux + 4.0 * Dim * diffusivity + rate;
}
// The flow can speed up within the window (an inlet that starts, a stream that meets a body).
// out: largest part of its mass that a cell gave away in it, known at its end. The scalar then
// covers the window in this many equal parts, each with the same share of the mass fluxes.
// (At most 32: a flow that needs more has blown up.)
template <int Dim>
inline int fv_parts(double out, double diffusivity, double rate, int m) {
  const double loss = (1.0 + kFvSlope) * out + m * fv_loss<Dim>(0.0, diffusivity, rate);
  return loss <= 1.0 ? 1 : (loss < 32.0 ? int(std::ceil(loss)) : 32);
}

// SSP-RK3 is stable down to -2.51 on the negative real axis, SSP-RK2 down to -2: rate of a
// sponge layer and diffusion together, both per step of the scalar.
template <int Dim>
inline void fv_check_sponge(ScalarScheme scheme, double rate, double diffusivity) {
  const bool three = fv_stages(scheme) == 3;
  const double z = rate + 4.0 * Dim * diffusivity;
  if (z > (three ? 2.5 : 2.0))
    throw std::logic_error("lattiflow::run: the sponge layer is too strong for a finite-volume "
                           "scalar (" + fv_name(scheme) + "): rate + 4 dim diffusivity = " +
                           std::to_string(z) + " per time step, "
                           "at most " + (three ? "2.5" : "2.0") + ". Lower the rate of set_sponge");
}

// What a boundary cell next to the fluid does along one axis.
template <class Real>
struct FvWall {
  // fixed value; fixed value that the flow can carry in; the mass that crosses
  // the face carries C (else nothing, without a fixed value)
  bool value = false, inlet = false, carries = false;
  // fixed flux or Robin condition; one where no fluid crosses the face, which gives the slope there
  bool given = false, slope = false;
  int mass = 0;       // 0: none crosses it, 1: that of a given velocity, 2: what the flow lets through
  Real c = 0, j = 0;  // the value (Robin: C_inf); rho_w u_w along the axis (mass = 1)
  Real q = 0, h = 0;  // fixed flux into the fluid; coefficient of a Robin condition (with the window, as D)

  // The given flux into the fluid beside a cell of value C; J: mass that comes in through the face.
  // Robin: what goes through the half cell between the two gives the value C_w on the wall,
  //   h (c - C_w) = 2 D (C_w - C) + J C_w  (J C where the mass goes out).
  KOKKOS_FORCEINLINE_FUNCTION Real into(Real C, Real D, Real J) const {
    if (h == Real(0)) return q;
    const Real in = J > 0 ? J : Real(0), out = in - J;
    return h * ((2 * D + in) * c - (2 * D + out) * C) / (h + 2 * D + in);
  }
  // Rise per cell of the ghost values beyond the wall: the slope q / D. The layer that a fixed flux makes
  // can be thinner than a cell; the rise is therefore at most twice the difference d between the cell at
  // the wall (value C) and the next one. Robin: it is at most 2 (C_inf - C); with limited face values the
  // ghost value stops at C_inf, as at C_w for a fixed value.
  KOKKOS_FORCEINLINE_FUNCTION Real rise(Real C, Real d, Real D, bool limited) const {
    const bool robin = h != Real(0);
    const Real g = into(C, D, Real(0)) / D, m = robin ? c - C : 2 * d;
    if (robin && !limited) return g;
    return g * m > 0 ? (g > 0 ? Kokkos::fmin(g, m) : Kokkos::fmax(g, m)) : Real(0);
  }
};
// dt: flow steps of the window; un: velocity of the boundary along the axis, times dt.
template <class Real, class Entry>
KOKKOS_FORCEINLINE_FUNCTION FvWall<Real> fv_wall(const Entry& e, int s, Real dt, Real un) {
  FvWall<Real> w;
  // the fluid crosses these with a velocity of its own
  const bool through = e.type == kBcPressure || e.type == kBcPressureExtrapolated ||
                       e.type == kBcOutflow || e.type == kBcZeroGradient;
  w.value = e.scalar_type[s] == kScValue;
  w.carries = e.scalar_type[s] == kScOutflow;
  w.mass = through ? 2 : (un != Real(0) ? 1 : 0);
  const bool open = un != Real(0) || e.profile || through;
  w.inlet = w.value && open;
  w.given = e.scalar_type[s] == kScFlux || e.scalar_type[s] == kScRobin;
  w.slope = w.given && !open;
  if (e.scalar_type[s] == kScFlux) w.q = dt * e.scalar_value[s];
  if (e.scalar_type[s] == kScRobin) w.h = dt * e.scalar_transfer[s];
  w.c = e.scalar_value[s];
  w.j = e.rho * un;
  return w;
}

// A cell and its neighbours along one axis. v: values at offsets -R .. R (those
// beyond a wall are filled by fv_divergence), R the reach of the face values; lo, hi:
// offset of the first wall cell on each side (R + 1: none within R) and what it is;
// jlo, jhi: mass flux through the two faces, 0 at a wall.
template <class Real, int R>
struct FvAxis {
  Real v[2 * R + 1] = {};
  Real jlo = 0, jhi = 0;
  int lo = R + 1, hi = R + 1;
  FvWall<Real> wlo, whi;
  // from fv_divergence(): the fluxes through both faces; on the first axis what leaves with the value
  // of the cell, for its flux
  Real flo = 0, fhi = 0, rest = 0;
};

// Fluxes through both faces of the cell along an axis. D: diffusivity, a number or FvAxisD. Every
// value that a flux reads is set also where the fluid is only one cell wide.
template <class Faces, class Real, int R, class Diffusivity>
KOKKOS_FORCEINLINE_FUNCTION void fv_cell_fluxes(const Faces& faces, FvAxis<Real, R>& x,
                                                const Diffusivity& D, Real& flo, Real& fhi) {
  Real(&v)[2 * R + 1] = x.v;
  const FvWall<Real>&wlo = x.wlo, &whi = x.whi;
  const Real Dlo = fv_face_d(D, 0), Dhi = fv_face_d(D, 1);
  // a: the cell at the wall, b: the next one, where the fluid is wider than one cell
  const auto rise = [&](const FvWall<Real>& w, int a, int b, int side) {
    return w.slope ? w.rise(v[a], x.hi + x.lo > 2 ? v[a] - v[b] : Real(0), fv_wall_d(D, side),
                            fv_limited(faces.scheme))
                   : Real(0);
  };
  const Real rhi = rise(whi, R + x.hi - 1, R + x.hi - 2, 1);
  for (int k = x.hi; k <= R; ++k) {
    const Real m = v[R + 2 * x.hi - 1 - k];
    v[R + k] = whi.inlet || (whi.value && fv_limited(faces.scheme)) ? whi.c : (whi.value ? 2 * whi.c - m : m);
    if (whi.slope) v[R + k] += (2 * (k - x.hi) + 1) * rhi;
  }
  const Real rlo = rise(wlo, R - x.lo + 1, R - x.lo + 2, 0);
  for (int k = x.lo; k <= R; ++k) {
    const Real m = v[R - (2 * x.lo - 1 - k)];
    v[R - k] = wlo.inlet || (wlo.value && fv_limited(faces.scheme)) ? wlo.c : (wlo.value ? 2 * wlo.c - m : m);
    if (wlo.slope) v[R - k] += (2 * (k - x.lo) + 1) * rlo;
  }
  const auto carried = [&](const FvWall<Real>& w, bool in) {
    return w.value ? (in ? w.c : v[R]) : (w.carries ? v[R] : Real(0));
  };
  if (x.hi > 1)
    fhi = fv_flux(faces, v + 1, x.jhi, Dhi);
  else if (whi.given)
    fhi = -whi.into(v[R], Dhi, -x.jhi);
  else
    fhi = x.jhi * carried(whi, x.jhi < 0) - (whi.value ? 2 * Dhi * (whi.c - v[R]) : Real(0));
  if (x.lo > 1)
    flo = fv_flux(faces, v, x.jlo, Dlo);
  else if (wlo.given)
    flo = wlo.into(v[R], Dlo, x.jlo);
  else
    flo = x.jlo * carried(wlo, x.jlo > 0) - (wlo.value ? 2 * Dlo * (v[R] - wlo.c) : Real(0));
}

// Sum of the fluxes out of a cell. E: mass that left it through its boundaries; D: a number or
// FvCellD; flux[a]: mean mass flux of the cell along axis a, for the sources g . j.
template <class Faces, class Real, int R, class Diffusivity>
KOKKOS_FORCEINLINE_FUNCTION Real fv_divergence(const Faces& faces, FvAxis<Real, R> (&x)[3], int dim,
                                               Real E, const Diffusivity& D, Real (&flux)[3]) {
  Real rest = E;  // what no face takes: with the value of the cell
  if (E != Real(0)) {
    int given = 0, free = 0;
    for (int a = 0; a < dim; ++a)
      for (int side = 0; side < 2; ++side) {
        if ((side ? x[a].hi : x[a].lo) != 1) continue;
        const FvWall<Real>& w = side ? x[a].whi : x[a].wlo;
        if (w.mass == 1) {
          ++given;
          rest -= side ? w.j : -w.j;
        }
        if (w.mass == 2) ++free;
      }
    if (given + free > 0) {
      const Real part = rest / Real(free > 0 ? free : given);
      for (int a = 0; a < dim; ++a) {
        if (x[a].lo == 1 && x[a].wlo.mass > 0)
          x[a].jlo = (x[a].wlo.mass == 1 ? x[a].wlo.j : Real(0)) -
                     (x[a].wlo.mass == 2 || free == 0 ? part : Real(0));
        if (x[a].hi == 1 && x[a].whi.mass > 0)
          x[a].jhi = (x[a].whi.mass == 1 ? x[a].whi.j : Real(0)) +
                     (x[a].whi.mass == 2 || free == 0 ? part : Real(0));
      }
      rest = 0;
    }
  }
  Real div = rest * x[0].v[R];
  for (int a = 0; a < dim; ++a) {
    Real flo, fhi;
    fv_cell_fluxes(faces, x[a], fv_axis_d(D, a), flo, fhi);
    div += fhi - flo;
    x[a].flo = flo;
    x[a].fhi = fhi;
    flux[a] = Real(0.5) * (x[a].jlo + x[a].jhi);
  }
  x[0].rest = rest;
  return div;
}

// Scalars with bounds (scalar_bounds.hpp): what a stage of weight w (fv_weight) adds, after
// fv_divergence(), to the sum of what goes through a face beyond the first-order upwind flux of the
// values at the start of the window. side: 0 the lower face of the axis; `first`: the stage of these
// values, which takes the upwind flux off; D: diffusivity at the face, times the window. At a wall the
// flux is the same for all schemes. f, j: flux and mass flux through the face; b, c: values below and above it.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_beyond_upwind(Real f, Real j, Real b, Real c, Real D, Real w, bool first) {
  return first ? w * f - (j * (j > 0 ? b : c) - D * (c - b)) : w * f;
}
template <class Real, int R>
KOKKOS_FORCEINLINE_FUNCTION Real fv_beyond_upwind(const FvAxis<Real, R>& x, int side, Real D, Real w,
                                                  bool first) {
  const Real f = side ? x.fhi : x.flo;
  if (first && (side ? x.hi : x.lo) == 1) return (w - 1) * f;
  return fv_beyond_upwind(f, side ? x.jhi : x.jlo, x.v[R - 1 + side], x.v[R + side], D, w, first);
}

// Weights and times of one stage of SSP-RK3 or SSP-RK2 (Shu & Osher 1988):
// out = a C_0 + b (C + R), each with its density; `at` and `to`: time of C and of the
// result within the step.
template <class Real>
struct FvRk {
  Real a = 0, b = 1, at = 0, to = 1;
  KOKKOS_FORCEINLINE_FUNCTION Real advance(Real r0, Real r1, Real c0, Real c, Real R) const {
    const Real dr = r1 - r0;
    return (a * r0 * c0 + b * ((r0 + at * dr) * c + R)) / (r0 + to * dr);
  }
};
template <class Real>
inline FvRk<Real> fv_rk(int stage, int stages) {
  if (stage == 0) return {Real(0), Real(1), Real(0), Real(1)};
  if (stages == 2) return {Real(0.5), Real(0.5), Real(1), Real(1)};
  if (stage == 1) return {Real(0.75), Real(0.25), Real(1), Real(0.5)};
  return {Real(1.0 / 3.0), Real(2.0 / 3.0), Real(0.5), Real(1)};
}
// Weight of the fluxes of a stage in the whole step.
inline double fv_weight(int stage, int stages) {
  return stages == 2 ? 0.5 : (stage < 2 ? 1.0 / 6.0 : 2.0 / 3.0);
}

// Part of a window: from time `from` on, `size` long (both in windows). The mass fluxes are shared
// out evenly and the density goes linearly from rho_0 to rho_1.
struct FvPart {
  double from = 0, size = 1;
  template <class Real>
  KOKKOS_FORCEINLINE_FUNCTION void share(Real& jlo, Real& jhi) const {
    jlo *= Real(size);
    jhi *= Real(size);
  }
  template <class Real>
  KOKKOS_FORCEINLINE_FUNCTION void density(double& rho0, double& rho1, Real& E) const {
    const double dr = rho1 - rho0;
    rho0 += from * dr;
    rho1 = rho0 + size * dr;
    E *= Real(size);
  }
};

// The source of a stage: dt (rate + q + sig (target - c)) + g . j, flux: the mean mass flux j of the cell.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real fv_source(int dim, Real dt, Real rate, Real q, Real sig, Real target, Real c,
                                           const Real* g, const Real* flux) {
  Real Q = (rate + q + sig * (target - c)) * dt;
  for (int ax = 0; ax < dim; ++ax) Q += g[ax] * flux[ax];
  return Q;
}

// What a stage of one cell adds to the sums `anti` of a scalar with bounds (scalar_bounds.hpp): add(ax, side, v)
// for the lower (0) and the upper face (1) of axis ax, the upper one only where upper(ax), since the cell above
// adds it otherwise; add(dim, 0, v) for what the cell loses in proportion to its value. relax: dt times the
// sponge rate. d: fv_axis_d().
template <int R, class Real, class Diffusivity, class Upper, class Add>
KOKKOS_FORCEINLINE_FUNCTION void fv_anti(int dim, const FvAxis<Real, R> (&axis)[3], const Diffusivity& d, Real weight,
                                         bool first, Real relax, const Upper& upper, const Add& add) {
  for (int ax = 0; ax < dim; ++ax) {
    add(ax, 0, fv_beyond_upwind(axis[ax], 0, fv_face_d(fv_axis_d(d, ax), 0), weight, first));
    if (upper(ax)) add(ax, 1, fv_beyond_upwind(axis[ax], 1, fv_face_d(fv_axis_d(d, ax), 1), weight, first));
  }
  add(dim, 0, ((first ? Real(1) : Real(0)) - weight) * (axis[0].rest + relax) * axis[0].v[R]);
}

// One stage of finite-volume scalar s on every fluid cell, over a window of dt flow
// steps. Q = rate + g . j + q(x) (set_scalar_source; j: mean flux of the cell).
// Boundary cells copy c. Eddy: FvNoEddy or FvEddy.
template <class Faces, class Real, class CView, class UView, class RView, class FlagView,
          class TableView, class BcView, class Eddy = FvNoEddy, class ExView = CView>  // ExView: fields per cell of the flow
struct ScalarStage {
  static constexpr bool kEddy = Eddy::on, kParts = Faces::parts || kEddy;
  Faces faces;
  CView c0, c, out;
  UView js;       // (x, y, z, axis): mass through the lower faces in the window
  RView r0, r1;   // density at its start and end
  ExView ex;      // mass that left through the boundaries of the cell
  FlagView flags;
  TableView table;
  ExView q;  // per-cell source, or empty
  BcView bc_u;    // (x, y, z, a): velocities of the inlets with a profile, or empty
  ExView sig, tf;  // sponge layer: rate per step, target field (or empty: target)
  int n[3] = {1, 1, 1};
  int dim = 2;
  int s = 0;
  Real dt = 1, D = 0, rate = 0, target = 0, g[3] = {0, 0, 0};
  FvPart part;  // of the window that the stage covers; dt: its flow steps
  FvRk<Real> rk;
  UView anti;       // a scalar with bounds: the sums of fv_beyond_upwind() (scalar_bounds.hpp), or empty
  Real weight = 1;  // of the stage (fv_weight)
  Eddy eddy;
  Real face = 1;  // area of a face of the cell over its volume: r for cells r times finer than those of the flow

  // D times dt for the fluxes of cell (x, y, z): one number, or with an eddy diffusivity FvCellD.
  template <int R>
  KOKKOS_FUNCTION auto diffusivity(int x, int y, int z, const FvAxis<Real, R> (&axis)[3]) const {
    if constexpr (Eddy::on) {
      FvCellD<Real> d;
      for (int ax = 0; ax < dim; ++ax)
        d.axis[ax] = fv_eddy_axis<R>(dt * D, eddy.share, axis[ax].lo, axis[ax].hi, [&](int k) {
          int p[3] = {x, y, z};
          p[ax] = fv_wrap(p[ax] + k, n[ax]);
          return Real(eddy.sum(p[0], p[1], p[2]));
        });
      return d;
    } else {
      return dt * D;
    }
  }
  KOKKOS_FUNCTION Real wall_velocity(CellId id, int ax, const int* p0, int o) const {
    const auto& e = table(id);
    if (!e.profile || bc_u.data() == nullptr) return ax == 0 ? e.ux : (ax == 1 ? e.uy : e.uz);
    int p[3] = {p0[0], p0[1], p0[2]};
    p[ax] = fv_wrap(p[ax] + o, n[ax]);
    return e.amp * Real(bc_u(p[0], p[1], p[2], ax));
  }
  KOKKOS_FUNCTION void operator()(const int x, const int y, const int z) const {
    if (is_boundary(flags(x, y, z))) {
      out(x, y, z) = c(x, y, z);
      return;
    }
    const int p0[3] = {x, y, z};
    const Real cc = c(x, y, z);
    constexpr int R = Faces::reach;
    FvAxis<Real, R> axis[3];
    for (int ax = 0; ax < dim; ++ax) {
      FvAxis<Real, R>& a = axis[ax];
      a.v[R] = cc;
      for (int side = -1; side <= 1; side += 2)
        for (int k = 1; k <= R; ++k) {
          int p[3] = {x, y, z};
          p[ax] = fv_wrap(p0[ax] + side * k, n[ax]);
          const CellId id = flags(p[0], p[1], p[2]);
          if (is_boundary(id)) {
            (side < 0 ? a.lo : a.hi) = k;
            auto& wall = side < 0 ? a.wlo : a.whi;
            wall = fv_wall(table(id), s, dt, dt * wall_velocity(id, ax, p0, side * k));
            wall.q *= face;
            wall.h *= face;
            break;
          }
          a.v[R + side * k] = c(p[0], p[1], p[2]);
        }
      int up[3] = {x, y, z};
      up[ax] = fv_wrap(p0[ax] + 1, n[ax]);
      a.jlo = Real(js(x, y, z, ax));
      a.jhi = Real(js(up[0], up[1], up[2], ax));
      if constexpr (kParts) part.share(a.jlo, a.jhi);
    }
    double rho0 = r0(x, y, z), rho1 = r1(x, y, z);
    Real E = Real(ex(x, y, z));
    if constexpr (kParts) part.density(rho0, rho1, E);
    Real flux[3] = {0, 0, 0};
    const auto d = diffusivity(x, y, z, axis);
    const Real div = fv_divergence(faces, axis, dim, E, d, flux);
    const Real Q = fv_source(dim, dt, rate, q.data() != nullptr ? Real(q(x, y, z)) : Real(0),
                             sig.data() != nullptr ? Real(sig(x, y, z)) : Real(0),
                             tf.data() != nullptr ? Real(tf(x, y, z)) : target, cc, g, flux);
    out(x, y, z) = rk.advance(Real(rho0), Real(rho1), c0(x, y, z), cc, Q - div);
    if (anti.data() != nullptr) add_anti(x, y, z, axis, d);
  }
  template <int R, class Diffusivity>
  KOKKOS_FUNCTION void add_anti(int x, int y, int z, const FvAxis<Real, R> (&axis)[3],
                                const Diffusivity& d) const {
    const bool first = rk.a == Real(0);
    fv_anti(
        dim, axis, d, weight, first, sig.data() != nullptr ? dt * Real(sig(x, y, z)) : Real(0),
        [&](int ax) { return axis[ax].hi == 1; },
        [&](int ax, int side, Real v) {
          int p[3] = {x, y, z};
          if (side == 1) p[ax] = fv_wrap(p[ax] + 1, n[ax]);
          auto& sum = anti(p[0], p[1], p[2], ax);
          sum = first ? v : sum + v;
        });
  }
};

// Largest change of a scalar by its reaction in one window, relative to its size: the window is chosen so.
constexpr double kFvReaction = 0.1;

// The scalar set of the flow kernel (scalar.hpp) with the finite-volume
// scalars left out: the kernel does not update them (they have no
// populations), and the buoyancy force of a neighbour (HRR) reads their value
// from fv[s]. Set: ScalarSetBase or ScalarSet.
template <class Set, class Real, class CView>
struct LatticeScalarsOnly : Set {
  CView fv[kMaxScalars];  // value of finite-volume scalar s for the force, or empty

  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update(int s, int x, int y, int z, int nx, int ny, int nz,
                                          const FlagView& flags, const TableView& table, Real jx,
                                          Real jy, Real jz, Real om) const {
    if (fv[s].data() == nullptr) Set::update(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz, om);
  }
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update_source(int s, int x, int y, int z, int nx, int ny, int nz,
                                                 const FlagView& flags, const TableView& table,
                                                 Real jx, Real jy, Real jz, Real om, const Real* rates) const {
    if (fv[s].data() == nullptr)
      Set::update_source(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz, om, rates);
  }
  KOKKOS_FORCEINLINE_FUNCTION Real value_in(int s, int x, int y, int z) const {
    return fv[s].data() != nullptr ? Real(fv[s](x, y, z)) : Set::value_in(s, x, y, z);
  }
};

}  // namespace lattiflow::detail
