// Discrete adjoint of the scalars and of Boussinesq buoyancy, the kernels
// (docs/algorithms/adjoint.md "Scalars and buoyancy", docs/adjoint-guide.md §14).
//
// The forward step of a fluid cell x with scalars, as the solver fuses it
// (time_step.hpp step 5, scalar.hpp), from the state (f*, h*_s):
//
//   f   = P(f*),  h_s = P_s(h*_s)          streaming + boundaries (flow, scalar s)
//   C_s = sum_k h*_s,k(x)                  the value the buoyancy force uses (the
//                                          previous step's, = sum of h*_s at x)
//   Fb  = fb + sum_{s < nb} b_s C_s        body force + buoyancy, b_s = -g beta_s
//   f*' = C(f, Fb, alpha)                  Brinkman collision (adjoint_cell.hpp)
//   j   = rho u                            mass flux of the same cell update
//   c_s = sum_k h_s,k,  h*'_s,k = h_s,k - w_s(x) (h_s,k - w_k c_s (1 + c_k.j / cs2))
//   w_s(x) = 1 / (D_s(x) / cs2 + 1/2)      per-cell diffusivity D_s (design field)
//
// The transpose, given the adjoints mu of f*' and eta_s of h*'_s:
//   scalar collision -> adjoint of h_s, of j and of w_s (scalar_collide_adjoint)
//   j = rho u        -> through the Brinkman moments into f, alpha and Fb
//   flow collision   -> f, alpha and Fb (brinkman_collide_adjoint)
//   Fb               -> C_s: b_s . Fb_bar is added to every lambda_s,k(x) (own cell)
//   P^T, P_s^T       -> AdjointStream (flow), ScalarAdjointStream (scalars)
//
//   CoupledStep ............ forward step (Step), P alone (Pull) or the collision
//                            alone at fixed C (Collide); templated on the number
//                            type so that Dual runs it as its own tangent
//   CoupledAdjointCollide .. per-cell transpose of the collisions and the coupling
//   ScalarAdjointStream .... lambda_s = P_s^T nu_s + C_s term + g_post
//   CoupledObjectiveSum/Seed  J and its seeds: flow per-cell terms with the
//                            buoyant force, scalar values, fluxes, wall heat flux
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/adjoint/adjoint_step.hpp"
#include "lattiflow/detail/cell/scalar.hpp"

namespace lattiflow::detail {

// ---- cell level ---------------------------------------------------------------------
// Relaxation rate of a scalar with diffusivity D, as Solver::add_scalar().
template <class SS, class R>
KOKKOS_INLINE_FUNCTION R scalar_omega(const R& D) {
  return R(1.0) / (D / R(SS::cs2) + R(0.5));
}

// Scalar collision of one cell (ScalarSet::update): out = h - w (h - h_eq(c, j)). ref: scalar_feq().
template <class SS, class R>
KOKKOS_INLINE_FUNCTION void scalar_collide(const R* h, const R& w, const R* j, const R& ref, R* out) {
  R c = R(0);
  LATTIFLOW_UNROLL
  for (int i = 0; i < SS::Q; ++i) c += h[i];
  LATTIFLOW_UNROLL
  for (int i = 0; i < SS::Q; ++i)
    out[i] = h[i] - w * (h[i] - scalar_feq<SS, R>(i, c, j[0], j[1], j[2], ref));
}

// Transpose of scalar_collide: hbar = (dout/dh)^T eta, jbar += (dout/dj)^T eta;
// returns (dout/dw)^T eta.
template <class SS>
KOKKOS_INLINE_FUNCTION double scalar_collide_adjoint(const double* h, double w, const double* j, double ref,
                                                     const double* eta, double* hbar,
                                                     double* jbar) {
  double c = 0;
  for (int i = 0; i < SS::Q; ++i) c += h[i];
  double cb = 0, wb = 0;
  const double ics2 = 1.0 / SS::cs2;
  LATTIFLOW_UNROLL
  for (int k = 0; k < SS::Q; ++k) {
    const double ck[3] = {double(SS::cx(k)), double(SS::cy(k)), double(SS::cz(k))};
    const double cj = ck[0] * j[0] + ck[1] * j[1] + ck[2] * j[2];
    const double wk = SS::w(k), feq = wk * (c + (c - ref) * ics2 * cj);
    const double e = w * eta[k];  // adjoint of h_eq,k
    cb += e * wk * (1.0 + ics2 * cj);
    for (int a = 0; a < 3; ++a) jbar[a] += e * wk * (c - ref) * ics2 * ck[a];
    wb -= eta[k] * (h[k] - feq);
  }
  for (int i = 0; i < SS::Q; ++i) hbar[i] = (1.0 - w) * eta[i] + cb;
  return wb;
}

// Adjoint of the mass flux j = rho u of a Brinkman cell: jbar -> fbar, abar, Fbb (+=).
template <class S>
KOKKOS_INLINE_FUNCTION void mass_flux_adjoint(const double* f, const double* Fb, double alpha,
                                              const double* jbar, double* fbar, double& abar,
                                              double* Fbb) {
  double rho, v[3], s, u[3], F[3];
  brinkman_moments<S>(f, Fb, alpha, rho, v, s, u, F);
  double rb = 0, ub[3];
  const double zero[3] = {0, 0, 0};
  for (int a = 0; a < 3; ++a) {
    rb += jbar[a] * u[a];
    ub[a] = rho * jbar[a];
  }
  moments_adjoint<S>(rho, v, s, u, alpha, rb, ub, zero, fbar, abar, Fbb);
}

// ScalarForce coefficients and the uniform part of the force (Forcing in forcing.hpp).
struct ScalarForce {
  double fb[3] = {0, 0, 0};          // body force - sum_s b_s C0_s
  double b[kMaxScalars][3] = {};     // F += b_s C_s
  int nb = 0;                        // scalars 0..nb-1 act on the flow
  double ref[kMaxScalars] = {};      // reference values (scalar_feq())
};

// ---- forward -------------------------------------------------------------------------
// One step of every fluid cell, flow and scalars (boundary cells are not touched).
// HIn/HOut: per-scalar population views; AView: alpha and the diffusivity
// (double, or Dual for the tangent); CIn: C of the state for part Collide;
// COut: per-cell C written by the real forward step (empty: not written).
template <class S, class SS, class R, class FIn, class FOut, class HIn, class HOut, class FlagView,
          class TableView, class AView, class CIn, class COut>
struct CoupledStep {
  using Layout = typename FIn::array_layout;
  FIn f_in;
  FOut f_out;
  HIn h_in[kMaxScalars];
  HOut h_out[kMaxScalars];
  AView alpha;
  AView diff[kMaxScalars];
  CIn cst[kMaxScalars];
  COut c_out[kMaxScalars];
  FlagView flags;
  TableView table;  // BcEntry<R>
  ScalarForce buoy;
  int ns;
  Rates rates;
  StepPart part;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    R f[S::Q], h[kMaxScalars][SS::Q];
    if (part == StepPart::Collide) {
      for (int i = 0; i < S::Q; ++i) f[i] = R(f_in(x, y, z, i));
      for (int s = 0; s < ns; ++s)
        for (int i = 0; i < SS::Q; ++i) h[s][i] = R(h_in[s](x, y, z, i));
    } else {
      const auto up = [&](int i, int& xs, int& ys, int& zs) {
        xs = wrap(x - S::cx(i), nx);
        ys = wrap(y - S::cy(i), ny);
        zs = S::dim == 3 ? wrap(z - S::cz(i), nz) : 0;
      };
      pull_cell<S, R, true>(
          table,
          [&](int i) {
            int xs, ys, zs;
            up(i, xs, ys, zs);
            return flags(xs, ys, zs);
          },
          [&](int i) {
            int xs, ys, zs;
            up(i, xs, ys, zs);
            return R(f_in(xs, ys, zs, i));
          },
          [&](int i) { return R(f_in(x, y, z, i)); }, f);
      for (int s = 0; s < ns; ++s) {
        const auto own = [&](int k) { return R(h_in[s](x, y, z, k)); };
        for (int i = 0; i < SS::Q; ++i) {
          const int xs = wrap(x - SS::cx(i), nx), ys = wrap(y - SS::cy(i), ny);
          const int zs = SS::dim == 3 ? wrap(z - SS::cz(i), nz) : 0;
          const CellId id = flags(xs, ys, zs);
          h[s][i] = is_boundary(id) ? scalar_boundary<SS, R>(i, s, table(id), own)
                                    : R(h_in[s](xs, ys, zs, i));
        }
      }
      if (part == StepPart::Pull) {
        for (int i = 0; i < S::Q; ++i) f_out(x, y, z, i) = f[i];
        for (int s = 0; s < ns; ++s)
          for (int i = 0; i < SS::Q; ++i) h_out[s](x, y, z, i) = h[s][i];
        return;
      }
    }
    // body force: uniform part + buoyancy from the state's C at this cell
    R Fb[3] = {R(buoy.fb[0]), R(buoy.fb[1]), R(buoy.fb[2])};
    for (int s = 0; s < buoy.nb; ++s) {
      R C = R(0);
      if (part == StepPart::Collide) {
        C = R(cst[s](x, y, z));
      } else {
        for (int k = 0; k < SS::Q; ++k) C += R(h_in[s](x, y, z, k));
      }
      for (int a = 0; a < 3; ++a) Fb[a] += R(buoy.b[s][a]) * C;
    }
    const R a = R(alpha(x, y, z));
    R rho, v[3], sf, u[3], F[3], out[S::Q];
    brinkman_moments<S>(f, Fb, a, rho, v, sf, u, F);
    brinkman_collide<S, R>(f, Fb, a, rates, out);
    for (int i = 0; i < S::Q; ++i) f_out(x, y, z, i) = out[i];
    const R j[3] = {rho * u[0], rho * u[1], rho * u[2]};
    for (int s = 0; s < ns; ++s) {
      // the rate from D in the view's number type (double as add_scalar(), or Dual)
      using DT = std::remove_cv_t<std::remove_reference_t<decltype(diff[s](x, y, z))>>;
      R ho[SS::Q];
      scalar_collide<SS, R>(h[s], R(scalar_omega<SS, DT>(diff[s](x, y, z))), j, R(buoy.ref[s]), ho);
      for (int i = 0; i < SS::Q; ++i) h_out[s](x, y, z, i) = ho[i];
      if constexpr (!std::is_same_v<R, Dual>) {
        if (c_out[s].data()) {
          R c = R(0);
          for (int i = 0; i < SS::Q; ++i) c += h[s][i];
          c_out[s](x, y, z) = c;
        }
      }
    }
  }
};

// ---- transpose ------------------------------------------------------------------------
// Per-cell transpose of the collisions and the coupling:
//   nu = (dC/df)^T lambda + g_pre,  nuh_s = (dH_s/dh_s)^T eta_s + gh_pre_s,
//   dC_s = adjoint of the state's C_s (empty: part Collide, C held fixed),
//   galpha, gdiff_s (empty: not wanted).
template <class S, class SS, class DView, class AView, class FlagView>
struct CoupledAdjointCollide {
  using Layout = typename DView::array_layout;
  DView fpre, lambda, gpre, nu;
  DView hpre[kMaxScalars], eta[kMaxScalars], ghpre[kMaxScalars], nuh[kMaxScalars];
  AView cst[kMaxScalars], diff[kMaxScalars];
  AView alpha, galpha;
  AView dC[kMaxScalars], gdiff[kMaxScalars];
  FlagView flags;
  ScalarForce buoy;
  int ns;
  Rates rates;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) {
      for (int i = 0; i < S::Q; ++i) nu(x, y, z, i) = 0;
      if (galpha.data()) galpha(x, y, z) = 0;
      for (int s = 0; s < ns; ++s) {
        for (int i = 0; i < SS::Q; ++i) nuh[s](x, y, z, i) = 0;
        if (dC[s].data()) dC[s](x, y, z) = 0;
        if (gdiff[s].data()) gdiff[s](x, y, z) = 0;
      }
      return;
    }
    double f[S::Q], mu[S::Q], Fb[3] = {buoy.fb[0], buoy.fb[1], buoy.fb[2]};
    for (int i = 0; i < S::Q; ++i) {
      f[i] = fpre(x, y, z, i);
      mu[i] = lambda(x, y, z, i);
    }
    for (int s = 0; s < buoy.nb; ++s)
      for (int a = 0; a < 3; ++a) Fb[a] += buoy.b[s][a] * cst[s](x, y, z);
    const double al = alpha(x, y, z);
    double rho, v[3], sf, u[3], F[3];
    brinkman_moments<S>(f, Fb, al, rho, v, sf, u, F);
    const double j[3] = {rho * u[0], rho * u[1], rho * u[2]};
    double jbar[3] = {0, 0, 0};
    for (int s = 0; s < ns; ++s) {
      double h[SS::Q], e[SS::Q], hb[SS::Q];
      for (int i = 0; i < SS::Q; ++i) {
        h[i] = hpre[s](x, y, z, i);
        e[i] = eta[s](x, y, z, i);
      }
      const double w = scalar_omega<SS, double>(diff[s](x, y, z));
      const double wb = scalar_collide_adjoint<SS>(h, w, j, buoy.ref[s], e, hb, jbar);
      for (int i = 0; i < SS::Q; ++i)
        nuh[s](x, y, z, i) = hb[i] + (ghpre[s].data() ? ghpre[s](x, y, z, i) : 0.0);
      if (gdiff[s].data()) gdiff[s](x, y, z) = -wb * w * w / SS::cs2;  // dw/dD = -w^2 / cs2
    }
    double fbar[S::Q], abar, Fbb[3] = {0, 0, 0};
    brinkman_collide_adjoint<S>(f, Fb, al, rates, mu, fbar, abar, Fbb);
    mass_flux_adjoint<S>(f, Fb, al, jbar, fbar, abar, Fbb);
    for (int i = 0; i < S::Q; ++i) nu(x, y, z, i) = fbar[i] + (gpre.data() ? gpre(x, y, z, i) : 0.0);
    if (galpha.data()) galpha(x, y, z) = abar;
    for (int s = 0; s < ns; ++s)
      if (dC[s].data())
        dC[s](x, y, z) = s < buoy.nb ? buoy.b[s][0] * Fbb[0] + buoy.b[s][1] * Fbb[1] + buoy.b[s][2] * Fbb[2]
                                     : 0.0;
  }
};

// lambda_s = P_s^T nuh_s + dC_s (every population of the cell) + gpost_s.
// h*_k(y) is read by the fluid cell y + c_k (streaming) or, if that is a
// boundary cell, by y itself: as h_opp(k) (zero flux: +, value: -) or, for
// an outflow boundary, h_k(y) = h*_k(y) when y - c_k is the boundary.
// sbgrad (if given): dJ/d scalar_value of each (boundary id, scalar), (256, kMaxScalars).
template <class SS, class DView, class AView, class FlagView, class TableView, class BView>
struct ScalarAdjointStream {
  using Layout = typename DView::array_layout;
  DView nuh[kMaxScalars], gpost[kMaxScalars], out[kMaxScalars];
  AView dC[kMaxScalars];
  FlagView flags;
  TableView table;  // BcEntry<double> with the scalar fields
  BView sbgrad;
  int ns;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) {
      for (int s = 0; s < ns; ++s)
        for (int k = 0; k < SS::Q; ++k) out[s](x, y, z, k) = 0;
      return;
    }
    for (int s = 0; s < ns; ++s) {
      double lam[SS::Q];
      for (int k = 0; k < SS::Q; ++k) lam[k] = 0;
      for (int k = 0; k < SS::Q; ++k) {
        const int xn = wrap(x + SS::cx(k), nx), yn = wrap(y + SS::cy(k), ny);
        const int zn = SS::dim == 3 ? wrap(z + SS::cz(k), nz) : 0;
        const CellId id = flags(xn, yn, zn);
        if (!is_boundary(id)) {
          lam[k] += nuh[s](xn, yn, zn, k);
          continue;
        }
        const int i = SS::opp(k);
        const int type = table(id).scalar_type[s];
        const double n = nuh[s](x, y, z, i);
        if (type == kScOutflow) {  // h_i(x) = h*_i(x)
          lam[i] += n;
        } else if (type == kScValue) {  // h_i = -h*_k + 2 w_i C_w
          lam[k] -= n;
          if (sbgrad.data()) Kokkos::atomic_add(&sbgrad(id, s), 2.0 * SS::w(i) * n);
        } else {  // zero flux: h_i = h*_k
          lam[k] += n;
        }
      }
      const double d = dC[s].data() ? dC[s](x, y, z) : 0.0;
      for (int k = 0; k < SS::Q; ++k)
        out[s](x, y, z, k) = lam[k] + d + (gpost[s].data() ? gpost[s](x, y, z, k) : 0.0);
    }
  }
};

// ---- objective --------------------------------------------------------------------------
// Scalar terms of J on the device (empty views: term absent):
//   sum_s sum_cells [ w_s C_s + q_s . F_s ] + flux_scale * Q(flux_id, flux_s)
// C_s = sum_k h_s,k (pre-collision; the value scalar() reports), F_s the
// scalar flux of the cell, (1 - w/2) sum_k c_k h_k + (w/2) C_s j (advective +
// diffusive, the mean of the pre- and post-collision first moments), and
// Q the net flux from boundary flux_id into the fluid, sum over its links of
// (h_in - h*_out) per step.
template <class DeviceT>
struct ScalarObjectiveViews {
  using S3 = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;
  using S4 = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;  // (dim, nx, ny, nz)
  S3 w[kMaxScalars];
  S4 q[kMaxScalars];
  CellId flux_id = 0;  // 0: no wall flux term
  int flux_s = 0;
  double flux_scale = 0;
};

// Per-cell flow terms (with the buoyant force) + scalar terms + wall flux.
// The momentum-exchange force term of Objective is summed by ObjectiveSum.
template <class S, class SS, class DView, class AView, class FlagView, class TableView, class Obj,
          class SObj>
struct CoupledObjectiveSum {
  using Layout = typename DView::array_layout;
  DView fpre, hpre[kMaxScalars], hst[kMaxScalars];  // hst: state h* (wall flux only)
  AView cst[kMaxScalars], diff[kMaxScalars], alpha;
  FlagView flags;
  TableView table;
  Obj obj;
  SObj sobj;
  ScalarForce buoy;
  int ns;
  double omega;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx, double& J) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    double f[S::Q], Fb[3] = {buoy.fb[0], buoy.fb[1], buoy.fb[2]};
    for (int i = 0; i < S::Q; ++i) f[i] = fpre(x, y, z, i);
    for (int s = 0; s < buoy.nb; ++s)
      for (int a = 0; a < 3; ++a) Fb[a] += buoy.b[s][a] * cst[s](x, y, z);
    const double al = alpha(x, y, z);
    J += objective_cell<S>(f, Fb, al, omega, obj.at(x, y, z, S::dim));
    double rho, v[3], sf, u[3], F[3];
    brinkman_moments<S>(f, Fb, al, rho, v, sf, u, F);
    const double j[3] = {rho * u[0], rho * u[1], rho * u[2]};
    for (int s = 0; s < ns; ++s) {
      if (!sobj.w[s].data() && !sobj.q[s].data()) continue;
      double c = 0, m1[3] = {0, 0, 0};
      for (int k = 0; k < SS::Q; ++k) {
        const double h = hpre[s](x, y, z, k);
        c += h;
        m1[0] += SS::cx(k) * h;
        m1[1] += SS::cy(k) * h;
        m1[2] += SS::cz(k) * h;
      }
      if (sobj.w[s].data()) J += sobj.w[s](x, y, z) * c;
      if (sobj.q[s].data()) {
        const double w = scalar_omega<SS, double>(diff[s](x, y, z));
        for (int a = 0; a < SS::dim; ++a)
          J += sobj.q[s](a, x, y, z) * ((1.0 - 0.5 * w) * (m1[a] + buoy.ref[s] * j[a]) + 0.5 * w * c * j[a]);
      }
    }
    if (sobj.flux_id == 0) return;
    const int s = sobj.flux_s;
    const auto own = [&](int k) { return hst[s](x, y, z, k); };
    for (int k = 0; k < SS::Q; ++k) {
      const int xn = wrap(x + SS::cx(k), nx), yn = wrap(y + SS::cy(k), ny);
      const int zn = SS::dim == 3 ? wrap(z + SS::cz(k), nz) : 0;
      if (flags(xn, yn, zn) != sobj.flux_id) continue;
      const double hin = scalar_boundary<SS, double>(SS::opp(k), s, table(sobj.flux_id), own);
      J += sobj.flux_scale * (hin - own(k));
    }
  }
};

// Seeds of the scalar part, added to those of ObjectiveSeed (force term only):
// gpre += dJ/df_pre, galpha += dJ/dalpha; ghpre_s = dJ/dh_pre,s, ghpost_s =
// dJ/dh*_s (through C_s and the wall flux), gdiff_s = dJ/dD_s, sbgrad += dJ/dC_w.
template <class S, class SS, class DView, class AView, class FlagView, class TableView, class BView,
          class Obj, class SObj>
struct CoupledObjectiveSeed {
  using Layout = typename DView::array_layout;
  DView fpre, gpre;
  DView hpre[kMaxScalars], ghpre[kMaxScalars], ghpost[kMaxScalars];
  AView cst[kMaxScalars], diff[kMaxScalars], gdiff[kMaxScalars];
  AView alpha, galpha;
  FlagView flags;
  TableView table;
  BView sbgrad;
  Obj obj;
  SObj sobj;
  ScalarForce buoy;
  int ns;
  double omega;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    for (int s = 0; s < ns; ++s) {
      for (int k = 0; k < SS::Q; ++k) ghpre[s](x, y, z, k) = ghpost[s](x, y, z, k) = 0;
      gdiff[s](x, y, z) = 0;
    }
    if (is_boundary(flags(x, y, z))) return;
    double f[S::Q], Fb[3] = {buoy.fb[0], buoy.fb[1], buoy.fb[2]};
    for (int i = 0; i < S::Q; ++i) f[i] = fpre(x, y, z, i);
    for (int s = 0; s < buoy.nb; ++s)
      for (int a = 0; a < 3; ++a) Fb[a] += buoy.b[s][a] * cst[s](x, y, z);
    const double al = alpha(x, y, z);
    double fbar[S::Q], abar, Fbb[3] = {0, 0, 0};
    objective_cell_adjoint<S>(f, Fb, al, omega, obj.at(x, y, z, S::dim), fbar, abar, Fbb);
    double rho, v[3], sf, u[3], F[3];
    brinkman_moments<S>(f, Fb, al, rho, v, sf, u, F);
    const double j[3] = {rho * u[0], rho * u[1], rho * u[2]};
    double jbar[3] = {0, 0, 0};
    for (int s = 0; s < ns; ++s) {
      if (!sobj.w[s].data() && !sobj.q[s].data()) continue;
      double h[SS::Q], c = 0, m1[3] = {0, 0, 0}, hb[SS::Q];
      for (int k = 0; k < SS::Q; ++k) {
        h[k] = hpre[s](x, y, z, k);
        c += h[k];
        m1[0] += SS::cx(k) * h[k];
        m1[1] += SS::cy(k) * h[k];
        m1[2] += SS::cz(k) * h[k];
      }
      const double wc = sobj.w[s].data() ? sobj.w[s](x, y, z) : 0.0;
      for (int k = 0; k < SS::Q; ++k) hb[k] = wc;
      if (sobj.q[s].data()) {
        const double w = scalar_omega<SS, double>(diff[s](x, y, z));
        double qj = 0, qm = 0;
        for (int a = 0; a < SS::dim; ++a) {
          const double qa = sobj.q[s](a, x, y, z);
          qj += qa * j[a];
          qm += qa * (m1[a] + buoy.ref[s] * j[a]);
          jbar[a] += (0.5 * w * c + (1.0 - 0.5 * w) * buoy.ref[s]) * qa;
        }
        for (int k = 0; k < SS::Q; ++k) {
          double qc = 0;
          for (int a = 0; a < SS::dim; ++a)
            qc += sobj.q[s](a, x, y, z) * (a == 0 ? SS::cx(k) : a == 1 ? SS::cy(k) : SS::cz(k));
          hb[k] += (1.0 - 0.5 * w) * qc + 0.5 * w * qj;
        }
        gdiff[s](x, y, z) = (-0.5 * qm + 0.5 * c * qj) * (-w * w / SS::cs2);
      }
      for (int k = 0; k < SS::Q; ++k) ghpre[s](x, y, z, k) = hb[k];
    }
    mass_flux_adjoint<S>(f, Fb, al, jbar, fbar, abar, Fbb);
    for (int i = 0; i < S::Q; ++i) gpre(x, y, z, i) += fbar[i];
    galpha(x, y, z) += abar;
    for (int s = 0; s < buoy.nb; ++s) {
      const double d = buoy.b[s][0] * Fbb[0] + buoy.b[s][1] * Fbb[1] + buoy.b[s][2] * Fbb[2];
      for (int k = 0; k < SS::Q; ++k) ghpost[s](x, y, z, k) += d;
    }
    if (sobj.flux_id == 0) return;
    const int s = sobj.flux_s;
    const double sc = sobj.flux_scale;
    for (int k = 0; k < SS::Q; ++k) {
      const int xn = wrap(x + SS::cx(k), nx), yn = wrap(y + SS::cy(k), ny);
      const int zn = SS::dim == 3 ? wrap(z + SS::cz(k), nz) : 0;
      if (flags(xn, yn, zn) != sobj.flux_id) continue;
      const int i = SS::opp(k);
      ghpost[s](x, y, z, k) -= sc;  // - h*_k
      const int type = table(sobj.flux_id).scalar_type[s];
      if (type == kScOutflow) {
        ghpost[s](x, y, z, i) += sc;
      } else if (type == kScValue) {
        ghpost[s](x, y, z, k) -= sc;
        Kokkos::atomic_add(&sbgrad(sobj.flux_id, s), sc * 2.0 * SS::w(i));
      } else {
        ghpost[s](x, y, z, k) += sc;
      }
    }
  }
};

}  // namespace lattiflow::detail
