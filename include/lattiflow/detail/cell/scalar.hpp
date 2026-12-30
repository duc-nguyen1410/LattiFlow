// Passive scalars (temperature, concentration): advection-diffusion on
// D2Q5 / D3Q7 (docs/methods.md §7).
//
//   equilibrium : h_i^eq = w_i C (1 + c_i.j / c_s^2)  with the mass flux j = rho u
//                 (why rho u and not u: see time_step.hpp)
//   collision   : h*_i = h_i - omega_s (h_i - h_i^eq),  omega_s = 1 / (D / c_s^2 + 1/2)
//   value       : C = sum_i h_i
//
// With a source term Q (ScalarSources), dC/dt + div(C u) = D lap C + Q:
//   value       : C = sum_i h_i + Q/2
//   collision   : h*_i = h_i - omega_s (h_i - h_i^eq(C)) + (1 - omega_s/2) h_i^eq(Q)
//   stored      : sum_i h*_i = C + Q/2
//
// Boundary links (pull, wall half-way):
//   zero flux : h_i(x) = h*_opp(i)(x)                   (bounce-back)
//   value C_w : h_i(x) = -h*_opp(i)(x) + 2 w_i C_w      (anti-bounce-back)
//   outflow   : h_i(x) = h*_i(x)                        (zero normal gradient)
//   flux q    : h_i(x) = h*_opp(i)(x) + q                (q into the fluid per unit
//               area and step: the link carries exactly h_i - h*_opp)
//   Robin     : flux q = h (C_inf - C_w) with the wall value of the value rule,
//               C_w = (h_i + h*_opp) / (2 w_i), solved for h_i:
//               h_i(x) = [(2 w_i - h) h*_opp(i)(x) + 2 w_i h C_inf] / (2 w_i + h)
//
// The scalars are updated inside the flow kernel (time_step.hpp), right after
// the flow at the same cell, so rho*u never leaves registers.
#pragma once

#include <Kokkos_Core.hpp>
#include <type_traits>

#include "lattiflow/detail/formula/formula.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/stencils.hpp"

namespace lattiflow::detail {

// Equilibrium of scalar population i for value c and mass flux (jx, jy, jz). The flux carries
// c - ref: the density changes a little in time, so div(rho u) is not zero, and a large constant
// part of c (300 K) would turn these changes into values that do not belong to the scalar.
// ref: the reference value of add_scalar(); every shift of c and ref together gives the same run.
template <class SS, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real scalar_feq(int i, Real c, Real jx, Real jy, Real jz,
                                            Real ref = Real(0)) {
  const Real cj = Real(SS::cx(i)) * jx + Real(SS::cy(i)) * jy + Real(SS::cz(i)) * jz;
  return Real(SS::w(i)) * c * (Real(1) + Real(1.0 / SS::cs2) * cj) -
         Real(SS::w(i) / SS::cs2) * cj * ref;
}

// Incoming scalar population i at a fluid cell whose upstream neighbour is
// boundary `e` (formulas at the top). h_own(k): this cell's h*_k. part: factor on the weights (ice, IceLaw::part).
template <class SS, class Real, class OwnH>
KOKKOS_FORCEINLINE_FUNCTION Real scalar_boundary(int i, int s, const BcEntry<Real>& e,
                                                 const OwnH& h_own, Real part = Real(1)) {
  const int type = e.scalar_type[s];
  // Outflow: first-order zero gradient. Linear extrapolation from the next
  // cell inward was tried and was less accurate near outlet corners.
  if (type == kScOutflow) return h_own(i);
  if (type == kScValue)
    return -h_own(SS::opp(i)) + Real(2) * Real(SS::w(i)) * part * e.scalar_value[s];
  if (type == kScFlux) return h_own(SS::opp(i)) + e.scalar_value[s];
  if (type == kScRobin) {
    const Real w2 = Real(2) * Real(SS::w(i)) * part, h = e.scalar_transfer[s];
    return ((w2 - h) * h_own(SS::opp(i)) + w2 * h * e.scalar_value[s]) / (w2 + h);
  }
  return h_own(SS::opp(i));  // zero flux
}

// The collision of population i: h_i relaxed to the value c with the rate om; with a source Q (half = 1 - om / 2).
template <class SS, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real relax_scalar(int i, Real h, Real om, Real c, Real jx, Real jy, Real jz, Real ref) {
  return h - om * (h - scalar_feq<SS>(i, c, jx, jy, jz, ref));
}
template <class SS, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real relax_scalar(int i, Real h, Real om, Real half, Real c, Real Q, Real jx, Real jy,
                                              Real jz, Real ref) {
  return relax_scalar<SS>(i, h, om, c, jx, jy, jz, ref) + half * scalar_feq<SS>(i, Q, jx, jy, jz);
}

// Source terms of the scalars (set_scalar_source, set_sponge):
//   Q_s = rate_s + g_s . j + q_s(x) - sig(x) (C_s - Ct_s) = a - sig C_s,
// with the mass flux j = rho u of the flow step (the flux that advects the
// scalar, so that a background gradient -g_s taken out of C_s acts as in the
// full equation), the per-cell field q_s and the sponge rate sig with the
// target Ct_s (uniform, or the per-cell field tf). The source enters the
// collision at second order in time (Guo-type): the value is C = m + Q/2 with
// m = sum_i h_i after streaming, solved exactly for the part linear in C,
//   C = (m + a/2) / (1 + sig/2),   Q = a - sig C.
// The reactions R_s (set_reaction) are kept apart: terms(), source() and value_post() are without
// them. A reaction makes the value implicit, C = m + Q/2 with Q = a - sig C + R(C). It is solved with two
// evaluations of R (reaction_rates()): at the value without R, then at the value with this first rate. The
// error of a step is of third order, so the run is of second order in time.
template <class Real, class CView>
struct ScalarSources {
  bool on[kMaxScalars] = {};  // scalar s has a source (else the terms below are unused)
  Real rate[kMaxScalars] = {};
  Real g[kMaxScalars][3] = {};
  CView q[kMaxScalars];          // per-cell source, or empty
  bool relax[kMaxScalars] = {};  // the sponge acts on scalar s
  Real target[kMaxScalars] = {};
  CView tf[kMaxScalars];  // per-cell target, or empty (then `target`)
  CView sig;              // sponge rate per cell

  // The part a of Q that does not depend on C, and the rate sg of the part that does.
  KOKKOS_FORCEINLINE_FUNCTION void terms(int s, int x, int y, int z, Real jx, Real jy, Real jz,
                                         Real& a, Real& sg) const {
    a = rate[s] + g[s][0] * jx + g[s][1] * jy + g[s][2] * jz;
    if (q[s].data() != nullptr) a += q[s](x, y, z);
    sg = 0;
    if (relax[s]) {
      sg = sig(x, y, z);
      a += sg * (tf[s].data() != nullptr ? Real(tf[s](x, y, z)) : target[s]);
    }
  }
  // C and Q from m = sum_i h_i after streaming (C = m + Q/2).
  KOKKOS_FORCEINLINE_FUNCTION void solve(int s, int x, int y, int z, Real jx, Real jy, Real jz,
                                         Real m, Real& c, Real& Q) const {
    Real a, sg;
    terms(s, x, y, z, jx, jy, jz, a, sg);
    close(m, a, sg, c, Q);
  }
  // The same with the rate r of a reaction.
  KOKKOS_FORCEINLINE_FUNCTION void solve(int s, int x, int y, int z, Real jx, Real jy, Real jz,
                                         Real m, Real r, Real& c, Real& Q) const {
    Real a, sg;
    terms(s, x, y, z, jx, jy, jz, a, sg);
    close(m, a + r, sg, c, Q);
  }
  KOKKOS_FORCEINLINE_FUNCTION static void close(Real m, Real a, Real sg, Real& c, Real& Q) {
    c = (m + Real(0.5) * a) / (Real(1) + Real(0.5) * sg);
    Q = a - sg * c;
  }
  // Q for a given value C.
  KOKKOS_FORCEINLINE_FUNCTION Real source(int s, int x, int y, int z, Real jx, Real jy, Real jz,
                                          Real c) const {
    Real a, sg;
    terms(s, x, y, z, jx, jy, jz, a, sg);
    return a - sg * c;
  }
  // C from the stored populations, m = sum_i h*_i = C + Q/2 (needs sig < 2).
  KOKKOS_FORCEINLINE_FUNCTION Real value_post(int s, int x, int y, int z, Real jx, Real jy,
                                              Real jz, Real m) const {
    Real a, sg;
    terms(s, x, y, z, jx, jy, jz, a, sg);
    return (m - Real(0.5) * a) / (Real(1) - Real(0.5) * sg);
  }
};

// The rates r[s] of the reactions of n scalars in one cell. m[s] = sum_i h_i + a / 2, sg[s]: ScalarSources::terms();
// rate(s, value): R_s, 0 without a reaction, where value(q) is the value of scalar q.
template <class Real, class Rate>
KOKKOS_FORCEINLINE_FUNCTION void reaction_rates(int n, const Real* m, const Real* sg, const Rate& rate, Real* r) {
  Real c[kMaxScalars];
  for (int s = 0; s < n; ++s) r[s] = 0;
  for (int k = 0; k < 2; ++k) {
    for (int s = 0; s < n; ++s) c[s] = (m[s] + Real(0.5) * r[s]) / (Real(1) + Real(0.5) * sg[s]);
    for (int s = 0; s < n; ++s) r[s] = rate(s, [&](int q) { return c[q]; });
  }
}
// The same for one scalar, rate(value), with d = 1 / (1 + sg / 2): arrays and more divisions cost 6 to 8 % of the
// step on a GPU.
template <class Real, class Rate>
KOKKOS_FORCEINLINE_FUNCTION Real reaction_rate(Real m, Real d, const Rate& rate) {
  Real r = 0;
  for (int k = 0; k < 2; ++k) r = rate((m + Real(0.5) * r) * d);
  return r;
}

template <class SS, class Real, class FView, class CView>
struct ScalarSetBase {
  using FViewIn = Kokkos::View<const Real****, typename FView::array_layout,
                               typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  static constexpr bool kReact = false;
  int n = 0;  // number of scalars
  FViewIn h_in[kMaxScalars];
  FView h_out[kMaxScalars];
  CView c_out[kMaxScalars];  // C per cell for the buoyancy force, or empty
  Real omega[kMaxScalars] = {};
  Real ref[kMaxScalars] = {};  // reference value (scalar_feq())

  // C of scalar s at cell (x, y, z) at the start of this step, from the input
  // populations. Without a source the collision conserves C, so this is the value
  // the last step stored in c_out, up to rounding (with a source Q: that plus Q/2);
  // unlike c_out it is not written in this pass, so any cell may read it.
  KOKKOS_FORCEINLINE_FUNCTION Real value_in(int s, int x, int y, int z) const {
    Real c = 0;
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i) c += Real(h_in[s](x, y, z, i));
    return c;
  }

  // Stream + collide scalar s at fluid cell (x, y, z), advected by the mass
  // flux (jx, jy, jz) = rho*u of this step's flow update; om: its relaxation rate there.
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update(int s, int x, int y, int z, int nx, int ny, int nz,
                                          const FlagView& flags, const TableView& table, Real jx,
                                          Real jy, Real jz, Real om) const {
    Real h[SS::Q];
    const Real c = pull(s, x, y, z, nx, ny, nz, flags, table, h);
    if (c_out[s].data() != nullptr) c_out[s](x, y, z) = c;
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i)
      h_out[s](x, y, z, i) = relax_scalar<SS>(i, h[i], om, c, jx, jy, jz, ref[s]);
  }
  // Streaming and boundaries: h_i of scalar s at fluid cell (x, y, z). Returns their sum.
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION Real pull(int s, int x, int y, int z, int nx, int ny, int nz,
                                        const FlagView& flags, const TableView& table, Real* h) const {
    const FViewIn& hi = h_in[s];
    const auto h_own = [&](int k) { return Real(hi(x, y, z, k)); };
    Real c = 0;
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i) {
      const int xs = wrap(x - SS::cx(i), nx);
      const int ys = wrap(y - SS::cy(i), ny);
      int zs = 0;
      if constexpr (SS::dim == 3) zs = wrap(z - SS::cz(i), nz);
      const CellId id = flags(xs, ys, zs);
      h[i] = is_boundary(id) ? scalar_boundary<SS>(i, s, table(id), h_own) : hi(xs, ys, zs, i);
      c += h[i];
    }
    return c;
  }
};

// The scalars with source terms. The kernels without them take the
// ScalarSetBase part only, so that they are the same code as before.
// React: a scalar has a reaction (set_reaction); a kernel of its own, so that the others do not get slower.
template <class SS, class Real, class FView, class CView, bool React = false>
struct ScalarSet : ScalarSetBase<SS, Real, FView, CView> {
  using Base = ScalarSetBase<SS, Real, FView, CView>;
  using typename Base::FViewIn;
  using Base::c_out;
  using Base::h_in;
  using Base::h_out;
  using Base::omega;
  using Base::pull;
  using Base::update;
  ScalarSources<Real, CView> src;  // scalars with a source store C in c_out
  static constexpr bool kReact = React;
  struct NoReactions {};
  std::conditional_t<React, Reactions<Real>, NoReactions> react;

  // update() for the kernels compiled with source terms (StreamCollide with
  // Sources = true): a scalar with a source gets the collision with the
  // source term (formulas at the top), the others update(). A separate
  // function, so that the kernels without sources stay exactly as they were.
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update_source(int s, int x, int y, int z, int nx, int ny,
                                                 int nz, const FlagView& flags,
                                                 const TableView& table, Real jx, Real jy,
                                                 Real jz, Real om, const Real* rates) const {
    if (!src.on[s]) {
      update(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz, om);
      return;
    }
    Real h[SS::Q], c, Q;
    const Real m = pull(s, x, y, z, nx, ny, nz, flags, table, h);
    if constexpr (React) {
      Real a, sg, r = 0;
      src.terms(s, x, y, z, jx, jy, jz, a, sg);
      const Real d = Real(1) / (Real(1) + Real(0.5) * sg);
      if (react.mixed)
        r = rates[s];
      else if (react.on(s))
        r = reaction_rate(m + Real(0.5) * a, d,
                          [&](Real value) { return react.rate(s, x, y, z, [&](int) { return value; }); });
      c = (m + Real(0.5) * (a + r)) * d;
      Q = a + r - sg * c;
    } else {
      src.solve(s, x, y, z, jx, jy, jz, m, c, Q);
    }
    c_out[s](x, y, z) = c;
    const Real half = Real(1) - Real(0.5) * om;
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i)
      h_out[s](x, y, z, i) = relax_scalar<SS>(i, h[i], om, half, c, Q, jx, jy, jz, this->ref[s]);
  }

  // The rates r[s] of the reactions of a cell when one of them reads another scalar (react.mixed).
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void mixed_rates(int x, int y, int z, int nx, int ny, int nz,
                                               const FlagView& flags, const TableView& table,
                                               Real jx, Real jy, Real jz, Real* r) const {
    Real m[kMaxScalars], sg[kMaxScalars], h[SS::Q];
    for (int s = 0; s < this->n; ++s) {
      Real a;
      src.terms(s, x, y, z, jx, jy, jz, a, sg[s]);
      m[s] = pull(s, x, y, z, nx, ny, nz, flags, table, h) + Real(0.5) * a;
    }
    reaction_rates(
        this->n, m, sg,
        [&](int s, const auto& value) { return react.on(s) ? react.rate(s, x, y, z, value) : Real(0); }, r);
  }
};

// Value of scalar s at cell (x, y, z). Boundary cells report their
// boundary's scalar_value[s]. stored: the value C the last step kept per cell
// (scalars with a source term, where sum_i h_i = C + Q/2), or an empty view.
template <class SS, class FView, class FlagView, class TableView, class Stored>
KOKKOS_INLINE_FUNCTION double cell_scalar(const FView& h, const FlagView& flags,
                                          const TableView& table, int s, int x, int y, int z,
                                          const Stored& stored) {
  const CellId id = flags(x, y, z);
  if (is_boundary(id)) return table(id).scalar_value[s];
  if (stored.data() != nullptr) return double(stored(x, y, z));
  double c = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < SS::Q; ++i) c += double(h(x, y, z, i));
  return c;
}

// Value of scalar s per cell (see cell_scalar).
template <class SS, class Exec, class FView, class FlagView, class TableView, class OutView,
          class Stored>
void compute_scalar(const FView& h, const FlagView& flags, const TableView& table,
                    const OutView& out, int s, const Stored& stored) {
  using Layout = typename FView::array_layout;
  const int nx = h.extent(0), ny = h.extent(1), nz = h.extent(2);
  Kokkos::parallel_for(
      "lattiflow::compute_scalar",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        out(x, y, z) = cell_scalar<SS>(h, flags, table, s, x, y, z, stored);
      });
}

}  // namespace lattiflow::detail
