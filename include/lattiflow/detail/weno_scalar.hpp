// Finite-volume scalars with fifth-order WENO-Z reconstruction
// (ScalarScheme::Weno5, docs/algorithms/weno_scalar.md), beside the lattice
// Boltzmann flow. The scalar is one value C per cell; the flow is unchanged.
//
//   dC/dt + div(j C) = D lap C + Q,   j = rho u (the mass flux of the flow,
//                                     as for the lattice scalars, scalar.hpp)
//
// Conservative update of cell (unit cells, lattice units):
//   dC/dt = Q - sum_axes (F_{i+1/2} - F_{i-1/2})
//   F_{i+1/2} = j_f C_f - D (C_{i+1} - C_i),   j_f = (j_i + j_{i+1}) / 2,
// C_f the WENO5-Z value at the face from the upwind side (sign of j_f).
// Time: SSP-RK3 over a window of m flow steps (solver_impl.hpp, advance_fv).
//
// Walls (boundary cells next to the fluid along an axis): the wall face
// flux is set directly, F_w = 0 (zero flux) or the diffusive flux to the wall
// value C_w over half a cell, -2 D (C_w - C) (sign along the axis); no mass
// flux crosses a wall. The faces near a wall read ghost values beyond it,
// mirrored about the wall face: C_ghost = C_mirror (zero flux) or
// 2 C_w - C_mirror (value). The update stays conservative: the total changes
// only by the wall face fluxes, so zero-flux walls keep it exactly.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/grid.hpp"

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

// Flux through the face between v[2] and v[3] (six values v[0..5] along the
// axis, ghost values beyond walls): mass flux jf through the face, diffusivity D.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION Real weno5_flux(const Real* v, Real jf, Real D) {
  const Real cf = jf > 0 ? weno5z_face(v[0], v[1], v[2], v[3], v[4])
                         : weno5z_face(v[5], v[4], v[3], v[2], v[1]);
  return jf * cf - D * (v[3] - v[2]);
}

// One SSP-RK3 stage of finite-volume scalar s on every fluid cell:
//   out = a c0 + b (c + dt R(c)),   R(c) = Q - div F (formulas at the top),
// Q = rate + g . us + q(x) (set_scalar_source; us is the advecting mass flux).
// Boundary cells copy c. Needs at least 3 fluid cells between the walls of an
// axis (checked by the solver).
template <class Real, class CView, class UView, class FlagView, class TableView>
struct WenoStage {
  CView c0, c, out;
  UView us;  // advecting mass flux (dim, nx, ny, nz), 0 in boundary cells
  FlagView flags;
  TableView table;
  CView q;  // per-cell source, or empty
  int n[3] = {1, 1, 1};
  int dim = 2;
  int s = 0;
  Real a = 0, b = 1, dt = 1, D = 0, rate = 0, g[3] = {0, 0, 0};

  KOKKOS_FUNCTION void operator()(const int x, const int y, const int z) const {
    if (is_boundary(flags(x, y, z))) {
      out(x, y, z) = c(x, y, z);
      return;
    }
    const int p0[3] = {x, y, z};
    Real div = 0;
    for (int ax = 0; ax < dim; ++ax) {
      Real v[7];             // values at offsets -3 .. 3 along the axis
      Real j[3] = {0, 0, 0};  // mass flux of the cells at offsets -1, 0, 1
      v[3] = c(x, y, z);
      j[1] = Real(us(ax, x, y, z));
      int lo = 4, hi = 4;  // offset of the first wall cell on each side (4: none within 3)
      CellId idlo = 0, idhi = 0;
      for (int side = -1; side <= 1; side += 2) {
        for (int k = 1; k <= 3; ++k) {
          int p[3] = {x, y, z};
          p[ax] = fv_wrap(p0[ax] + side * k, n[ax]);
          const CellId id = flags(p[0], p[1], p[2]);
          if (is_boundary(id)) {
            (side < 0 ? lo : hi) = k;
            (side < 0 ? idlo : idhi) = id;
            break;
          }
          v[3 + side * k] = c(p[0], p[1], p[2]);
          if (k == 1) j[1 + side] = Real(us(ax, p[0], p[1], p[2]));
        }
      }
      // ghost values beyond the walls, mirrored about the wall face
      bool val_lo = false, val_hi = false;
      Real cw_lo = 0, cw_hi = 0;
      if (hi <= 3) {
        val_hi = table(idhi).scalar_type[s] == kScValue;
        cw_hi = table(idhi).scalar_value[s];
        for (int k = hi; k <= 3; ++k) {
          const Real m = v[3 + 2 * hi - 1 - k];
          v[3 + k] = val_hi ? 2 * cw_hi - m : m;
        }
      }
      if (lo <= 3) {
        val_lo = table(idlo).scalar_type[s] == kScValue;
        cw_lo = table(idlo).scalar_value[s];
        for (int k = lo; k <= 3; ++k) {
          const Real m = v[3 - (2 * lo - 1 - k)];
          v[3 - k] = val_lo ? 2 * cw_lo - m : m;
        }
      }
      const Real fhi = hi == 1 ? (val_hi ? -2 * D * (cw_hi - v[3]) : Real(0))
                               : weno5_flux(v + 1, Real(0.5) * (j[1] + j[2]), D);
      const Real flo = lo == 1 ? (val_lo ? -2 * D * (v[3] - cw_lo) : Real(0))
                               : weno5_flux(v, Real(0.5) * (j[0] + j[1]), D);
      div += fhi - flo;
    }
    Real Q = rate;
    for (int ax = 0; ax < dim; ++ax) Q += g[ax] * Real(us(ax, x, y, z));
    if (q.data() != nullptr) Q += q(x, y, z);
    out(x, y, z) = a * c0(x, y, z) + b * (c(x, y, z) + dt * (Q - div));
  }
};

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
                                          Real jy, Real jz) const {
    if (fv[s].data() == nullptr) Set::update(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz);
  }
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update_source(int s, int x, int y, int z, int nx, int ny, int nz,
                                                 const FlagView& flags, const TableView& table,
                                                 Real jx, Real jy, Real jz) const {
    if (fv[s].data() == nullptr)
      Set::update_source(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz);
  }
  KOKKOS_FORCEINLINE_FUNCTION Real value_in(int s, int x, int y, int z) const {
    return fv[s].data() != nullptr ? Real(fv[s](x, y, z)) : Set::value_in(s, x, y, z);
  }
};

}  // namespace lattiflow::detail
