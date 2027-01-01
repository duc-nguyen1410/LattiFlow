// What a wall at rest gives to a scalar (Solver::scalar_flux), and a fixed flux per area of a curved wall
// (Boundary::flux_by_area).
//
// The scalars see a wall as the faces between a fluid cell and a cell of the wall, whatever the flow sees.
// Through such a face comes, per step and in cell volumes of the level,
//   lattice scalar .......... h_i - h*_opp(i), the rule of the time step (scalar_boundary(), scalar.hpp)
//   finite-volume scalar .... dt 2 D (C_w - C), or the given flux (FvWall, weno_scalar.hpp), added up over the
//                             stages with their weights (fv_weight()); with bounds less what these hold back.
//
// flux_by_area: a slanted wall of area A has cell faces of the area sum_a |n_a| A. The flux q through the
// wall is a vector q n, so a face normal to axis a gets |n_a| q. The rules of the time step give every face q;
// AreaFlux holds the difference (|n_a| - 1) q per cell, added before the step to the population that the wall
// reflects (it comes back in the same step), or to the source of a finite-volume scalar.
#pragma once

#include <Kokkos_Core.hpp>

#include <vector>

#include "lattiflow/detail/cell/scalar.hpp"
#include "lattiflow/detail/cell/scalar_bounds.hpp"
#include "lattiflow/detail/cell/weno_scalar.hpp"

namespace lattiflow::detail {

// The fluxes that were asked for, each kept over the last window of a run (without finite volumes: its last step).
//
// Lattice scalars: with an odd number of steps in the window, one step before it counts too. The flux of one step holds u T
// of the cell at the wall, and a layer that is the same all along the wall keeps, with a force, a velocity that changes its
// sign in every step and never fades: sum (-1)^(y + t) j_y does not change, neither by collision nor by streaming nor at
// a wall. In two steps it cancels. A finite-volume scalar with buoyancy moves once per window and makes a pattern as long as it.
struct FluxRecord {
  struct Entry {
    CellId id;
    int s;
    bool fv;
    double sum = 0;      // level-0 units
    int steps = 0;       // that the sum covers
    long long end = -1;  // the time step after them
    double last = 0;     // lattice scalar: of the last step that was kept
    long long at = -1;   // the time step after it
    double mean() const { return sum / steps; }
  };
  std::vector<Entry> entries;
  bool on[2] = {false, false};  // the steps that run now are kept: lattice scalars, finite volumes
  long long ran = -1;           // the time step after the last run(), -1 if the scalars were set after it

  void start(bool fv, int steps, long long end) {
    on[fv] = !entries.empty();
    for (Entry& e : entries)
      if (e.fv == fv) {
        e.sum = 0, e.steps = steps, e.end = end;
      }
  }
  // Lattice scalars: a window of m steps begins. The step before it, for an odd m: kept, or before(e) if `known`.
  template <class Before>
  void start(int m, long long end, bool known, const Before& before) {
    start(false, m, end);
    for (Entry& e : entries)
      if (!e.fv && m % 2 == 1 && (known || e.at == end - m)) e.sum = e.at == end - m ? e.last : before(e), ++e.steps;
  }
  // Lattice scalars: a step (of level 0) begins that is kept.
  void step(long long end) {
    on[0] = !entries.empty();
    for (Entry& e : entries) e.last = 0, e.at = end;
  }
  void forget() {
    ran = -1;
    for (Entry& e : entries) e.end = e.at = -1;
  }
  // more(e) = what the sum of entry e gets, for every flux of this kind (of scalar s, or all: -1).
  template <class Add>
  void add(bool fv, int s, const Add& more) {
    if (!on[fv]) return;
    for (Entry& e : entries)
      if (e.fv == fv && (s < 0 || e.s == s)) {
        const double flux = more(e);
        e.sum += flux, e.last += flux;
      }
  }
};

// Through one face of a cell of value C, for a wall at rest; D: diffusivity times dt.
template <class Real, class Entry>
KOKKOS_INLINE_FUNCTION double fv_wall_flux(const Entry& e, int s, Real C, Real D, Real dt) {
  const FvWall<Real> w = fv_wall<Real>(e, s, dt, Real(0));
  return w.given ? w.into(C, D, Real(0)) : (w.value ? 2 * D * (w.c - C) : Real(0));
}

// |n_a| of the wall `id` at the face of a cell towards f = +-e_a, from the fractions q(k) of the links along
// c_k to the wall that cross this side of the cell: the plane with n . (q_k c_k) = 1 for all of them (least
// squares). id_at(i): id of the cell x - c_i.
template <class S, class Frac, class NbrId>
KOKKOS_INLINE_FUNCTION double face_share(const int (&f)[3], CellId id, const Frac& q, const NbrId& id_at) {
  double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0, v[3] = {0, 0, 0};
  for (int k = 1; k < S::Q; ++k) {
    const int c[3] = {S::cx(k), S::cy(k), S::cz(k)};
    const double part = q(k);
    if (c[0] * f[0] + c[1] * f[1] + c[2] * f[2] != 1 || !(part > 0) || id_at(S::opp(k)) != id) continue;
    const double r[3] = {part * c[0], part * c[1], part * c[2]};
    xx += r[0] * r[0], yy += r[1] * r[1], zz += r[2] * r[2];
    xy += r[0] * r[1], xz += r[0] * r[2], yz += r[1] * r[2];
    for (int a = 0; a < 3; ++a) v[a] += r[a];
  }
  const double e = 1e-6 * (xx + yy + zz);  // fewer links than unknowns: the shortest n
  if (e == 0) return 1;
  xx += e, yy += e, zz += e;
  const double n[3] = {v[0] * (yy * zz - yz * yz) - xy * (v[1] * zz - yz * v[2]) + xz * (v[1] * yz - yy * v[2]),
                       xx * (v[1] * zz - yz * v[2]) - v[0] * (xy * zz - yz * xz) + xz * (xy * v[2] - v[1] * xz),
                       xx * (yy * v[2] - v[1] * yz) - xy * (xy * v[2] - v[1] * xz) + v[0] * (xy * yz - yy * xz)};
  const double size = Kokkos::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  return size > 0 ? Kokkos::fabs(n[0] * f[0] + n[1] * f[1] + n[2] * f[2]) / size : 1.0;
}

// The cells beside a wall with flux_by_area and what they get more than the rules give, per step:
// more(cell, scalar, i) for the population i that comes back from the wall.
template <class Real, class Device>
struct AreaFlux {
  Kokkos::View<index_t*, Device> cells;
  Kokkos::View<Real***, Kokkos::LayoutRight, Device> more;
};

inline void require_wall_at_rest(int type, bool moves, CellId id) {
  if (type != kBcBounceBack || moves)
    throw std::invalid_argument("lattiflow::scalar_flux: boundary " + std::to_string(int(id)) +
                                " is not a wall at rest");
}

}  // namespace lattiflow::detail
