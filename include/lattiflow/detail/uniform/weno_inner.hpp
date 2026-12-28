// One stage of a finite-volume scalar (ScalarStage, weno_scalar.hpp) as two kernels, for a GPU: a
// short form for the cells that no rule for boundaries concerns, and ScalarStage itself for the
// others, on a list.
//
// ScalarStage finds neighbours, walls and ghost values with indices that are known only while it
// runs (axis, side, distance). A thread of a GPU cannot keep such arrays in registers; they go to
// its local memory, which lies in the memory of the card (docs/gpu-guide.md). Away from boundaries
// all that is not needed, and here every index is a constant. The sums are the same, in the same
// order: the result is the same bit for bit, or to round-off where the compiler fuses a product
// and a sum in only one of the two forms.
#pragma once

#include <Kokkos_Core.hpp>

#include <string>

#include "lattiflow/detail/cell/link_flux.hpp"
#include "lattiflow/detail/uniform/time_step.hpp"
#include "lattiflow/detail/cell/weno_scalar.hpp"

namespace lattiflow::detail {

// Whether InnerStage knows every member of the stage: ScalarStage has as many as the first list
// below. With one more, all cells take the full form: slower, never wrong. A new member of
// ScalarStage therefore needs two changes here:
//   1. InnerStage does what it stands for, or fv_short_form() returns false while it is in use;
//   2. both lists get one {} more (tests/test_weno_inner.cpp fails until then).
template <class Stage>
constexpr bool fv_known_members() {
  constexpr bool all = requires {
    Stage{{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
          {}, {}, {}, {}, {}, {}, {}};
  };
  constexpr bool more = requires {
    Stage{{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
          {}, {}, {}, {}, {}, {}, {}, {}};
  };
  return all && !more;
}

constexpr int kFvReach = 3;  // largest reach of the face values (WenoFaces, MusclFaces)

// Whether the stage can run in the short form (on a GPU; a CPU keeps the full one).
template <class Exec, class Stage>
bool fv_short_form(const Stage& st) {
  static_assert(decltype(st.faces)::reach <= kFvReach);
  if (kOnCpu<Exec> || !fv_known_members<Stage>()) return false;
  for (int a = 0; a < st.dim; ++a)
    if (st.n[a] < kFvReach) return false;  // wrap() goes round once
  return true;
}

// Whether the rules for boundaries concern the cell: a boundary cell; one with a boundary cell
// within kFvReach cells along an axis (ghost values); or one beside a boundary cell (mass can cross
// its boundary, ScalarStage::ex). id(o): the id at offset o = (ox, oy, oz).
template <class S, class Id>
KOKKOS_INLINE_FUNCTION bool fv_near_rules(const Id& id) {
  if (fv_near_boundary<S>(id)) return true;
  for (int a = 0; a < S::dim; ++a)
    for (int k = -kFvReach; k <= kFvReach; ++k)
      if (is_boundary(id({a == 0 ? k : 0, a == 1 ? k : 0, a == 2 ? k : 0}))) return true;
  return false;
}

// The short form. Dim: number of axes; Layout: order of the cells in memory; near: 1 in the cells
// of the list, which it leaves out, or an empty view (no boundaries). Boundary cells copy c.
template <int Dim, class Layout, class Stage, class Marks>
struct InnerStage {
  using Real = decltype(Stage::dt);
  Stage s;
  Marks near;

  // the value of a field at offset k along axis A
  template <int A, class View>
  KOKKOS_FORCEINLINE_FUNCTION Real value(const View& c, int x, int y, int z, int k) const {
    return c(A == 0 ? wrap(x + k, s.n[0]) : x, A == 1 ? wrap(y + k, s.n[1]) : y,
             A == 2 ? wrap(z + k, s.n[2]) : z);
  }
  // ScalarStage::add_anti() for one face, or for the cell (k = Dim)
  KOKKOS_FORCEINLINE_FUNCTION void add(int x, int y, int z, int k, Real v) const {
    s.anti(x, y, z, k) = s.rk.a == Real(0) ? v : s.anti(x, y, z, k) + v;
  }
  // fv_cell_fluxes() without walls
  template <int A>
  KOKKOS_FORCEINLINE_FUNCTION void fluxes(int x, int y, int z, Real cc, Real& div,
                                          Real (&flux)[3]) const {
    constexpr int R = decltype(s.faces)::reach;
    Real v[2 * R + 1];
    LATTIFLOW_UNROLL
    for (int k = -R; k <= R; ++k) v[R + k] = k == 0 ? cc : value<A>(s.c, x, y, z, k);
    Real jlo = Real(s.js(x, y, z, A));
    Real jhi = Real(s.js(A == 0 ? wrap(x + 1, s.n[0]) : x, A == 1 ? wrap(y + 1, s.n[1]) : y,
                         A == 2 ? wrap(z + 1, s.n[2]) : z, A));
    if constexpr (Stage::kParts) s.part.share(jlo, jhi);
    Real Dlo = s.dt * s.D, Dhi = Dlo;
    if constexpr (Stage::kEddy) {  // fv_eddy_axis()
      const Real nu = s.eddy.sum(x, y, z);
      Dhi += s.eddy.share * Real(0.5) * (nu + value<A>(s.eddy.sum, x, y, z, 1));
      Dlo += s.eddy.share * Real(0.5) * (nu + value<A>(s.eddy.sum, x, y, z, -1));
    }
    const Real fhi = fv_flux(s.faces, v + 1, jhi, Dhi), flo = fv_flux(s.faces, v, jlo, Dlo);
    if (s.anti.data() != nullptr)
      add(x, y, z, A, fv_beyond_upwind(flo, jlo, v[R - 1], v[R], Dlo, s.weight, s.rk.a == Real(0)));
    div += fhi - flo;
    flux[A] = Real(0.5) * (jlo + jhi);
  }
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, s.n[0], s.n[1], s.n[2], x, y, z);
    if (near.data() != nullptr && near(x, y, z)) {
      if (is_boundary(s.flags(x, y, z))) s.out(x, y, z) = s.c(x, y, z);
      return;
    }
    const Real cc = s.c(x, y, z);
    Real div = 0, flux[3] = {0, 0, 0};
    fluxes<0>(x, y, z, cc, div, flux);
    fluxes<1>(x, y, z, cc, div, flux);
    if constexpr (Dim == 3) fluxes<2>(x, y, z, cc, div, flux);
    double rho0 = s.r0(x, y, z), rho1 = s.r1(x, y, z);
    Real E = 0;
    if constexpr (Stage::kParts) s.part.density(rho0, rho1, E);
    Real Q = s.rate;
    if (s.q.data() != nullptr) Q += s.q(x, y, z);
    if (s.sig.data() != nullptr)
      Q += s.sig(x, y, z) * ((s.tf.data() != nullptr ? s.tf(x, y, z) : s.target) - cc);
    Q *= s.dt;
    Q += s.g[0] * flux[0];
    Q += s.g[1] * flux[1];
    if constexpr (Dim == 3) Q += s.g[2] * flux[2];
    s.out(x, y, z) = s.rk.advance(Real(rho0), Real(rho1), s.c0(x, y, z), cc, Q - div);
    if (s.anti.data() != nullptr)
      add(x, y, z, Dim, ((s.rk.a == Real(0) ? Real(1) : Real(0)) - s.weight) *
                            (s.sig.data() != nullptr ? s.dt * s.sig(x, y, z) : Real(0)) * cc);
  }
};

// ScalarStage on the cells of a list.
template <class Layout, class Stage, class List>
struct ListedStage {
  Stage s;
  List list;
  KOKKOS_FUNCTION void operator()(const index_t k) const {
    int x, y, z;
    cell_coords<Layout>(list(k), s.n[0], s.n[1], s.n[2], x, y, z);
    s(x, y, z);
  }
};

// The fluid cells for the full form, as a list; marks: 1 in them and in the boundary cells, else 0.
template <class S, class Exec, class List, class Flags>
List fv_rule_cells(const Flags& flags, const Flags& marks) {
  using Layout = typename Flags::array_layout;
  const int nx = flags.extent(0), ny = flags.extent(1), nz = flags.extent(2);
  return list_cells<Exec, List>(
      "lattiflow::fv_rule_cells", nx * ny * nz, KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const bool near = fv_near_rules<S>([&](const int(&o)[3]) {
          return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
        });
        marks(x, y, z) = near ? 1 : 0;
        return near && !is_boundary(flags(x, y, z));
      });
}

// One stage in the short form. marks, list: from fv_rule_cells(), or empty (no boundary cells).
template <int Dim, class Exec, class Stage, class Marks, class List>
void run_short_form(const std::string& name, const Stage& st, const Marks& marks, const List& list) {
  using Layout = typename Marks::array_layout;
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  Kokkos::parallel_for(name, Range(0, st.n[0] * st.n[1] * st.n[2]),
                       InnerStage<Dim, Layout, Stage, Marks>{st, marks});
  if (list.extent(0) > 0)
    Kokkos::parallel_for(name + "_near", Range(0, index_t(list.extent(0))),
                         ListedStage<Layout, Stage, List>{st, list});
}

}  // namespace lattiflow::detail
