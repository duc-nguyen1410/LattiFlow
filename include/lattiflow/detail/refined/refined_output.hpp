// Outputs of the refined solver from the stored populations
// (docs/algorithms/refined_output.md):
//
//   block_cell_values() .. cell id, density, velocity or a scalar of one
//                          interior cell of a block, in double
//
// Every output (density(), velocity(), scalar(), level_values(), VTK) goes
// through block_cell_values(), so they all agree exactly.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/forcing.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_moments.hpp"

namespace lattiflow::detail {

// Value(s) of padded cell p of block b: what = -1 cell id, 0 density,
// 1 velocity (out[0 .. 2]), 2 + s scalar s (h: its populations). g holds
// post-collision populations; (fx, fy, fz) is the level's uniform force, sc
// the level's scalars (buoyancy); nu the level's lattice viscosity and lv =
// 2^-L scale a porous zone's permeability. Boundary cells report their
// boundary's values; porous cells the superficial (Darcy) velocity. ib: the
// level's IBM force field of the last step (RefinedIbmField, refined_ibm.hpp),
// part of F like on the regular solver.
struct NoIbmField {
  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void add(int, int, T&, T&, T&) const {}
};
// src (BlockSources): the level's given force per cell (set_body_force_field)
// and its sponge, whose forces are part of F, and the
// scalars with a source term, whose value is the one the last step kept per
// cell (sum_i h_i = C + Q/2 there).
template <class S, class SS, class Real, class FView, class FlagView, class TableView,
          class ScalarsT, class IbT = NoIbmField, class Src = NoBlockSources>
KOKKOS_INLINE_FUNCTION void block_cell_values(const FView& g, const FView& h, const FlagView& f,
                                              const TableView& t, const ScalarsT& sc, Real fx,
                                              Real fy, Real fz, double nu, double lv, int what,
                                              int p, int b, double* out,
                                              const IbT& ib = IbT{}, const Src& src = Src{}) {
  constexpr bool kSources = !std::is_same_v<Src, NoBlockSources>;
  const int s = what - 2;
  const CellId id = f(p, b);
  if (what == -1) {
    out[0] = id;
    return;
  }
  if (what >= 2) {  // scalar: boundary cells report their value
    double c = 0;
    if (is_boundary(id)) {
      c = t(id).scalar_value[s];
    } else {
      if constexpr (kSources) {
        if (src.scalar.on[s]) {
          out[0] = double(sc.c[s](p, b));
          return;
        }
      }
      for (int i = 0; i < SS::Q; ++i) c += double(h(p, i, b));
    }
    out[0] = c;
    return;
  }
  if (is_boundary(id)) {
    const auto e = t(id);
    out[0] = what == 0 ? double(e.rho) : double(e.ux);
    out[1] = e.uy;
    out[2] = e.uz;
    return;
  }
  double rho = 0, jx = 0, jy = 0, jz = 0;
  for (int i = 0; i < S::Q; ++i) {
    const double gi = g(p, i, b);
    rho += gi;
    jx += gi * S::cx(i);
    jy += gi * S::cy(i);
    jz += gi * S::cz(i);
  }
  if (what == 0) {
    out[0] = rho;
    return;
  }
  double F[3] = {fx, fy, fz};
  if (sc.n_buoyant > 0) {
    for (int a = 0; a < 3; ++a) F[a] = sc.buoy.f0[a];
    for (int k = 0; k < sc.n_buoyant; ++k)
      for (int a = 0; a < 3; ++a) F[a] += double(sc.buoy.b[k][a]) * sc.c[k](p, b);
  }
  {  // immersed bodies
    Real ix = 0, iy = 0, iz = 0;
    ib.add(p, b, ix, iy, iz);
    F[0] += ix;
    F[1] += iy;
    F[2] += iz;
  }
  if constexpr (kSources) src.sponge.add_field(p, b, 0, F[0], F[1], F[2]);
  // g holds post-collision populations: rho u = j* - F/2 (forcing.hpp);
  // in porous zones the superficial (Darcy) velocity
  const bool porous = id >= kFirstPorousId;
  double eps = 1, nuk = 0, fe = 0;
  if (porous) {
    const auto e = t(id);
    eps = e.porosity;
    nuk = nu * double(e.inv_k) * lv * lv;
    fe = double(e.fe) * lv;
  }
  const double j[3] = {jx, jy, jz};
  if constexpr (kSources) {  // sponge layer, as cell_moments() (fields.hpp)
    const auto sp = src.cell_all(p, b);
    const double sig = double(sp.sig);
    if (sig > 0.0) {
      double ut[3];
      double w[6];
      for (int a = 0; a < 6; ++a) w[a] = sp.w[a];
      for (int a = 0; a < 3; ++a) ut[a] = sp.ut[a];
      if (porous)
        sponge_porous(sig, ut, rho, eps, F, nuk);
      else
        sponge_force(sig, w, ut, rho, jx, jy, jz, F[0], F[1], F[2], -0.5);
    }
  }
  velocity_post(rho, j, F, porous, eps, nuk, fe, out);
}

}  // namespace lattiflow::detail
