// The phase of two fluids moved by finite volumes (PhaseField::scheme = Weno5) in place of the
// populations h of phase_field.hpp: one step of one cell, for the same equation,
//   phi(t + 1) = phi - sum over the faces of u phi_f
//                + sum_i 6 w_i M [phi(x + c_i) - phi(x) - c_i . (s(x) + s(x + c_i)) / 2],
// with s = 4 phi (1 - phi) / W n (PhaseCellOut::sharp) and u of step t.
//   phi_f   the WENO-5 value at the face (weno_scalar.hpp), moved half a step on: phi_f - (u . s) / 2.
//           s is grad phi in an interface that is at rest with itself, so this is the value at the
//           middle of the step: second order in time with one evaluation.
//   sum_i   the flux of the mobility along the links of the lattice, not through the faces: along
//           the axes alone a small bubble at rest becomes a little square.
// What one cell gives, its neighbour gets: the sum of phi stays. Nothing goes through a wall. The
// contact angle comes in through s and the forces, which phase_cell() takes with the phase behind
// the wall.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/detail/cell/weno_scalar.hpp"

namespace lattiflow::detail {

constexpr int kPhaseReach = 3;  // cells along an axis that one step reads on each side
// The mobility from which this step is unstable: 2 / sum_i 6 w_i (1 - cos k . c_i) for the wave k that changes
// fastest, (pi, pi) in 2D, (pi, pi, 0) on D3Q19 and (pi, pi, pi) on D3Q27.
template <class S>
constexpr double kMostMobility = S::Q == 27 ? 9.0 / 26.0 : 0.375;

// phi(dx, dy, dz), wall(dx, dy, dz): phase of the cell at that distance, and whether it is a wall;
// s(a, dx, dy, dz), u(a, dx, dy, dz): component a of s and u there. M: mobility.
template <class S, class Real, class Phi, class Sharp, class Velocity, class Wall>
KOKKOS_FORCEINLINE_FUNCTION Real phase_volume_step(Real M, const Phi& phi, const Sharp& s,
                                                   const Velocity& u, const Wall& wall) {
  const auto carried = [&](int dx, int dy, int dz) {  // u . s
    Real t = u(0, dx, dy, dz) * s(0, dx, dy, dz) + u(1, dx, dy, dz) * s(1, dx, dy, dz);
    if constexpr (S::dim == 3) t += u(2, dx, dy, dz) * s(2, dx, dy, dz);
    return t;
  };
  const Real own = phi(0, 0, 0), own_carried = carried(0, 0, 0);
  Real sum = 0;
  LATTIFLOW_UNROLL
  for (int a = 0; a < S::dim; ++a) {
    const int ex = a == 0, ey = a == 1, ez = a == 2;
    Real v[2 * kPhaseReach + 1];
    bool w[2 * kPhaseReach + 1];
    LATTIFLOW_UNROLL
    for (int k = -kPhaseReach; k <= kPhaseReach; ++k) {
      v[kPhaseReach + k] = k == 0 ? own : phi(k * ex, k * ey, k * ez);
      w[kPhaseReach + k] = k != 0 && wall(k * ex, k * ey, k * ez);
    }
    const Real ua = u(a, 0, 0, 0);
    LATTIFLOW_UNROLL
    for (int side = 0; side < 2; ++side) {  // the faces to x - e_a and x + e_a, between q[2] and q[3]
      const int k = 2 * side - 1;
      if (w[kPhaseReach + k]) continue;
      Real q[6];  // behind a wall: the value of the last cell in front of it
      q[2] = v[side + 2];
      q[3] = v[side + 3];
      q[1] = w[side + 1] ? q[2] : v[side + 1];
      q[4] = w[side + 4] ? q[3] : v[side + 4];
      q[0] = w[side + 1] || w[side] ? q[1] : v[side];
      q[5] = w[side + 4] || w[side + 5] ? q[4] : v[side + 5];
      const Real uf = Real(0.5) * (ua + u(a, k * ex, k * ey, k * ez));
      const Real flux = uf * (WenoFaces{}(q, uf > Real(0)) -
                              Real(0.25) * (own_carried + carried(k * ex, k * ey, k * ez)));
      sum += side == 0 ? flux : -flux;
    }
  }
  const Real s0 = s(0, 0, 0, 0), s1 = s(1, 0, 0, 0), s2 = S::dim == 3 ? s(2, 0, 0, 0) : Real(0);
  LATTIFLOW_UNROLL
  for (int i = 1; i < S::Q; ++i) {
    const int x = S::cx(i), y = S::cy(i), z = S::cz(i);
    if (wall(x, y, z)) continue;
    Real cs = 0;
    if (x != 0) cs += Real(x) * (s0 + s(0, x, y, z));
    if (y != 0) cs += Real(y) * (s1 + s(1, x, y, z));
    if (z != 0) cs += Real(z) * (s2 + s(2, x, y, z));
    sum += Real(6) * Real(S::w(i)) * M * (phi(x, y, z) - own - Real(0.5) * cs);
  }
  return own + sum;
}

}  // namespace lattiflow::detail
