// The heat of a cell with ice and water, for the regular solver (solver_ice.hpp) and the refined one
// (refined_ice.hpp). The model is described at the top of solver_ice.hpp and in docs/algorithms/ice.md.
#pragma once

#include "lattiflow/detail/cell/scalar.hpp"

namespace lattiflow::detail {

// Temperature and share of water of a cell with the heat H and the salt M; a = G M.
template <class Real>
struct IceLaw {
  Real tm, latent, capacity, conductivity, diffusivity, slope;
  Real part = Kokkos::min(Real(1), capacity);  // a at the top
  KOKKOS_FORCEINLINE_FUNCTION void state(Real H, Real a, Real& T, Real& phi) const {
    const Real d = H - tm;
    if (a > Real(0)) {
      const Real b = d + a * (Real(1) - capacity), root = Kokkos::sqrt(b * b + Real(4) * latent * a * capacity);
      phi = Kokkos::min(Real(1), b > Real(0) ? (b + root) / (Real(2) * latent)
                                              : Real(2) * a * capacity / (root - b));
      T = phi >= Real(1) ? H - latent : tm + (d - latent * phi) / (phi + capacity * (Real(1) - phi));
      return;
    }
    phi = d <= Real(0) ? Real(0) : d >= latent ? Real(1) : d / latent;
    T = d < Real(0) ? tm + d / capacity : d > latent ? H - latent : tm;
  }
  // Fresh water is not colder than Tm, ice not warmer; a cell with both is at the melting point of its water.
  KOKKOS_FORCEINLINE_FUNCTION Real heat(Real T, Real phi, Real a) const {
    if (phi >= Real(1)) return latent + (slope > Real(0) ? T : Kokkos::max(T, tm));
    if (phi <= Real(0)) return tm + capacity * Kokkos::min(T - tm, Real(0));
    return tm + latent * phi - a / phi * (phi + capacity * (Real(1) - phi));
  }
  // Share of water at the heat H beside water of the salinity S
  KOKKOS_FORCEINLINE_FUNCTION Real share(Real H, Real S) const {
    const Real g = slope * S;
    return Kokkos::clamp((H - tm + g * capacity) / (latent - g * (Real(1) - capacity)), Real(0), Real(1));
  }
  // tau - 1/2 of the odd part, cs2 of the scalar lattice
  KOKKOS_FORCEINLINE_FUNCTION Real odd(Real phi, Real cs2) const {
    return diffusivity * (phi + (Real(1) - phi) * conductivity) / (part * cs2);
  }
};
// A cell becomes ice below kIceClose and water above kIceOpen, so it does not change in every step.
constexpr double kIceClose = 0.45, kIceOpen = 0.55;
// An ice cell exchanges this part of the difference to the salt of the water beside it, per step.
constexpr double kIceSalt = 0.05;

// Whether a diagonal link c has no way through water: the cells at every order of its components are solid.
// solid(o): of the cell at the offset o.
template <class Solid>
KOKKOS_INLINE_FUNCTION bool closed_corner(const int (&c)[3], const Solid& solid) {
  bool reach[8] = {true};
  int all = 0;
  for (int a = 0; a < 3; ++a) all |= c[a] != 0 ? 1 << a : 0;
  if ((all & (all - 1)) == 0) return false;  // along an axis
  for (int m = 1; m < 8; ++m) {
    reach[m] = false;
    if ((m & ~all) != 0 || solid({m & 1 ? c[0] : 0, m & 2 ? c[1] : 0, m & 4 ? c[2] : 0})) continue;
    for (int a = 0; a < 3; ++a) reach[m] = reach[m] || ((m >> a & 1) && reach[m ^ (1 << a)]);
  }
  return !reach[all];
}

template <class SS, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real ice_feq(int i, Real part, Real H, Real T, Real jx, Real jy, Real jz, Real ref) {
  if (i == 0) return H - part * Real(1.0 - SS::w(0)) * T;
  return scalar_feq<SS>(i, T, jx, jy, jz, ref) - (Real(1) - part) * Real(SS::w(i)) * T;
}

}  // namespace lattiflow::detail
