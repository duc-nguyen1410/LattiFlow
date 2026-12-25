// Lattice velocity sets. Internal header (needs Kokkos).
//
// Tables are function-local constexpr arrays and every loop over directions is
// fully unrolled (LATTIFLOW_UNROLL), so on the GPU the compiler folds them into
// constants instead of reading memory.
#pragma once

#include <Kokkos_Core.hpp>

// nvcc understands "#pragma unroll" in both its host and device passes.
#if defined(__NVCC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define LATTIFLOW_UNROLL _Pragma("unroll")
#elif defined(__clang__)
#define LATTIFLOW_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define LATTIFLOW_UNROLL _Pragma("GCC unroll 32")
#else
#define LATTIFLOW_UNROLL
#endif

namespace lattiflow::detail {

struct D2Q9 {
  static constexpr int dim = 2;
  static constexpr int Q = 9;

  KOKKOS_FORCEINLINE_FUNCTION static constexpr double w(int i) {
    constexpr double t[9] = {4.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0, 1.0 / 9.0,
                             1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cx(int i) {
    constexpr int t[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cy(int i) {
    constexpr int t[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cz(int) { return 0; }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int opp(int i) {
    constexpr int t[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    return t[i];
  }
};

struct D3Q27 {
  static constexpr int dim = 3;
  static constexpr int Q = 27;

  // Order: rest (1), faces (6), edges (12), corners (8).
  KOKKOS_FORCEINLINE_FUNCTION static constexpr double w(int i) {
    constexpr double a = 8.0 / 27.0, b = 2.0 / 27.0, c = 1.0 / 54.0, d = 1.0 / 216.0;
    constexpr double t[27] = {a, b, b, b, b, b, b, c, c, c, c, c, c, c,
                              c, c, c, c, c, d, d, d, d, d, d, d, d};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cx(int i) {
    constexpr int t[27] = {0, 1, -1, 0, 0,  0, 0,  1, -1, 1, -1, 1, -1, 1,
                           -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cy(int i) {
    constexpr int t[27] = {0, 0,  0, 1, -1, 0, 0,  1, 1, -1, -1, 0, 0,  0,
                           0, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cz(int i) {
    constexpr int t[27] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1,
                           -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1};
    return t[i];
  }
  // Valid for every prefix used by D3Q7 / D3Q19 (opposites stay in the prefix).
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int opp(int i) {
    constexpr int t[27] = {0,  2,  1,  4,  3,  6,  5,  10, 9,  8,  7,  14, 13, 12,
                           11, 18, 17, 16, 15, 26, 25, 24, 23, 22, 21, 20, 19};
    return t[i];
  }
};

// D3Q19: rest, 6 faces, 12 edges (same order as the first 19 of D3Q27).
// Standard choice for 3D flow; D3Q27 adds the 8 corners for better isotropy
// in strongly turbulent / under-resolved flows.
struct D3Q19 {
  static constexpr int dim = 3;
  static constexpr int Q = 19;

  KOKKOS_FORCEINLINE_FUNCTION static constexpr double w(int i) {
    constexpr double a = 1.0 / 3.0, b = 1.0 / 18.0, c = 1.0 / 36.0;
    constexpr double t[19] = {a, b, b, b, b, b, b, c, c, c, c, c, c, c, c, c, c, c, c};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cx(int i) { return D3Q27::cx(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cy(int i) { return D3Q27::cy(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cz(int i) { return D3Q27::cz(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int opp(int i) { return D3Q27::opp(i); }
};

// D3Q19 with the corrected equilibrium (Config::equilibrium = Corrected; feq() in
// equilibrium.hpp, docs/methods.md §1.1). A lattice of its own, so that the
// kernels of D3Q19 itself stay exactly as they are.
struct D3Q19C : D3Q19 {};

// Whether the equilibrium of lattice S has the correction of its fourth moments.
template <class S>
inline constexpr bool kCorrectedEquilibrium = false;
template <>
inline constexpr bool kCorrectedEquilibrium<D3Q19C> = true;

// ---- Scalar-transport lattices (advection-diffusion, not flow) -------------
// These only need isotropy up to second order, with their own c_s^2.
// Used by the scalar transport (temperature, concentration).

struct D2Q5 {
  static constexpr int dim = 2;
  static constexpr int Q = 5;
  static constexpr double cs2 = 1.0 / 3.0;

  KOKKOS_FORCEINLINE_FUNCTION static constexpr double w(int i) {
    constexpr double t[5] = {1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cx(int i) { return D2Q9::cx(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cy(int i) { return D2Q9::cy(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cz(int) { return 0; }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int opp(int i) { return D2Q9::opp(i); }
};

struct D3Q7 {
  static constexpr int dim = 3;
  static constexpr int Q = 7;
  static constexpr double cs2 = 1.0 / 4.0;

  KOKKOS_FORCEINLINE_FUNCTION static constexpr double w(int i) {
    constexpr double t[7] = {1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0,
                             1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0};
    return t[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cx(int i) { return D3Q27::cx(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cy(int i) { return D3Q27::cy(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int cz(int i) { return D3Q27::cz(i); }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int opp(int i) { return D3Q27::opp(i); }
};

// Compile-time sanity check of a velocity set: weights sum to 1, first
// moments vanish, second moments are isotropic with the given c_s^2, and all
// directions are distinct.
template <class S, int cs2_den = 3>
constexpr bool stencil_is_valid() {
  double sw = 0, mx = 0, my = 0, mz = 0, xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
  for (int i = 0; i < S::Q; ++i) {
    const double w = S::w(i);
    sw += w;
    mx += w * S::cx(i);
    my += w * S::cy(i);
    mz += w * S::cz(i);
    xx += w * S::cx(i) * S::cx(i);
    yy += w * S::cy(i) * S::cy(i);
    zz += w * S::cz(i) * S::cz(i);
    xy += w * S::cx(i) * S::cy(i);
    xz += w * S::cx(i) * S::cz(i);
    yz += w * S::cy(i) * S::cz(i);
    for (int j = 0; j < i; ++j)
      if (S::cx(i) == S::cx(j) && S::cy(i) == S::cy(j) && S::cz(i) == S::cz(j)) return false;
    // opp(i) must be a valid index pointing the other way.
    const int o = S::opp(i);
    if (o < 0 || o >= S::Q || S::cx(o) != -S::cx(i) || S::cy(o) != -S::cy(i) ||
        S::cz(o) != -S::cz(i))
      return false;
  }
  auto near = [](double a, double b) { return (a - b) < 1e-14 && (b - a) < 1e-14; };
  const double cs2 = 1.0 / cs2_den;
  return near(sw, 1) && near(mx, 0) && near(my, 0) && near(mz, 0) && near(xx, cs2) &&
         near(yy, cs2) && near(zz, S::dim == 3 ? cs2 : 0.0) && near(xy, 0) && near(xz, 0) &&
         near(yz, 0);
}

static_assert(stencil_is_valid<D2Q9>(), "D2Q9 velocity set is inconsistent");
static_assert(stencil_is_valid<D3Q19>(), "D3Q19 velocity set is inconsistent");
static_assert(stencil_is_valid<D3Q27>(), "D3Q27 velocity set is inconsistent");
static_assert(stencil_is_valid<D2Q5, 3>(), "D2Q5 velocity set is inconsistent");
static_assert(stencil_is_valid<D3Q7, 4>(), "D3Q7 velocity set is inconsistent");

// Products with the components of c_i, which are 0 or +-1. Written out as c * v they
// stay in the machine code (0 * v is not 0 for every v), a third of the arithmetic of a
// time step; these give the same numbers without them. The components are constants
// after LATTIFLOW_UNROLL.

// sum += c * v
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void add_c(Real& sum, int c, Real v) {
  if (c > 0) sum += v;
  if (c < 0) sum -= v;
}

// c_i . (x, y, z). The products stay on the CPU: without them the compiler fuses the terms
// of the equilibrium in another order, and CPU and GPU then differ by round-off (BGK, HRR).
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real c_dot(int i, Real x, Real y, Real z) {
  KOKKOS_IF_ON_HOST(
      (return Real(S::cx(i)) * x + Real(S::cy(i)) * y + Real(S::cz(i)) * z;))
  KOKKOS_IF_ON_DEVICE((
      const int a = S::cx(i), b = S::cy(i), c = S::cz(i);
      Real s = a > 0 ? x : a < 0 ? -x : Real(0);
      if (b != 0) s = a != 0 ? (b > 0 ? s + y : s - y) : (b > 0 ? y : -y);
      if (c != 0) s = (a != 0 || b != 0) ? (c > 0 ? s + z : s - z) : (c > 0 ? z : -z);
      return s;))
}

}  // namespace lattiflow::detail
