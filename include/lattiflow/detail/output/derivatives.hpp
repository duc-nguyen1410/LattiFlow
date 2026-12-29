// Post-processing: finite-difference operators on grid fields and the vortex
// criteria built on the velocity gradient (docs/algorithms/derivatives.md).
//
// Every function acts on plain views plus a cell-id view (the fluid mask), so
// any solver can call them on its own grid (the block-refined solver per level). Fields are double, C order on every backend:
//   Field (c, x, y, z): c components (1 scalar, dim vector, dim*dim tensor).
// A cell is fluid unless is_boundary(id) (porous cells are fluid). Outputs are
// 0 on non-fluid cells.
//
// Stencils along axis a, at a fluid cell 0 with neighbours +-1, +-2, +3:
//   both neighbours fluid   f' = (f1 - f-1) / 2              f'' = f1 - 2 f0 + f-1
//   one side fluid (+)      f' = (-3 f0 + 4 f1 - f2) / 2      f'' = 2 f0 - 5 f1 + 4 f2 - f3
//     ... with fewer fluid cells: f' = f1 - f0 (first order); f'' = f0 - 2 f1 + f2, else 0
//   no fluid neighbour      0
// Neighbours wrap periodically (the domain is periodic where no boundary
// cells are placed). Derivatives are divided by dx (dx^2 for f'').
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/flow_cell.hpp"
#include "lattiflow/detail/cell/step_cells.hpp"

namespace lattiflow::detail {

// Grid extents and spacing of a field.
struct GridExt {
  int n[3] = {1, 1, 1};
  int dim = 3;
  double inv_dx = 1.0;
};

// Periodic wrap for any shift (stencils reach two or three cells away).
KOKKOS_FORCEINLINE_FUNCTION int wrap_n(int v, int n) {
  v %= n;
  return v < 0 ? v + n : v;
}

// Value of component c at cell (x, y, z) shifted by s along axis a.
template <class Field>
KOKKOS_FORCEINLINE_FUNCTION double at_shift(const Field& f, int c, const GridExt& g, int x, int y,
                                            int z, int a, int s) {
  int p[3] = {x, y, z};
  p[a] = wrap_n(p[a] + s, g.n[a]);
  return f(c, p[0], p[1], p[2]);
}

template <class Flags>
KOKKOS_FORCEINLINE_FUNCTION bool fluid_shift(const Flags& flags, const GridExt& g, int x, int y,
                                             int z, int a, int s) {
  int p[3] = {x, y, z};
  p[a] = wrap_n(p[a] + s, g.n[a]);
  return !is_boundary(flags(p[0], p[1], p[2]));
}

// First derivative of component c along axis a at a fluid cell (unscaled).
template <class Field, class Flags>
KOKKOS_INLINE_FUNCTION double d1(const Field& f, int c, const Flags& flags, const GridExt& g, int x,
                                 int y, int z, int a) {
  if (g.n[a] < 3) return 0.0;  // flat axis (2D z, or too short to difference)
  const bool p1 = fluid_shift(flags, g, x, y, z, a, 1);
  const bool m1 = fluid_shift(flags, g, x, y, z, a, -1);
  const double f0 = f(c, x, y, z);
  if (p1 && m1) return 0.5 * (at_shift(f, c, g, x, y, z, a, 1) - at_shift(f, c, g, x, y, z, a, -1));
  for (int s = 1; s >= -1; s -= 2) {  // one-sided towards the fluid side s
    if (!(s == 1 ? p1 : m1)) continue;
    const double f1 = at_shift(f, c, g, x, y, z, a, s);
    if (fluid_shift(flags, g, x, y, z, a, 2 * s)) {
      const double f2 = at_shift(f, c, g, x, y, z, a, 2 * s);
      return s * 0.5 * (-3.0 * f0 + 4.0 * f1 - f2);
    }
    return s * (f1 - f0);
  }
  return 0.0;
}

// Second derivative of component c along axis a at a fluid cell (unscaled).
template <class Field, class Flags>
KOKKOS_INLINE_FUNCTION double d2(const Field& f, int c, const Flags& flags, const GridExt& g, int x,
                                 int y, int z, int a) {
  if (g.n[a] < 3) return 0.0;
  const bool p1 = fluid_shift(flags, g, x, y, z, a, 1);
  const bool m1 = fluid_shift(flags, g, x, y, z, a, -1);
  const double f0 = f(c, x, y, z);
  if (p1 && m1)
    return at_shift(f, c, g, x, y, z, a, 1) - 2.0 * f0 + at_shift(f, c, g, x, y, z, a, -1);
  for (int s = 1; s >= -1; s -= 2) {
    if (!(s == 1 ? p1 : m1)) continue;
    if (!fluid_shift(flags, g, x, y, z, a, 2 * s)) return 0.0;
    const double f1 = at_shift(f, c, g, x, y, z, a, s);
    const double f2 = at_shift(f, c, g, x, y, z, a, 2 * s);
    if (g.n[a] >= 4 && fluid_shift(flags, g, x, y, z, a, 3 * s)) {
      const double f3 = at_shift(f, c, g, x, y, z, a, 3 * s);
      return 2.0 * f0 - 5.0 * f1 + 4.0 * f2 - f3;
    }
    return f0 - 2.0 * f1 + f2;
  }
  return 0.0;
}

// Velocity-gradient tensor G[i][j] = du_i / dx_j of components c0 .. c0+dim-1
// at a fluid cell (scaled by 1/dx; zero rows/columns beyond dim).
template <class Field, class Flags>
KOKKOS_INLINE_FUNCTION void cell_gradient(const Field& u, int c0, const Flags& flags,
                                          const GridExt& g, int x, int y, int z, double G[3][3]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      G[i][j] = (i < g.dim && j < g.dim) ? d1(u, c0 + i, flags, g, x, y, z, j) * g.inv_dx : 0.0;
}

// ---- operators ----------------------------------------------------------------

// Run body(x, y, z) on every cell of the grid of `out`; non-fluid cells get 0.
template <class Exec, class Out, class Flags, class Body>
void for_fluid_cells(const char* name, const Out& out, const Flags& flags, const Body& body) {
  const int nc = out.extent(0), nx = out.extent(1), ny = out.extent(2), nz = out.extent(3);
  Kokkos::parallel_for(
      name, Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(const int x, const int y, const int z) {
        if (is_boundary(flags(x, y, z))) {
          for (int c = 0; c < nc; ++c) out(c, x, y, z) = 0.0;
          return;
        }
        body(x, y, z);
      });
}

// grad: in (c, ...) -> out (c * dim, ...), out(i * dim + j) = d in_i / dx_j.
template <class Exec, class Field, class Flags>
void gradient(const Field& in, const Flags& flags, const GridExt& g, const Field& out) {
  const int nc = in.extent(0);
  for_fluid_cells<Exec>("lattiflow::gradient", out, flags, KOKKOS_LAMBDA(int x, int y, int z) {
    for (int i = 0; i < nc; ++i)
      for (int j = 0; j < g.dim; ++j)
        out(i * g.dim + j, x, y, z) = d1(in, i, flags, g, x, y, z, j) * g.inv_dx;
  });
}

// div: in (dim, ...) -> out (1, ...).
template <class Exec, class Field, class Flags>
void divergence(const Field& in, const Flags& flags, const GridExt& g, const Field& out) {
  for_fluid_cells<Exec>("lattiflow::divergence", out, flags, KOKKOS_LAMBDA(int x, int y, int z) {
    double s = 0.0;
    for (int j = 0; j < g.dim; ++j) s += d1(in, j, flags, g, x, y, z, j);
    out(0, x, y, z) = s * g.inv_dx;
  });
}

// curl: in (dim, ...) -> out (1, ...) in 2D (omega_z), (3, ...) in 3D.
template <class Exec, class Field, class Flags>
void curl(const Field& in, const Flags& flags, const GridExt& g, const Field& out) {
  for_fluid_cells<Exec>("lattiflow::curl", out, flags, KOKKOS_LAMBDA(int x, int y, int z) {
    const auto d = [&](int i, int j) { return d1(in, i, flags, g, x, y, z, j) * g.inv_dx; };
    if (g.dim == 2) {
      out(0, x, y, z) = d(1, 0) - d(0, 1);
    } else {
      out(0, x, y, z) = d(2, 1) - d(1, 2);
      out(1, x, y, z) = d(0, 2) - d(2, 0);
      out(2, x, y, z) = d(1, 0) - d(0, 1);
    }
  });
}

// laplacian: in (c, ...) -> out (c, ...).
template <class Exec, class Field, class Flags>
void laplacian(const Field& in, const Flags& flags, const GridExt& g, const Field& out) {
  const int nc = in.extent(0);
  const double s2 = g.inv_dx * g.inv_dx;
  for_fluid_cells<Exec>("lattiflow::laplacian", out, flags, KOKKOS_LAMBDA(int x, int y, int z) {
    for (int c = 0; c < nc; ++c) {
      double s = 0.0;
      for (int a = 0; a < g.dim; ++a) s += d2(in, c, flags, g, x, y, z, a);
      out(c, x, y, z) = s * s2;
    }
  });
}

// ---- quantities from the velocity gradient --------------------------------------
// Pointwise functions of G = grad u (3x3, zero-padded in 2D).

KOKKOS_INLINE_FUNCTION void strain_and_spin(const double G[3][3], double Sm[3][3], double W[3][3]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Sm[i][j] = 0.5 * (G[i][j] + G[j][i]);
      W[i][j] = 0.5 * (G[i][j] - G[j][i]);
    }
}

KOKKOS_INLINE_FUNCTION double frob2(const double A[3][3]) {
  double s = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) s += A[i][j] * A[i][j];
  return s;
}

KOKKOS_INLINE_FUNCTION void vorticity_of(const double G[3][3], double w[3]) {
  w[0] = G[2][1] - G[1][2];
  w[1] = G[0][2] - G[2][0];
  w[2] = G[1][0] - G[0][1];
}

// Eigenvalues of a symmetric 3x3 matrix, ascending (trigonometric method,
// Smith 1961).
KOKKOS_INLINE_FUNCTION void symmetric_eigenvalues(const double A[3][3], double e[3]) {
  const double p1 = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
  const double q = (A[0][0] + A[1][1] + A[2][2]) / 3.0;
  const double p2 = (A[0][0] - q) * (A[0][0] - q) + (A[1][1] - q) * (A[1][1] - q) +
                    (A[2][2] - q) * (A[2][2] - q) + 2.0 * p1;
  if (!(p2 > 0.0)) {
    e[0] = e[1] = e[2] = q;
    return;
  }
  const double p = Kokkos::sqrt(p2 / 6.0);
  double B[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) B[i][j] = (A[i][j] - (i == j ? q : 0.0)) / p;
  double r = 0.5 * (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) -
                    B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0]) +
                    B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]));
  r = r < -1.0 ? -1.0 : (r > 1.0 ? 1.0 : r);
  const double phi = Kokkos::acos(r) / 3.0;
  const double hi = q + 2.0 * p * Kokkos::cos(phi);
  const double lo = q + 2.0 * p * Kokkos::cos(phi + 2.0943951023931957);  // + 2 pi / 3
  e[0] = lo;
  e[2] = hi;
  e[1] = 3.0 * q - hi - lo;
}

// Eigen-structure of G used by Liutex and the Delta criterion. Characteristic
// polynomial l^3 + P l^2 + Q l + R = 0 with P = -tr G, Q = (P^2 - tr G^2) / 2,
// R = -det G; l = t - P/3 gives t^3 + p t + q = 0 with discriminant
//   D = (q/2)^2 + (p/3)^3   (> 0: one real eigenvalue and a complex pair).
// D equals (Q/3)^3 + (R/2)^2 for tr G = 0 (Chong, Perry & Cantwell 1990).
// For D > 0 (Cardano, written without cancellation): real eigenvalue lr,
// imaginary part lci > 0 of the pair.
struct Eigen3 {
  double D = 0.0, lr = 0.0, lci = 0.0;
  bool complex = false;
};

KOKKOS_INLINE_FUNCTION Eigen3 eigen_structure(const double G[3][3]) {
  Eigen3 e;
  const double tr = G[0][0] + G[1][1] + G[2][2];
  double tr2 = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k) tr2 += G[i][k] * G[k][i];
  const double det = G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1]) -
                     G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0]) +
                     G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0]);
  const double P = -tr, Q = 0.5 * (P * P - tr2), R = -det;
  const double p = Q - P * P / 3.0;
  const double q = 2.0 * P * P * P / 27.0 - P * Q / 3.0 + R;
  e.D = 0.25 * q * q + p * p * p / 27.0;
  if (!(e.D > 0.0)) return e;
  const double s = -0.5 * q;
  const double A = Kokkos::cbrt(s + (s >= 0.0 ? 1.0 : -1.0) * Kokkos::sqrt(e.D));
  const double B = A != 0.0 ? -p / (3.0 * A) : 0.0;
  e.lr = A + B - P / 3.0;
  e.lci = 0.8660254037844386 * Kokkos::fabs(A - B);  // sqrt(3) / 2
  e.complex = e.lci > 0.0;
  return e;
}

// Unit real eigenvector r of G for eigenvalue lr: the largest cross product of
// two rows of G - lr I (each is orthogonal to both rows, so in the null space).
KOKKOS_INLINE_FUNCTION void real_eigenvector(const double G[3][3], double lr, double r[3]) {
  double M[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) M[i][j] = G[i][j] - (i == j ? lr : 0.0);
  double best = -1.0;
  r[0] = r[1] = 0.0;
  r[2] = 1.0;
  const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (const auto& pr : pairs) {
    const double* a = M[pr[0]];
    const double* b = M[pr[1]];
    const double c[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                         a[0] * b[1] - a[1] * b[0]};
    const double n2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
    if (n2 > best) {
      best = n2;
      for (int k = 0; k < 3; ++k) r[k] = c[k];
    }
  }
  const double n = Kokkos::sqrt(best);
  if (n > 0.0)
    for (int k = 0; k < 3; ++k) r[k] /= n;
}

// Liutex (Rortex), Liu et al. (2018); explicit form of Wang et al. (2019):
//   R = w.r - sqrt((w.r)^2 - 4 lci^2),  r = real eigenvector of G, w.r > 0,
// R = 0 (and r = 0) when all eigenvalues are real. In 2D r = e_z and the sign
// of R is that of w_z. Returns w.r in wr (0 if no Liutex), R in R, r in r.
KOKKOS_INLINE_FUNCTION void liutex_of(const double G[3][3], int dim, double& R, double r[3],
                                      double& wr, double& lci) {
  double w[3];
  vorticity_of(G, w);
  R = wr = lci = 0.0;
  r[0] = r[1] = r[2] = 0.0;
  if (dim == 2) {
    // eigenvalues of the 2x2 block: complex iff (a - d)^2 + 4 b c < 0
    const double a = G[0][0], b = G[0][1], c = G[1][0], d = G[1][1];
    const double disc = (a - d) * (a - d) + 4.0 * b * c;
    if (!(disc < 0.0)) return;
    lci = 0.5 * Kokkos::sqrt(-disc);
    const double sg = w[2] >= 0.0 ? 1.0 : -1.0;
    r[2] = sg;
    wr = sg * w[2];
  } else {
    const Eigen3 e = eigen_structure(G);
    if (!e.complex) return;
    lci = e.lci;
    real_eigenvector(G, e.lr, r);
    wr = w[0] * r[0] + w[1] * r[1] + w[2] * r[2];
    if (wr < 0.0) {
      wr = -wr;
      for (int k = 0; k < 3; ++k) r[k] = -r[k];
    }
  }
  const double rad = wr * wr - 4.0 * lci * lci;
  R = wr - Kokkos::sqrt(rad > 0.0 ? rad : 0.0);
}

// Pointwise quantity `kind` of G into out[0 .. comps-1]. nu: viscosity.
enum class GradQuantity {
  StrainRate,    // S_ij (dim*dim)
  Dissipation,   // 2 nu S:S
  Q,             // (|W|^2 - |S|^2) / 2
  Lambda2,       // middle eigenvalue of S^2 + W^2 (3D)
  Liutex,        // R r (3D: 3 components), R in 2D (1)
  LiutexMag,     // R
  OmegaParts,    // |S|^2, |W|^2 (2 components, finished by omega_ratio)
  LiutexOmegaParts,  // beta^2, alpha^2 (2 components)
  Delta,         // discriminant D of the characteristic cubic (2D: G with a zero 3rd row/col)
  GradSquared,   // du_i/dx_j du_i/dx_j
};

KOKKOS_INLINE_FUNCTION int grad_quantity_components(GradQuantity k, int dim) {
  switch (k) {
    case GradQuantity::StrainRate: return dim * dim;
    case GradQuantity::Liutex: return dim == 3 ? 3 : 1;
    case GradQuantity::OmegaParts:
    case GradQuantity::LiutexOmegaParts: return 2;
    default: return 1;
  }
}

KOKKOS_INLINE_FUNCTION void grad_quantity(GradQuantity k, const double G[3][3], int dim, double nu,
                                          double* out) {
  double Sm[3][3], W[3][3];
  strain_and_spin(G, Sm, W);
  switch (k) {
    case GradQuantity::StrainRate:
      for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j) out[i * dim + j] = Sm[i][j];
      return;
    case GradQuantity::Dissipation: out[0] = 2.0 * nu * frob2(Sm); return;
    case GradQuantity::Q: out[0] = 0.5 * (frob2(W) - frob2(Sm)); return;
    case GradQuantity::Lambda2: {
      double M[3][3];
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double s = 0.0;
          for (int l = 0; l < 3; ++l) s += Sm[i][l] * Sm[l][j] + W[i][l] * W[l][j];
          M[i][j] = s;
        }
      double e[3];
      symmetric_eigenvalues(M, e);
      out[0] = e[1];
      return;
    }
    case GradQuantity::Liutex:
    case GradQuantity::LiutexMag:
    case GradQuantity::LiutexOmegaParts: {
      double R, r[3], wr, lci;
      liutex_of(G, dim, R, r, wr, lci);
      if (k == GradQuantity::LiutexMag) {
        out[0] = R;
      } else if (k == GradQuantity::Liutex) {
        if (dim == 3)
          for (int c = 0; c < 3; ++c) out[c] = R * r[c];
        else
          out[0] = R * r[2];
      } else {  // beta = (w.r) / 2, alpha = sqrt((w.r)^2 - 4 lci^2) / 2 (0 if no Liutex)
        const double rad = wr * wr - 4.0 * lci * lci;
        out[0] = 0.25 * wr * wr;
        out[1] = 0.25 * (rad > 0.0 ? rad : 0.0);
      }
      return;
    }
    case GradQuantity::OmegaParts:
      out[0] = frob2(Sm);
      out[1] = frob2(W);
      return;
    case GradQuantity::Delta:  // 2D: of G with a zero third row and column (same units as 3D)
      out[0] = eigen_structure(G).D;
      return;
    case GradQuantity::GradSquared: out[0] = frob2(G); return;
  }
}

// out (comps, ...) = quantity of grad u, u = (dim, ...).
template <class Exec, class Field, class Flags>
void gradient_quantity(GradQuantity kind, const Field& u, const Flags& flags, const GridExt& g,
                       double nu, const Field& out) {
  const int nc = out.extent(0);
  for_fluid_cells<Exec>("lattiflow::gradient_quantity", out, flags,
                        KOKKOS_LAMBDA(int x, int y, int z) {
                          double G[3][3], v[9];
                          cell_gradient(u, 0, flags, g, x, y, z, G);
                          grad_quantity(kind, G, g.dim, nu, v);
                          for (int c = 0; c < nc; ++c) out(c, x, y, z) = v[c];
                        });
}

// Omega-type ratio from the parts (p0, p1) of OmegaParts / LiutexOmegaParts:
//   Omega   = b / (a + b + eps),  (a, b) = (|S|^2, |W|^2),  eps = 0.001 max(b - a)
//   Omega_R = beta^2 / (beta^2 + alpha^2 + eps),  eps = 0.001 max(beta^2 - alpha^2)
// (Liu et al. 2016; Dong et al. 2018, 2019). `num` selects the numerator
// part. The maxima are over the fluid cells.
template <class Exec, class Field, class Flags>
void omega_ratio(const Field& parts, int num, const Flags& flags, const Field& out) {
  const int nx = parts.extent(1), ny = parts.extent(2), nz = parts.extent(3);
  const int den = 1 - num;
  double mx = 0.0;
  Kokkos::parallel_reduce(
      "lattiflow::omega_eps", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(int x, int y, int z, double& m) {
        if (is_boundary(flags(x, y, z))) return;
        const double v = parts(num, x, y, z) - parts(den, x, y, z);
        if (v > m) m = v;
      },
      Kokkos::Max<double>(mx));
  const double eps = mx > 0.0 ? 1.0e-3 * mx : 1.0e-300;
  for_fluid_cells<Exec>("lattiflow::omega_ratio", out, flags, KOKKOS_LAMBDA(int x, int y, int z) {
    const double a = parts(num, x, y, z), b = parts(den, x, y, z);
    out(0, x, y, z) = a / (a + b + eps);
  });
}

// ---- wall shear stress and stream function ------------------------------------

// Wall shear stress at fluid cells next to a wall (a no-slip wall or a
// velocity boundary; slip walls and outlets give 0) along a grid axis: for each such face with inward normal
// n = -s e_a, the wall-normal derivative extrapolated to the wall (half a cell
// behind the cell centre) from the fluid cells 0, 1, 2 along n,
//   du/dn|wall = (-2 u0 + 3 u1 - u2) / dx   (exact for quadratic u; first
//   order (u1 - u0) / dx with only two fluid cells),
// gives tau_i = rho nu du_i/dn for the tangential components i != a
// (sum over the faces at corners). Other cells: 0. u: (dim, ...), rho: (1, ...).
template <class Exec, class Field, class Flags, class Table>
void wall_shear(const Field& u, const Field& rho, const Flags& flags, const Table& table,
                const GridExt& g, double nu, const Field& out) {
  for_fluid_cells<Exec>("lattiflow::wall_shear", out, flags, KOKKOS_LAMBDA(int x, int y, int z) {
    double t[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < g.dim; ++a) {
      if (g.n[a] < 3) continue;
      for (int s = -1; s <= 1; s += 2) {
        int p[3] = {x, y, z};
        p[a] = wrap_n(p[a] + s, g.n[a]);
        const CellId id = flags(p[0], p[1], p[2]);
        if (!is_boundary(id) || table(id).type != kBcBounceBack) continue;  // walls only
        const int in = -s;  // into the fluid
        if (!fluid_shift(flags, g, x, y, z, a, in)) continue;
        const bool two = fluid_shift(flags, g, x, y, z, a, 2 * in);
        for (int i = 0; i < g.dim; ++i) {
          if (i == a) continue;
          const double u0 = u(i, x, y, z), u1 = at_shift(u, i, g, x, y, z, a, in);
          const double dn = two ? -2.0 * u0 + 3.0 * u1 - at_shift(u, i, g, x, y, z, a, 2 * in)
                                : u1 - u0;
          t[i] += rho(0, x, y, z) * nu * dn * g.inv_dx;
        }
      }
    }
    for (int i = 0; i < g.dim; ++i) out(i, x, y, z) = t[i];
  });
}

// 2D stream function psi (u = dpsi/dy, v = -dpsi/dx), psi(0, 0) = 0, by the
// trapezoidal rule along grid lines, averaged over the two paths
//   (0,0) -> (0,y) -> (x,y)   and   (0,0) -> (x,0) -> (x,y).
// The paths cross boundary cells with the boundary's velocity (0 on a still
// wall, so psi stays constant across it). Exact path independence needs
// div u = 0; with the weakly compressible LBM the two paths differ by O(Ma^2).
// u: (2, nx, ny, 1); out (1, nx, ny, 1); work: (2, nx, ny, 1) scratch.
template <class Exec, class Field>
void stream_function(const Field& u, double dx, const Field& work, const Field& out) {
  const int nx = u.extent(1), ny = u.extent(2);
  // path A: column x = 0 first (serial), then each row in x
  Kokkos::parallel_for(
      "lattiflow::psi_col", Kokkos::RangePolicy<Exec>(0, 1), KOKKOS_LAMBDA(int) {
        work(0, 0, 0, 0) = 0.0;
        for (int y = 1; y < ny; ++y)
          work(0, 0, y, 0) = work(0, 0, y - 1, 0) + 0.5 * dx * (u(0, 0, y - 1, 0) + u(0, 0, y, 0));
        work(1, 0, 0, 0) = 0.0;
        for (int x = 1; x < nx; ++x)
          work(1, x, 0, 0) = work(1, x - 1, 0, 0) - 0.5 * dx * (u(1, x - 1, 0, 0) + u(1, x, 0, 0));
      });
  Kokkos::parallel_for(
      "lattiflow::psi_rows", Kokkos::RangePolicy<Exec>(0, ny), KOKKOS_LAMBDA(int y) {
        for (int x = 1; x < nx; ++x)
          work(0, x, y, 0) = work(0, x - 1, y, 0) - 0.5 * dx * (u(1, x - 1, y, 0) + u(1, x, y, 0));
      });
  Kokkos::parallel_for(
      "lattiflow::psi_cols", Kokkos::RangePolicy<Exec>(0, nx), KOKKOS_LAMBDA(int x) {
        for (int y = 1; y < ny; ++y)
          work(1, x, y, 0) = work(1, x, y - 1, 0) + 0.5 * dx * (u(0, x, y - 1, 0) + u(0, x, y, 0));
      });
  Kokkos::parallel_for(
      "lattiflow::psi_avg", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>({0, 0}, {nx, ny}),
      KOKKOS_LAMBDA(int x, int y) { out(0, x, y, 0) = 0.5 * (work(0, x, y, 0) + work(1, x, y, 0)); });
}

// ---- strain rate from the populations (no finite differences) -----------------
// Chapman-Enskog (Krueger et al. 2017, sec. 4.1 and 6.3): the pre-collision
// non-equilibrium stress with the Guo correction,
//   Pi_ab = sum_i c_ia c_ib (f_i - f_i^eq + F_i / 2) = -2 rho c_s^2 tau S_ab,
// holds for BGK and TRT (the stress moments relax at 1/tau; with LES tau is
// the local Smagorinsky value). MRT relaxes only the traceless part at 1/tau;
// the trace (moment e) relaxes at s_e, so there the trace part of Pi uses
// tau_bulk = 1/s_e (pass tau_bulk > 0; 0 = same as tau). The stored populations
// are post-collision, where the relation degenerates at tau = 1, so each cell
// first pulls its pre-collision populations of the next step (streaming and
// boundaries, exactly as the time step does). out: (dim * dim, x, y, z).
// bc_u: inlet profile velocities (x, y, z, a), or empty.
template <class S, class Exec, class FView, class FlagView, class TableView, class ForcingT,
          class LinkIdx, class LinkQ, class Out>
void strain_rate_moments(const FView& f, const FlagView& flags, const TableView& table,
                         const ForcingT& forcing, const LinkIdx& link_row, const LinkQ& link_q,
                         double tau, double smag_cs2, const Out& out, double tau_bulk = 0.0,
                         const FView& bc_u = {}, bool first_order = false) {
  using Real = typename FView::non_const_value_type;
  using Layout = typename FView::array_layout;
  const int nx = f.extent(0), ny = f.extent(1), nz = f.extent(2);
  constexpr int D = S::dim;
  Kokkos::parallel_for(
      "lattiflow::strain_rate_moments",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const CellId own = flags(x, y, z);
        if (is_boundary(own)) {
          for (int c = 0; c < D * D; ++c) out(c, x, y, z) = 0.0;
          return;
        }
        const auto up = [&](int i, int& xs, int& ys, int& zs) {
          xs = wrap(x - S::cx(i), nx);
          ys = wrap(y - S::cy(i), ny);
          zs = 0;
          if constexpr (S::dim == 3) zs = wrap(z - S::cz(i), nz);
        };
        const int row = link_row.data() != nullptr ? link_row(x, y, z) : -1;
        const auto links = make_link_fns(
            [&](int k) { return row >= 0 ? double(link_q(row, k)) : -1.0; },
            [&](int k) {
              int xs, ys, zs;
              up(k, xs, ys, zs);
              return double(f(xs, ys, zs, k));
            },
            [&](int k) {
              int xs, ys, zs;
              up(k, xs, ys, zs);
              return !is_boundary(flags(xs, ys, zs));
            });
        Real fi[S::Q];
        const auto id = [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return flags(xs, ys, zs);
        };
        const auto pop = [&](int k, int j) {
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return Real(f(xs, ys, zs, j));
        };
        const auto own_f = [&](int i) { return Real(f(x, y, z, i)); };
        const auto given = [&](int i, Real* F) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          forcing.given(xs, ys, zs, F, [&](int s) { return Real(forcing.c[s](xs, ys, zs)); });
        };
        pull_cell<S, Real, true>(
            table, id, [&](int i) { return pop(i, i); }, own_f, fi, links, NoGhost{},
            make_bc_extra<Real, true>(
                pop,
                [&](int i, Real* u) {
                  int xs, ys, zs;
                  up(i, xs, ys, zs);
                  for (int a = 0; a < 3; ++a) u[a] = a < D ? Real(bc_u(xs, ys, zs, a)) : Real(0);
                },
                [&](Real* g) {
                  if (!at_porous_surface<S>(id, own)) return;
                  const Real nu3 = Real(tau) - Real(0.5);
                  porous_surface<S, Real>(
                      id, own,
                      [&](int i) {
                        Real G[3];
                        given(i, G);
                        return porous_side<S, Real>(table, id(i), nu3, Real(1), G, [&](int j) { return pop(i, j); });
                      },
                      [&](int i) { return pop(i, i) + own_f(S::opp(i)); }, nu3, g);
                },
                Real(tau) - Real(0.5), Real(1)));
        Real rho, jx, jy, jz, ux, uy, uz, fx, fy, fz;
        forcing.at(x, y, z, fx, fy, fz);
        const Real sig = forcing.template sigma<Real>(x, y, z);  // sponge layer
        Real ut[3], w[6];
        forcing.target(x, y, z, ut);
        forcing.matrix(x, y, z, w);
        density_momentum<S>(fi, rho, jx, jy, jz);
        Real inv_eps = 1;
        if (own >= kFirstPorousId) {
          const BcEntry<Real> e = table(own);
          const Real nu = (Real(tau) - Real(0.5)) / Real(3);
          const Real j[3] = {jx, jy, jz};
          Real Fb[3] = {fx, fy, fz}, nuk = nu * e.inv_k;
          if (sig > Real(0)) sponge_porous(sig, ut, rho, e.porosity, Fb, nuk);
          Real u[3], F[3];
          porous_flow(rho, j, Fb, e.porosity, nuk, e.fe, u, F);
          ux = u[0], uy = u[1], uz = u[2];
          fx = F[0], fy = F[1], fz = F[2];
          inv_eps = Real(1) / e.porosity;
        } else {
          if (sig > Real(0)) sponge_force(sig, w, ut, rho, jx, jy, jz, fx, fy, fz);
          velocity(rho, jx, jy, jz, fx, fy, fz, ux, uy, uz);
        }
        Real eq[S::Q], F[S::Q];
        const Real part = Real(first_order ? 0 : 1) * inv_eps;  // as in CollisionModel
        double P[3][3] = {};
        for (int i = 0; i < S::Q; ++i) {
          eq[i] = feq<S>(i, rho, ux, uy, uz, inv_eps);
          F[i] = guo_force<S>(i, ux, uy, uz, fx, fy, fz, part);
          const double d = double(fi[i]) - double(eq[i]) + 0.5 * double(F[i]);
          const double c[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
          for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) P[a][b] += c[a] * c[b] * d;
        }
        double t = tau;
        if (smag_cs2 > 0.0)
          t = 1.0 / double(smagorinsky_omega<S>(fi, eq, F, Real(1.0 / tau), rho, Real(smag_cs2)));
        const double k = -1.0 / (2.0 * double(rho) * (1.0 / 3.0) * t);
        if (tau_bulk > 0.0) {  // MRT: the trace relaxes at 1 / tau_bulk (moment e)
          const double kb = -1.0 / (2.0 * double(rho) * (1.0 / 3.0) * tau_bulk);
          double tr = 0.0;
          for (int a = 0; a < D; ++a) tr += P[a][a] / D;
          for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b)
              out(a * D + b, x, y, z) = k * (P[a][b] - (a == b ? tr : 0.0)) + (a == b ? kb * tr : 0.0);
          return;
        }
        for (int a = 0; a < D; ++a)
          for (int b = 0; b < D; ++b) out(a * D + b, x, y, z) = k * P[a][b];
      });
}

}  // namespace lattiflow::detail
