// Views of a finite-volume scalar on cells r = 2 or 4 times finer than those of the flow (solver_fine_scalar.hpp).
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace lattiflow::detail {

// A field of the coarse cells, read with the indices of the fine ones.
template <class View>
struct CoarseOf {
  View v;
  int lg = 0;  // log2(r)
  KOKKOS_FORCEINLINE_FUNCTION auto data() const { return v.data(); }
  KOKKOS_FORCEINLINE_FUNCTION typename View::const_value_type& operator()(int x, int y, int z) const {
    return v(x >> lg, y >> lg, z >> lg);
  }
};

// The fine cells of a coarse cell (x, y, z); without data: no such scalar.
template <int D, class View>
struct FineCells {
  using Value = typename View::non_const_value_type;
  View v;
  int r = 1;
  KOKKOS_FORCEINLINE_FUNCTION bool on() const { return v.data() != nullptr; }
  // f(place in the coarse cell, value) for the fine cells with lo <= place < hi on every axis
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION void each_at(int x, int y, int z, const int (&lo)[3], const int (&hi)[3], const F& f) const {
    int k[3];
    for (k[0] = lo[0]; k[0] < hi[0]; ++k[0])
      for (k[1] = lo[1]; k[1] < hi[1]; ++k[1])
        for (k[2] = lo[2]; k[2] < hi[2]; ++k[2]) f(k, v(r * x + k[0], r * y + k[1], D == 3 ? r * z + k[2] : z));
  }
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION void each_at(int x, int y, int z, const F& f) const {
    const int lo[3] = {0, 0, 0}, hi[3] = {r, r, D == 3 ? r : 1};
    each_at(x, y, z, lo, hi, f);
  }
  template <class F>  // f(value)
  KOKKOS_FORCEINLINE_FUNCTION void each(int x, int y, int z, const F& f) const {
    each_at(x, y, z, [&](const int(&)[3], Value& c) { f(c); });
  }
  // those at the side of the neighbour at the offset o, along one axis
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION void side(int x, int y, int z, const int (&o)[3], const F& f) const {
    int lo[3] = {0, 0, 0}, hi[3] = {r, r, D == 3 ? r : 1};
    for (int a = 0; a < D; ++a) {
      if (o[a] > 0) lo[a] = r - 1;
      if (o[a] < 0) hi[a] = 1;
    }
    each_at(x, y, z, lo, hi, [&](const int(&)[3], Value& c) { f(c); });
  }
  KOKKOS_FORCEINLINE_FUNCTION double mean(int x, int y, int z) const {
    double sum = 0;
    int n = 0;
    each(x, y, z, [&](const Value& c) { sum += double(c), ++n; });
    return sum / n;
  }
  KOKKOS_FORCEINLINE_FUNCTION double side_mean(int x, int y, int z, const int (&o)[3]) const {
    double sum = 0;
    int n = 0;
    side(x, y, z, o, [&](const Value& c) { sum += double(c), ++n; });
    return sum / n;
  }
};

// The weights of split_mass().
template <class View>
void split_weights(int dim, int r, View& along, View& inverse) {
  using Value = typename View::non_const_value_type;
  const int rz = dim == 3 ? r : 1, n = r * r * rz;
  // Parts of a line of a face (part l; place `at` of the cell among the three) from the parabola with the means
  // of three cells: its integral over [l/r, (l+1)/r] of the cell.
  along = View("lattiflow::fine_along", 3, r, 3);
  inverse = View("lattiflow::fine_inverse", n, n, 1);
  auto w = Kokkos::create_mirror_view(along);
  for (int at = 0; at < 3; ++at)
    for (int l = 0; l < r; ++l) {
      const auto primitive = [&](double t) {  // integral from 0 of the weights of the three; middle cell: 0 to 1
        const double t2 = t * t, t3 = t2 * t;
        return std::array<double, 3>{t / 3 - t2 / 2 + t3 / 6, 5 * t / 6 + t2 / 2 - t3 / 3, -t / 6 + t3 / 6};
      };
      const auto lo = primitive(at - 1 + double(l) / r), hi = primitive(at - 1 + double(l + 1) / r);
      for (int k = 0; k < 3; ++k) w(at, l, k) = Value(hi[k] - lo[k]);
    }
  Kokkos::deep_copy(along, w);
  // Inverse of the 5- or 7-point operator without flux through the sides, minus 1/n in every element: Gauss-Jordan.
  std::vector<double> a(n * n, -1.0 / n), b(n * n, 0.0);
  const auto apart = [&](int p, int q) {
    return std::abs(p / (r * rz) - q / (r * rz)) + std::abs(p / rz % r - q / rz % r) + std::abs(p % rz - q % rz);
  };
  for (int p = 0; p < n; ++p) {
    b[p * n + p] = 1.0;
    for (int q = 0; q < n; ++q)
      if (apart(p, q) == 1) a[p * n + q] += 1.0, a[p * n + p] -= 1.0;
  }
  for (int p = 0; p < n; ++p) {  // the matrix is negative definite: no pivoting
    const double d = a[p * n + p];
    for (int q = 0; q < n; ++q) a[p * n + q] /= d, b[p * n + q] /= d;
    for (int i = 0; i < n; ++i) {
      if (i == p) continue;
      const double m = a[i * n + p];
      for (int q = 0; q < n; ++q) a[i * n + q] -= m * a[p * n + q], b[i * n + q] -= m * b[p * n + q];
    }
  }
  auto inv = Kokkos::create_mirror_view(inverse);
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q) inv(p, q, 0) = Value(b[p * n + q]);
  Kokkos::deep_copy(inverse, inv);
}

// The mass through the faces of a cell of the flow shared out to the faces of its R^D parts (the rules:
// uniform/solver_fine_scalar.hpp). A face of the cell: on axis a, the lower (up = 0) or the upper one,
// moved by i cells along the next axis and j along the one after it.
//   is_open(a, up, i, j) .... fluid on both sides
//   value_at(a, up, i, j) ... its mass
//   put(a, k, f) ............ mass f per volume of a part through the lower face of the part k on axis a;
//                             k[a] = R: the upper face of the cell
// Returns the largest CFL number of a part.
template <int D, int R, class Weights, class Open, class Mass, class Put>
KOKKOS_INLINE_FUNCTION double split_mass(const Weights& along, const Weights& inverse, const Open& is_open,
                                         const Mass& value_at, const Put& put) {
  using Real = typename Weights::non_const_value_type;
  constexpr int R3 = D == 3 ? R : 1, N = R * R * R3, M = R * R3;  // M: parts of a face
  // The parts of a face of the cell on axis a: part l along the next axis b, m along the one after it (3D).
  // From the means of the faces beside it, the product of a parabola along b and one along c; where a face at
  // a corner is closed, their sum without the mixed terms.
  const auto parts = [&](int a, int up, Real* out) {
    const auto open = [&](int i, int j) { return is_open(a, up, i, j); };
    const auto value = [&](int i, int j) { return Real(value_at(a, up, i, j)); };
    const auto place = [&](const auto& fluid) {  // of the face among its three; 3: equal parts
      if (!fluid(0)) return 3;
      if (!fluid(-1)) return fluid(1) && fluid(2) ? 0 : 3;
      if (!fluid(1)) return fluid(-2) ? 2 : 3;
      return 1;
    };
    const int ab = place([&](int o) { return open(o, 0); });
    const int ac = D == 3 ? place([&](int o) { return open(0, o); }) : 3;
    const auto wb = [&](int l, int k) { return ab == 3 ? (k == 0 ? Real(1) / R : Real(0)) : Real(along(ab, l, k)); };
    const auto wc = [&](int m, int k) { return ac == 3 ? (k == 0 ? Real(1) / R3 : Real(0)) : Real(along(ac, m, k)); };
    const int ob = ab == 3 ? 0 : -ab, oc = ac == 3 ? 0 : -ac;  // offset of the first of the three
    if constexpr (D == 2) {
      Real v[3];
      for (int k = 0; k < 3; ++k) v[k] = ab == 3 && k > 0 ? Real(0) : value(ob + k, 0);
      for (int l = 0; l < R; ++l) out[l] = wb(l, 0) * v[0] + wb(l, 1) * v[1] + wb(l, 2) * v[2];
    } else {
      bool all = ab != 3 && ac != 3;
      for (int i = 0; all && i < 3; ++i)
        for (int j = 0; all && j < 3; ++j) all = open(ob + i, oc + j);
      if (all) {
        Real v[3][3];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) v[i][j] = value(ob + i, oc + j);
        for (int l = 0; l < R; ++l)
          for (int m = 0; m < R3; ++m) {
            Real sum = 0;
            for (int i = 0; i < 3; ++i)
              sum += wb(l, i) * (wc(m, 0) * v[i][0] + wc(m, 1) * v[i][1] + wc(m, 2) * v[i][2]);
            out[l * R3 + m] = sum;
          }
      } else {
        Real vb[3], vc[3];
        for (int k = 0; k < 3; ++k) {
          vb[k] = ab == 3 && k > 0 ? Real(0) : value(ob + k, 0);
          vc[k] = ac == 3 && k > 0 ? Real(0) : value(0, oc + k);
        }
        const Real mid = value(0, 0);
        for (int l = 0; l < R; ++l)
          for (int m = 0; m < R3; ++m)
            out[l * R3 + m] = (wb(l, 0) * vb[0] + wb(l, 1) * vb[1] + wb(l, 2) * vb[2]) / R3 +
                              (wc(m, 0) * vc[0] + wc(m, 1) * vc[1] + wc(m, 2) * vc[2]) / R - mid / M;
      }
    }
  };
  Real lo[3][M], hi[3][M], phi[N], res[N];
  Real mean = 0;
  for (int a = 0; a < D; ++a) {
    parts(a, 0, lo[a]);
    parts(a, 1, hi[a]);
    for (int l = 0; l < M; ++l) mean += (hi[a][l] - lo[a][l]) / N;
  }
  // place of the fine cell k in the lists: cells, and parts of the faces of axis a
  const auto cell = [&](const int(&k)[3]) { return (k[0] * R + k[1]) * R3 + k[2]; };
  const auto part = [&](int a, const int(&k)[3]) {
    return a == 0 ? k[1] * R3 + k[2] : a == 1 ? k[0] * R3 + k[2] : k[0] * R + k[1];
  };
  double most = 0;
  int k[3];
  for (k[0] = 0; k[0] < R; ++k[0])
    for (k[1] = 0; k[1] < R; ++k[1])
      for (k[2] = 0; k[2] < R3; ++k[2]) {
        Real d = -mean;
        for (int a = 0; a < D; ++a) d += (hi[a][part(a, k)] - lo[a][part(a, k)]) / R;
        res[cell(k)] = d;
      }
  for (int p = 0; p < N; ++p) {
    phi[p] = 0;
    for (int q = 0; q < N; ++q) phi[p] += inverse(p, q, 0) * res[q];
  }
  // through the lower face of the fine cell k on axis a; k[a] = R: the upper face of the coarse cell
  const auto through = [&](int a, const int(&c)[3]) {
    const Real t = Real(c[a]) / R, f = (1 - t) * lo[a][part(a, c)] + t * hi[a][part(a, c)];
    if (c[a] == 0 || c[a] == R) return f;
    int below[3] = {c[0], c[1], c[2]};
    --below[a];
    return f - (phi[cell(c)] - phi[cell(below)]);
  };
  for (k[0] = 0; k[0] < R; ++k[0])
    for (k[1] = 0; k[1] < R; ++k[1])
      for (k[2] = 0; k[2] < R3; ++k[2]) {
        double cfl = 0;
        for (int a = 0; a < D; ++a) {
          int up[3] = {k[0], k[1], k[2]};
          ++up[a];
          const Real f = through(a, k) * N, beyond = through(a, up) * N;
          put(a, k, f);
          if (up[a] == R) put(a, up, beyond);
          cfl += 0.5 * Kokkos::fabs(double(f + beyond));
        }
        most = cfl > most ? cfl : most;
      }
  return most;
}

// A block of B^D cells of the flow cut into cells r times finer, which are kept in r^D blocks of B^D cells.
template <int D, int B>
struct CutBlock {
  int r = 1;
  KOKKOS_FORCEINLINE_FUNCTION int parts() const { return D == 3 ? r * r * r : r * r; }
  // The part of block b that holds the fine cell f (0 <= f < r B); f: then its place in this part.
  KOKKOS_FORCEINLINE_FUNCTION int part_of(int b, int (&f)[3]) const {
    int n = 0;
    for (int a = D - 1; a >= 0; --a) {
      n = n * r + f[a] / B;
      f[a] %= B;
    }
    return b * parts() + n;
  }
  // The cell of the flow that holds the cell x (from -r on) of part k; returns its block.
  KOKKOS_FORCEINLINE_FUNCTION int cell_of(int k, const int (&x)[3], int (&c)[3]) const {
    int n = k % parts();
    for (int a = 0; a < 3; ++a) {
      c[a] = a < D ? (n % r * B + x[a] + r) / r - 1 : 0;
      n /= r;
    }
    return k / parts();
  }
  // f(part, place in it) for the finer cells of the cell (x, y, z) of block b
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION void each(int x, int y, int z, int b, const F& f) const {
    for (int k = 0; k < parts(); ++k) {
      int c[3] = {r * x + k % r, r * y + k / r % r, D == 3 ? r * z + k / (r * r) : 0};
      const int part = part_of(b, c);
      f(part, c);
    }
  }
};

}  // namespace lattiflow::detail
