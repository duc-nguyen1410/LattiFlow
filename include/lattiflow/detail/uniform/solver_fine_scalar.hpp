// TRIAL (plan 0.6.0, B5): a finite-volume scalar on cells r = 2 or 4 times finer in each direction than
// those of the flow. Internal switch, no public name: the environment variable LF_TRIAL_FINE_SCALAR=2|4
// puts the finite-volume scalars on the finer cells. D2Q9, Weno5, walls at rest.
//
// The window of m flow steps gives the mass J through the faces of the coarse cells and the densities
// rho_0, rho_1 (solver_fv_scalars.hpp). The fine cells take the density of their coarse cell. fine_split()
// shares J out to the fine faces so that
//   1. the r fine faces on a coarse face carry J together: the grids move the same mass;
//   2. div j is the same in the r x r fine cells of a coarse one: a constant scalar stays constant.
// Along a coarse face: a parabola through the means of three faces (one-sided beside a wall). Across the
// cell: linear between its two faces, then j - grad phi with lap phi = div j - mean in the r x r cells.
// ScalarStage (weno_scalar.hpp) then runs unchanged on the fine cells, with j r^2 as the mass flux per
// volume and D r^2, in as many parts of the window as the CFL number and the diffusion need.
// The scalar on the coarse cells, for the buoyancy and the output, is the mean of the fine ones.
#pragma once

#include <array>
#include <cstdlib>

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

// A field of the coarse cells, read with the indices of the fine ones.
template <class View>
struct CoarseOf {
  View v;
  int lg = 0;  // log2(r)
  KOKKOS_FORCEINLINE_FUNCTION typename View::const_value_type& operator()(int x, int y, int z) const {
    return v(x >> lg, y >> lg, z);
  }
};

// WenoFaces for a part of a window.
struct FineWenoFaces : WenoFaces {
  static constexpr bool parts = true;
  static constexpr const char* label = "lattiflow::fine_weno_stage";
};

inline int fine_ratio_wanted() {
  const char* e = std::getenv("LF_TRIAL_FINE_SCALAR");
  const int r = e ? std::atoi(e) : 1;
  if (r != 1 && r != 2 && r != 4) throw std::invalid_argument("LF_TRIAL_FINE_SCALAR: 1, 2 or 4");
  return r;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_setup(ScalarField& sc) {
  const int r = fine_ratio_wanted();
  if (r == 1) return;
  if (S::dim != 2 || sc.scheme != ScalarScheme::Weno5 || sc.prandtl > 0.0)
    throw std::logic_error("LF_TRIAL_FINE_SCALAR: D2Q9 and ScalarScheme::Weno5 without an eddy diffusivity only");
  const int nx = r * cfg_.nx, ny = r * cfg_.ny;
  sc.fine = CView("lattiflow::fine_c", nx, ny, 1);
  sc.fine_to = CView("lattiflow::fine_to", nx, ny, 1);
  if (fine_.r > 1) return;
  fine_.r = r;
  fine_.c2 = CView("lattiflow::fine_c2", nx, ny, 1);
  fine_.js = FView("lattiflow::fine_js", nx, ny, 1, 2);
  // Parts of a face (part l, neighbour k = -1, 0, 1; `shift` cells to the side beside a wall) from the
  // parabola with the means a, b, c at -1, 0, 1: its integral over [l/r, (l+1)/r] of cell `at`.
  fine_.along = WeightView("lattiflow::fine_along", 3, r, 3);
  fine_.inverse = WeightView("lattiflow::fine_inverse", r * r, r * r, 1);
  auto w = Kokkos::create_mirror_view(fine_.along);
  for (int at = 0; at < 3; ++at)
    for (int l = 0; l < r; ++l) {
      const auto primitive = [&](double t) {  // integral from 0 of the weights of a, b, c; cell b: 0 to 1
        const double t2 = t * t, t3 = t2 * t;
        return std::array<double, 3>{t / 3 - t2 / 2 + t3 / 6, 5 * t / 6 + t2 / 2 - t3 / 3, -t / 6 + t3 / 6};
      };
      const auto lo = primitive(at - 1 + double(l) / r), hi = primitive(at - 1 + double(l + 1) / r);
      for (int k = 0; k < 3; ++k) w(at, l, k) = Real(hi[k] - lo[k]);
    }
  Kokkos::deep_copy(fine_.along, w);
  // Inverse of the 5-point operator without flux through the sides, minus 1/n in every element: Gauss-Jordan.
  const int n = r * r;
  std::vector<double> a(n * n, -1.0 / n), b(n * n, 0.0);
  for (int p = 0; p < n; ++p) {
    b[p * n + p] = 1.0;
    for (int q = 0; q < n; ++q)
      if (std::abs(p / r - q / r) + std::abs(p % r - q % r) == 1) a[p * n + q] += 1.0, a[p * n + p] -= 1.0;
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
  auto inv = Kokkos::create_mirror_view(fine_.inverse);
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q) inv(p, q, 0) = Real(b[p * n + q]);
  Kokkos::deep_copy(fine_.inverse, inv);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_fill(const ScalarField& sc) {
  if (!sc.fine.data()) return;
  const CView fine = sc.fine, c = sc.c;
  const int lg = fine_.r / 2;
  Kokkos::parallel_for(
      "lattiflow::fine_fill", fine_cells(),
      KOKKOS_LAMBDA(int x, int y, int z) { fine(x, y, z) = c(x >> lg, y >> lg, z); });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_mean(const CView& fine, const CView& c) {
  const int r = fine_.r;
  Kokkos::parallel_for(
      "lattiflow::fine_mean", fv_cells(), KOKKOS_LAMBDA(int x, int y, int z) {
        double sum = 0;
        for (int k = 0; k < r; ++k)
          for (int l = 0; l < r; ++l) sum += double(fine(r * x + k, r * y + l, z));
        c(x, y, z) = Real(sum / (r * r));
      });
}

// Returns the largest CFL number of a fine cell over the window.
template <class S, class Exec, class Real>
template <int R>
double KokkosSolver<S, Exec, Real>::fine_split() {
  const FView J = fv_js_, js = fine_.js;
  const FlagView flags = flags_;
  const WeightView along = fine_.along, inverse = fine_.inverse;
  const int nx = cfg_.nx, ny = cfg_.ny;
  const bool walls = has_boundaries_;
  double most = 0;
  Kokkos::parallel_reduce(
      "lattiflow::fine_split", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, 1, x, y, z);
        // the R parts of the lower face of cell (i, j) on axis a
        const auto parts = [&](int a, int i, int j, Real* out) {
          const auto open = [&](int o) {  // the face o cells along: fluid on both sides
            const int p = a == 0 ? i : wrap(i + o, nx), q = a == 0 ? wrap(j + o, ny) : j;
            return !walls || !(is_boundary(flags(p, q, 0)) ||
                               is_boundary(flags(a == 0 ? wrap(p - 1, nx) : p, a == 0 ? q : wrap(q - 1, ny), 0)));
          };
          const auto value = [&](int o) {
            return Real(J(a == 0 ? i : wrap(i + o, nx), a == 0 ? wrap(j + o, ny) : j, 0, a));
          };
          int at = 1;  // place of the face in its stencil of three; 3: no neighbours, equal parts
          if (!open(0)) at = 3;
          else if (!open(-1)) at = open(1) && open(2) ? 0 : 3;
          else if (!open(1)) at = open(-2) ? 2 : 3;
          if (at == 3) {
            LATTIFLOW_UNROLL
            for (int l = 0; l < R; ++l) out[l] = value(0) / R;
            return;
          }
          const Real u = value(-at), v = value(1 - at), w = value(2 - at);
          LATTIFLOW_UNROLL
          for (int l = 0; l < R; ++l) out[l] = along(at, l, 0) * u + along(at, l, 1) * v + along(at, l, 2) * w;
        };
        Real xlo[R], xhi[R], ylo[R], yhi[R], res[R * R], phi[R * R];
        parts(0, x, y, xlo);
        parts(0, wrap(x + 1, nx), y, xhi);
        parts(1, x, y, ylo);
        parts(1, x, wrap(y + 1, ny), yhi);
        Real mean = 0;
        for (int l = 0; l < R; ++l) mean += (xhi[l] - xlo[l] + yhi[l] - ylo[l]) / (R * R);
        for (int k = 0; k < R; ++k)
          for (int l = 0; l < R; ++l) res[k * R + l] = (xhi[l] - xlo[l] + yhi[k] - ylo[k]) / R - mean;
        for (int p = 0; p < R * R; ++p) {
          phi[p] = 0;
          for (int q = 0; q < R * R; ++q) phi[p] += inverse(p, q, 0) * res[q];
        }
        // lower and upper faces of the fine cell (k, l): t from 0 to 1 across the coarse one
        const auto fx = [&](int k, int l) {
          const Real t = Real(k) / R, f = (1 - t) * xlo[l] + t * xhi[l];
          return k == 0 || k == R ? f : f - (phi[k * R + l] - phi[(k - 1) * R + l]);
        };
        const auto fy = [&](int k, int l) {
          const Real t = Real(l) / R, f = (1 - t) * ylo[k] + t * yhi[k];
          return l == 0 || l == R ? f : f - (phi[k * R + l] - phi[k * R + l - 1]);
        };
        for (int k = 0; k < R; ++k)
          for (int l = 0; l < R; ++l) {
            const Real a = fx(k, l) * (R * R), b = fy(k, l) * (R * R);
            js(R * x + k, R * y + l, 0, 0) = a;
            js(R * x + k, R * y + l, 0, 1) = b;
            const double cfl = 0.5 * (Kokkos::fabs(double(a + fx(k + 1, l) * (R * R))) +
                                      Kokkos::fabs(double(b + fy(k, l + 1) * (R * R))));
            acc = cfl > acc ? cfl : acc;
          }
      },
      Kokkos::Max<double>(most));
  return most;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_update(int s, int m) {
  ScalarField& sc = scalars_[s];
  if (sc.relax || sc.bounded() || sc.q.data() || !sc.reaction.op.empty() || ice_.on || area_flux_.cells.extent(0) > 0)
    throw std::logic_error("LF_TRIAL_FINE_SCALAR: no sponge, bounds, source per cell, reaction, ice or flux_by_area");
  const int r = fine_.r, lg = r / 2;
  const double D = sc.diffusivity * r * r;
  const int n = std::max(1, int(std::ceil(std::max(fine_.cfl / kFvCfl, 4.0 * S::dim * D * m) - 1e-9)));
  ScalarStage<FineWenoFaces, Real, CView, FView, CoarseOf<DensityView>, CoarseOf<FlagView>, TableView, FView,
              FvNoEddy, CoarseOf<CView>> st;
  st.js = fine_.js;
  st.r0 = {fv_rho_, lg};
  st.r1 = {fv_rho1_, lg};
  st.ex = {fv_ex_, lg};
  st.flags = {flags_, lg};
  st.table = table_;
  st.n[0] = r * cfg_.nx;
  st.n[1] = r * cfg_.ny;
  st.n[2] = 1;
  st.dim = S::dim;
  st.s = s;
  st.dt = Real(double(m) / n);
  st.D = Real(D);
  st.rate = Real(sc.rate);
  for (int k = 0; k < 3; ++k) st.g[k] = Real(sc.g[k] / r);  // j is r times larger in fine cells
  st.part.size = 1.0 / n;
  const bool brief = fv_short_form<Exec>(st);
  if (brief && has_boundaries_ && !fine_.rules_known) {
    if (!fine_.marks.data()) fine_.marks = FlagView("lattiflow::fine_marks", st.n[0], st.n[1], 1);
    const FlagView marks = fine_.marks;
    const auto flags = st.flags;
    const int nx = st.n[0], ny = st.n[1];
    fine_.list = list_cells<Exec, IndexList>(
        "lattiflow::fine_rule_cells", nx * ny, KOKKOS_LAMBDA(const index_t idx) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, 1, x, y, z);
          const bool near = fv_near_rules<S>([&](const int(&o)[3]) {
            return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), 0);
          });
          marks(x, y, z) = near ? 1 : 0;
          return near && !is_boundary(flags(x, y, z));
        });
    fine_.rules_known = true;
  }
  for (int i = 0; i < n; ++i) {
    st.part.from = double(i) / n;
    st.c0 = sc.fine;
    for (int k = 0; k < 3; ++k) {
      st.c = k == 0 ? sc.fine : st.out;
      st.out = k == 1 ? fine_.c2 : sc.fine_to;
      st.rk = fv_rk<Real>(k, 3);
      if (brief)
        run_short_form<S::dim, Exec>(FineWenoFaces::label, st, has_boundaries_ ? fine_.marks : FlagView(),
                                     has_boundaries_ ? fine_.list : IndexList());
      else
        Kokkos::parallel_for(FineWenoFaces::label, fine_cells(), st);
    }
    std::swap(sc.fine, sc.fine_to);
  }
  fv_parts_ = std::max(fv_parts_, n);
  std::swap(sc.c, sc.c_prev);
  fine_mean(sc.fine, sc.c);
  sc.have_prev = true;
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::fine_scalar(int s) const {
  const ScalarField& sc = fv_field(s, "fine_scalar");
  if (!sc.fine.data()) throw std::logic_error("LF_TRIAL_FINE_SCALAR is not set");
  std::vector<double> out(sc.fine.size());
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sc.fine);
  const int ny = int(h.extent(1));
  for (int x = 0; x < int(h.extent(0)); ++x)
    for (int y = 0; y < ny; ++y) out[std::size_t(x) * ny + y] = h(x, y, 0);
  return out;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_fine_scalar(const std::vector<double>& values, int s) {
  ScalarField& sc = fv_field(s, "set_fine_scalar");
  if (!sc.fine.data() || values.size() != sc.fine.size())
    throw std::invalid_argument("set_fine_scalar: LF_TRIAL_FINE_SCALAR is not set, or wrong number of values");
  auto h = Kokkos::create_mirror_view(sc.fine);
  const int ny = int(h.extent(1));
  for (int x = 0; x < int(h.extent(0)); ++x)
    for (int y = 0; y < ny; ++y) h(x, y, 0) = Real(values[std::size_t(x) * ny + y]);
  Kokkos::deep_copy(sc.fine, h);
  fine_mean(sc.fine, sc.c);
  fv_reset_midpoint(sc);
  sc.have_prev = false;
}

}  // namespace lattiflow::detail
