// A finite-volume scalar on cells r = 2 or 4 times finer in each direction than those of the flow
// (finer of add_scalar(), docs/algorithms/fine_scalar.md). Weno5; no fluid may cross a boundary.
//
// The window of m flow steps gives the mass J through the faces of the coarse cells and the densities
// rho_0, rho_1 (solver_fv_scalars.hpp). The fine cells take the density of their coarse cell. fine_split()
// shares J out to the fine faces so that
//   1. the r fine faces on a coarse face carry J together: the grids move the same mass;
//   2. div j is the same in the r x r fine cells of a coarse one: a constant scalar stays constant.
// Along a coarse face: a parabola through the means of three faces (one-sided beside a wall). Across the
// cell: linear between its two faces, then j - grad phi with lap phi = div j - mean in the r x r cells.
// ScalarStage (weno_scalar.hpp) then runs on the fine cells, with j r^dim as the mass flux per volume, D r^2 and
// the given fluxes of walls times r, in as many parts of the window as the CFL number and the diffusion need.
// The scalar on the coarse cells, for the buoyancy and the output, is the mean of the fine ones.
#pragma once

#include <array>

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

// WenoFaces for a part of a window.
struct FineWenoFaces : WenoFaces {
  static constexpr bool parts = true;
  static constexpr const char* label = "lattiflow::fine_weno_stage";
};

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_setup(ScalarField& sc, int r) {
  const int rz = S::dim == 3 ? r : 1, nx = r * cfg_.nx, ny = r * cfg_.ny, nz = rz * cfg_.nz;
  sc.fine = CView("lattiflow::fine_c", nx, ny, nz);
  sc.fine_to = CView("lattiflow::fine_to", nx, ny, nz);
  if (fine_.r > 1) return;
  fine_.r = r;
  fine_.c2 = CView("lattiflow::fine_c2", nx, ny, nz);
  fine_.js = FView("lattiflow::fine_js", nx, ny, nz, S::dim);
  // Parts of a line of a face (part l; place `at` of the cell among the three) from the parabola with the means
  // of three cells: its integral over [l/r, (l+1)/r] of the cell.
  const int n = r * r * rz;
  fine_.along = WeightView("lattiflow::fine_along", 3, r, 3);
  fine_.inverse = WeightView("lattiflow::fine_inverse", n, n, 1);
  auto w = Kokkos::create_mirror_view(fine_.along);
  for (int at = 0; at < 3; ++at)
    for (int l = 0; l < r; ++l) {
      const auto primitive = [&](double t) {  // integral from 0 of the weights of the three; middle cell: 0 to 1
        const double t2 = t * t, t3 = t2 * t;
        return std::array<double, 3>{t / 3 - t2 / 2 + t3 / 6, 5 * t / 6 + t2 / 2 - t3 / 3, -t / 6 + t3 / 6};
      };
      const auto lo = primitive(at - 1 + double(l) / r), hi = primitive(at - 1 + double(l + 1) / r);
      for (int k = 0; k < 3; ++k) w(at, l, k) = Real(hi[k] - lo[k]);
    }
  Kokkos::deep_copy(fine_.along, w);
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
  auto inv = Kokkos::create_mirror_view(fine_.inverse);
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q) inv(p, q, 0) = Real(b[p * n + q]);
  Kokkos::deep_copy(fine_.inverse, inv);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_fill(const CView& fine, const CView& c) {
  if (!fine.data()) return;
  const int lg = fine_.r / 2;
  Kokkos::parallel_for(
      "lattiflow::fine_fill", fine_cells(),
      KOKKOS_LAMBDA(int x, int y, int z) { fine(x, y, z) = c(x >> lg, y >> lg, z >> lg); });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_mean(const CView& fine, const CView& c) {
  const FineCells<S::dim, CView> cells{fine, fine_.r};
  Kokkos::parallel_for(
      "lattiflow::fine_mean", fv_cells(),
      KOKKOS_LAMBDA(int x, int y, int z) { c(x, y, z) = typename CView::value_type(cells.mean(x, y, z)); });
}

// Returns the largest CFL number of a fine cell over the window.
template <class S, class Exec, class Real>
template <int R>
double KokkosSolver<S, Exec, Real>::fine_split() {
  const FView J = fv_js_, js = fine_.js;
  const FlagView flags = flags_;
  const WeightView along = fine_.along, inverse = fine_.inverse;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  const bool walls = has_boundaries_;
  constexpr int D = S::dim, R3 = D == 3 ? R : 1, N = R * R * R3;
  double most = 0;
  Kokkos::parallel_reduce(
      "lattiflow::fine_split", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        constexpr int M = R * R3;      // parts of a face
        int p0[3];
        cell_coords<Layout>(idx, nx, ny, nz, p0[0], p0[1], p0[2]);
        const int size[3] = {nx, ny, nz}, sub[3] = {R, R, R3};
        // The parts of the lower face of the cell p on axis a: part l along the next axis b, m along the one
        // after it (3D). From the means of the faces beside it, the product of a parabola along b and one along
        // c; where a face at a corner is closed, their sum without the mixed terms.
        const auto parts = [&](int a, const int(&p)[3], Real* out) {
          const int b = a == 0 ? 1 : 0, c = a == 2 ? 1 : 2;  // tangents, in the order of the axes
          const auto face = [&](int i, int j, int(&q)[3]) {
            q[a] = p[a];
            q[b] = wrap(p[b] + i, size[b]);
            q[c] = D == 3 ? wrap(p[c] + j, size[c]) : p[c];
          };
          const auto open = [&](int i, int j) {  // fluid on both sides
            if (!walls) return true;
            int q[3];
            face(i, j, q);
            if (is_boundary(flags(q[0], q[1], q[2]))) return false;
            q[a] = wrap(q[a] - 1, size[a]);
            return !is_boundary(flags(q[0], q[1], q[2]));
          };
          const auto value = [&](int i, int j) {
            int q[3];
            face(i, j, q);
            return Real(J(q[0], q[1], q[2], a));
          };
          const auto place = [&](const auto& is_open) {  // of the face among its three; 3: equal parts
            if (!is_open(0)) return 3;
            if (!is_open(-1)) return is_open(1) && is_open(2) ? 0 : 3;
            if (!is_open(1)) return is_open(-2) ? 2 : 3;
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
          int up[3] = {p0[0], p0[1], p0[2]};
          up[a] = wrap(up[a] + 1, size[a]);
          parts(a, p0, lo[a]);
          parts(a, up, hi[a]);
          for (int l = 0; l < M; ++l) mean += (hi[a][l] - lo[a][l]) / N;
        }
        // place of the fine cell k in the lists: cells, and parts of the faces of axis a
        const auto cell = [&](const int(&k)[3]) { return (k[0] * R + k[1]) * R3 + k[2]; };
        const auto part = [&](int a, const int(&k)[3]) {
          return a == 0 ? k[1] * R3 + k[2] : a == 1 ? k[0] * R3 + k[2] : k[0] * R + k[1];
        };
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
                const Real f = through(a, k) * N;
                js(R * p0[0] + k[0], R * p0[1] + k[1], sub[2] * p0[2] + k[2], a) = f;
                cfl += 0.5 * Kokkos::fabs(double(f + through(a, up) * N));
              }
              acc = cfl > acc ? cfl : acc;
            }
      },
      Kokkos::Max<double>(most));
  return most;
}

// The source per cell in the window: the scalar's own or a reaction; with a wall with flux_by_area also what that
// gives beside its faces (AreaFlux::more), in the fine cells at the face only: r times as much in each.
template <class S, class Exec, class Real>
CoarseOf<typename KokkosSolver<S, Exec, Real>::CView> KokkosSolver<S, Exec, Real>::fine_source(int s) {
  ScalarField& sc = scalars_[s];
  const CView q = sc.reaction.op.empty() ? sc.q : sc.q_react;
  const int r = fine_.r;
  bool more = false;
  for (int id = 1; id < next_id_; ++id)
    more = more || (table_host_(id).by_area && table_host_(id).scalar_type[s] == kScFlux);
  if (!more) return {q, r / 2};
  if (!sc.q_wall.data()) sc.q_wall = CView("lattiflow::fine_wall_source", sc.fine.extent(0), sc.fine.extent(1), sc.fine.extent(2));
  if (q.data()) fine_fill(sc.q_wall, q);
  else Kokkos::deep_copy(sc.q_wall, Real(0));
  const auto a = area_flux_;
  const FineCells<S::dim, CView> cells{sc.q_wall, r};
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::parallel_for(
      "lattiflow::fine_area_flux", FvRange(0, index_t(a.cells.extent(0))), KOKKOS_LAMBDA(const index_t j) {
        int x, y, z;
        cell_coords<Layout>(a.cells(j), nx, ny, nz, x, y, z);
        for (int i = 1; i < SS::Q; ++i)
          cells.side(x, y, z, {-SS::cx(i), -SS::cy(i), -SS::cz(i)}, [&](Real& value) { value += r * a.more(j, s, i); });
      });
  return {sc.q_wall, 0};
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fine_update(int s, int m) {
  ScalarField& sc = scalars_[s];
  if (sc.bounded())
    throw std::logic_error("lattiflow::run: a scalar on finer cells (finer of add_scalar) does not work with bounds");
  for (int id = 1; id < next_id_; ++id)
    if (types_[id] != BoundaryType::Wall && types_[id] != BoundaryType::FreeSlip && types_[id] != BoundaryType::PartialSlip)
      throw std::logic_error("lattiflow::run: a scalar on finer cells (finer of add_scalar) works with walls, free-slip "
                             "and periodic sides, not with an inlet or an outlet");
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
  st.q = fine_source(s);
  if (sc.relax) st.sig = {sponge_sig_, lg};
  st.tf = {sc.target_field, lg};
  st.target = Real(sc.target);
  st.n[0] = r * cfg_.nx;
  st.n[1] = r * cfg_.ny;
  st.n[2] = (S::dim == 3 ? r : 1) * cfg_.nz;
  st.dim = S::dim;
  st.s = s;
  st.dt = Real(double(m) / n);
  st.D = Real(D);
  st.rate = Real(sc.rate);
  for (int k = 0; k < 3; ++k) st.g[k] = Real(sc.g[k] / r);  // j is r times larger in fine cells
  st.face = Real(r);
  st.part.size = 1.0 / n;
  const bool brief = fv_short_form<Exec>(st);
  if (brief && has_boundaries_ && !fine_.rules_known) {
    if (!fine_.marks.data()) fine_.marks = FlagView("lattiflow::fine_marks", st.n[0], st.n[1], st.n[2]);
    const FlagView marks = fine_.marks;
    const auto flags = st.flags;
    const int nx = st.n[0], ny = st.n[1], nz = st.n[2];
    fine_.list = list_cells<Exec, IndexList>(
        "lattiflow::fine_rule_cells", index_t(nx) * ny * nz, KOKKOS_LAMBDA(const index_t idx) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          const bool near = fv_near_rules<S>([&](const int(&o)[3]) {
            return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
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
      fluxes_.add(true, s, [&](const FluxRecord::Entry& e) {
        return fv_weight(k, 3) * fv_wall_flux(e.id, s, st.c, double(m) / n, 0.0);
      });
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
std::vector<double> KokkosSolver<S, Exec, Real>::finer_scalar(int s) const {
  const ScalarField& sc = field(s, "finer_scalar");
  if (!sc.fine.data()) return Solver::finer_scalar(s);
  std::vector<double> out(sc.fine.size());
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sc.fine);
  std::size_t n = 0;
  for (int x = 0; x < int(h.extent(0)); ++x)
    for (int y = 0; y < int(h.extent(1)); ++y)
      for (int z = 0; z < int(h.extent(2)); ++z) out[n++] = h(x, y, z);
  return out;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_fine_scalar(const std::vector<double>& values, ScalarField& sc) {
  auto h = Kokkos::create_mirror_view(sc.fine);
  std::size_t n = 0;
  for (int x = 0; x < int(h.extent(0)); ++x)
    for (int y = 0; y < int(h.extent(1)); ++y)
      for (int z = 0; z < int(h.extent(2)); ++z) h(x, y, z) = Real(values[n++]);
  Kokkos::deep_copy(sc.fine, h);
  fine_mean(sc.fine, sc.c);
  fv_reset_midpoint(sc);
  sc.have_prev = false;
}

}  // namespace lattiflow::detail
