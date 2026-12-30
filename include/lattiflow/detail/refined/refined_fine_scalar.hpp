// RefinedKokkosSolver: finite-volume scalars on cells r = 2 or 4 times finer in each direction than those of the
// flow (finer of add_scalar(), docs/algorithms/fine_scalar.md, "Refined grids").
//
// Every block of the flow is cut into r^dim blocks of the finer cells (CutBlock). They are the blocks of a second
// RefinedWeno, finer_.fv, on a grid with r times as many of them along each axis. Those of level L cover the
// blocks of level L of the flow, so the level faces, the windows and the times are the same, and the
// finer cells have their own halo cells, fluxes through the level faces and corrections there. In a window of level L
//   1. finer_split() shares the mass through the faces of the cells of the flow out to those of the finer
//      cells (split_mass(), the rules: uniform/solver_fine_scalar.hpp);
//   2. finer_step() makes the step of the finer cells in as many parts as they need, and
//      RefinedWeno::take() puts their means into fv_: what the force, the reactions and the outputs read;
//   3. finer_finish(), when the finer level has moved too, corrects the cells beside it.
// When the blocks change, finer_transfer() gives the finer cells their values.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_tables() {
  const int r = finer_.r;
  if (r == 1) return;
  const CutBlock<D, B> cut{r};
  const int parts = cut.parts();
  std::vector<std::vector<std::array<int, 3>>> coords;
  std::vector<LeftOut> solid;
  std::vector<NbrView> nbr;
  std::vector<Kokkos::View<CellId**, Kokkos::LayoutLeft, Kokkos::HostSpace>> ids;
  const auto place = [&](const std::array<int, 3>& c, int k) {
    return std::array<int, 3>{r * c[0] + k % r, r * c[1] + k / r % r, D == 3 ? r * c[2] + k / (r * r) : 0};
  };
  for (const Level& l : levels_) {
    ids.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags));
    auto& own = coords.emplace_back();
    for (const auto& c : l.coords)
      for (int k = 0; k < parts; ++k) own.push_back(place(c, k));
    auto& left = solid.emplace_back();
    if (l.solid.block >= 0) left.block = l.solid.block * parts;  // its cells are all alike
    for (const auto& c : l.solid.places)
      for (int k = 0; k < parts; ++k) left.places.push_back(place(c, k));
    const auto of = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.nbr);
    NbrView to("lattiflow::finer_neighbours", 27, l.nblocks * parts);
    auto h = Kokkos::create_mirror_view(to);
    for (int b = 0; b < l.nblocks; ++b)
      for (int k = 0; k < parts; ++k)
        for (int d = 0; d < 27; ++d) {
          int x[3] = {k % r + d % 3 - 1, k / r % r + d / 3 % 3 - 1, k / (r * r) + d / 9 - 1}, side[3] = {0, 0, 0};
          int& next = h(d, b * parts + k);
          next = -1;
          if (D == 2 && d / 9 != 1) continue;
          for (int a = 0; a < D; ++a) {
            side[a] = x[a] < 0 ? -1 : x[a] >= r;
            x[a] -= side[a] * r;
          }
          const int block = of((side[0] + 1) + 3 * (side[1] + 1) + 9 * (side[2] + 1), b);
          if (block >= 0) next = block * parts + x[0] + r * (x[1] + (D == 3 ? r * x[2] : 0));
        }
    Kokkos::deep_copy(to, h);
    nbr.push_back(to);
  }
  finer_.fv = Weno{};
  finer_.fv.volume = 1.0 / parts;
  finer_.fv.build({r * nb_[0], r * nb_[1], D == 3 ? r * nb_[2] : nb_[2]}, coords, nbr,
                  [&](int L, int b, int x, int y, int z) {
                    int c[3];
                    const int f = cut.cell_of(b, {x, y, z}, c);
                    return ids[L](Shape::index(c[0], c[1], c[2]), f);
                  },
                  solid);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_add(int s) {
  const ScalarInfo& sc = scalars_[s];
  fv_.add(s, sc.scheme, sc.prandtl);
  fv_.set_bounds(s, sc.lo, sc.hi);
  if (sc.finer == 1) return;
  for (auto& l : fv_.levels) l.sc[s].means = true;
  finer_.fv.add(s, sc.scheme, 0.0);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_walls() {
  if (finer_.r == 1) return;
  finer_.table = TableView("lattiflow::finer_boundaries", kMaxBoundaryIds);
  auto h = Kokkos::create_mirror_view(finer_.table);
  for (int id = 0; id < kMaxBoundaryIds; ++id) {
    h(id) = table_host_(id);
    for (int s = 0; s < int(scalars_.size()); ++s) {
      h(id).scalar_transfer[s] *= Real(finer_.r);
      if (h(id).scalar_type[s] == kScFlux) h(id).scalar_value[s] *= Real(finer_.r);
    }
  }
  Kokkos::deep_copy(finer_.table, h);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_refresh(int s) {
  finer_.fv.new_values(s);
  finer_.fv.refresh(s, scalars_[s].diffusivity * finer_.r * finer_.r, finer_.table);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_fill(int s) {
  const CutBlock<D, B> cut{finer_.r};
  for (int L = 0; L < num_levels(); ++L) {
    const CView c = levels_[L].sc[s].c;
    const FView v = finer_.fv.levels[L].sc[s].now;
    Kokkos::parallel_for(
        "lattiflow::finer_fill", Policy(0, index_t(Shape::interior) * finer_.fv.levels[L].nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int k = idx / Shape::interior;
          int x[3], q[3];
          Shape::coords(idx - index_t(k) * Shape::interior, x[0], x[1], x[2]);
          const int b = cut.cell_of(k, x, q);
          v(Weno::Shape::index(x[0], x[1], x[2]), 0, k) = c(Shape::index(q[0], q[1], q[2]), b);
        });
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_set(int s, const std::vector<std::vector<double>>& values) {
  for (int L = 0; L < num_levels(); ++L) {
    const FView v = finer_.fv.levels[L].sc[s].now;
    auto h = Kokkos::create_mirror_view(v);
    std::size_t n = 0;
    for (int k = 0; k < finer_.fv.levels[L].nblocks; ++k)
      for (int i = 0; i < Shape::interior; ++i) {
        int x, y, z;
        Shape::coords(i, x, y, z);
        h(Weno::Shape::index(x, y, z), 0, k) = Real(values[L][n++]);
      }
    Kokkos::deep_copy(v, h);
  }
  finer_refresh(s);
}

template <class S, class Exec, class Real, int B>
std::vector<std::vector<double>> RefinedKokkosSolver<S, Exec, Real, B>::finer_values(const ScalarFn& fn,
                                                                  std::vector<std::vector<double>>& means) const {
  const int r = finer_.r;
  const CutBlock<D, B> cut{r};
  std::vector<std::vector<double>> fine(num_levels());
  for (int L = 0; L < num_levels(); ++L) fine[L].resize(std::size_t(Shape::interior) * levels_[L].nblocks * cut.parts());
  means.clear();
  for (int k = 0; k < cut.parts(); ++k) {
    const int m[3] = {k % r, k / r % r, k / (r * r)};
    const auto vals = padded_values(fn, {(m[0] + 0.5) / r - 0.5, (m[1] + 0.5) / r - 0.5, (m[2] + 0.5) / r - 0.5});
    means.resize(vals.size());
    for (int L = 0; L < num_levels(); ++L) {
      means[L].resize(vals[L].size(), 0.0);
      for (std::size_t p = 0; p < vals[L].size(); ++p) means[L][p] += vals[L][p] / cut.parts();
      for (int b = 0; b < levels_[L].nblocks; ++b)
        for (int i = 0; i < Shape::interior; ++i) {
          int c[3];
          Shape::coords(i, c[0], c[1], c[2]);
          const double value = vals[L][std::size_t(b) * Shape::cells + Shape::index(c[0], c[1], c[2])];
          for (int a = 0; a < D; ++a) c[a] = r * c[a] + m[a];
          const int part = cut.part_of(b, c);
          fine[L][std::size_t(part) * Shape::interior + c[0] + B * (c[1] + B * c[2])] = value;
        }
    }
  }
  return fine;
}

template <class S, class Exec, class Real, int B>
template <int R>
double RefinedKokkosSolver<S, Exec, Real, B>::finer_split(int L) {
  const FView J = fv_.levels[L].js, js = finer_.fv.levels[L].js;
  const typename Weno::FlagView flags = fv_.levels[L].flags;
  const NbrView nbr = levels_[L].nbr;
  const WeightView along = finer_.along, inverse = finer_.inverse;
  using Padded = typename Weno::Shape;
  double most = 0;
  Kokkos::parallel_reduce(
      "lattiflow::finer_split", Policy(0, index_t(Shape::interior) * levels_[L].nblocks),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        const int b = idx / Shape::interior;
        int p0[3];
        Shape::coords(idx - index_t(b) * Shape::interior, p0[0], p0[1], p0[2]);
        const CutBlock<D, B> cut{R};
        // The cell moved by i and j along the axes other than a: its place q and its block, or, beyond = +-1, the
        // block beside that one along a; -1: another level.
        const auto moved = [&](int a, int i, int j, int beyond, int(&q)[3]) {
          const int t1 = a == 0 ? 1 : 0, t2 = a == 2 ? 1 : 2;
          int d[3] = {0, 0, 0};
          for (int k = 0; k < 3; ++k) q[k] = p0[k];
          q[t1] += i;
          if (D == 3) q[t2] += j;
          for (int k = 0; k < D; ++k) {
            d[k] = q[k] < 0 ? -1 : (q[k] >= B ? 1 : 0);
            q[k] -= d[k] * B;
          }
          d[a] = beyond;
          const int code = (d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1);
          return code == 13 ? b : nbr(code, b);
        };
        const double cfl = split_mass<D, R>(
            along, inverse,
            [&](int a, int up, int i, int j) {  // fluid on both sides, seen alike from the cells on both sides
              int q[3], o[3];
              const int side = up ? 1 : -1, at = moved(a, i, j, 0, q);
              if (at < 0 || is_boundary(flags(Padded::index(q[0], q[1], q[2]), at))) return false;
              q[a] += side;
              if (is_boundary(flags(Padded::index(q[0], q[1], q[2]), at))) return false;
              if (q[a] >= 0 && q[a] < B) return true;
              return moved(a, 0, 0, side, o) < 0 || moved(a, i, j, side, o) >= 0;
            },
            [&](int a, int up, int i, int j) {
              int q[3];
              const int at = moved(a, i, j, 0, q);
              q[a] += up;
              return J(Shape::index(q[0], q[1], q[2]), a, at);
            },
            [&](int a, const int(&k)[3], Real f) {
              const int c[3] = {R * p0[0] + k[0], R * p0[1] + k[1], D == 3 ? R * p0[2] + k[2] : 0};
              if (k[a] < R) {
                int q[3] = {c[0], c[1], c[2]};
                const int part = cut.part_of(b, q);
                js(Shape::index(q[0], q[1], q[2]), a, part) = f;
              }
              if (c[a] == 0 || c[a] % B != 0 || (k[a] == R && c[a] != R * B)) return;
              int q[3] = {c[0], c[1], c[2]};  // also the upper face of the part before
              --q[a];
              const int part = cut.part_of(b, q);
              ++q[a];
              js(Shape::index(q[0], q[1], q[2]), a, part) = f;
            });
        acc = cfl > acc ? cfl : acc;
      },
      Kokkos::Max<double>(most));
  return most;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_window(int L) {
  finer_.cfl = finer_.r == 2 ? finer_split<2>(L) : finer_split<4>(L);
  auto& l = finer_.fv.levels[L];
  const typename Weno::MeanView r0 = fv_.levels[L].r0, r1 = fv_.levels[L].r1, f0 = l.r0, f1 = l.r1;
  const CView ex = fv_.levels[L].ex, fx = l.ex;
  const CutBlock<D, B> cut{finer_.r};
  Kokkos::parallel_for(
      "lattiflow::finer_density", Policy(0, index_t(Shape::interior) * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
        const int k = idx / Shape::interior;
        int x[3], q[3];
        Shape::coords(idx - index_t(k) * Shape::interior, x[0], x[1], x[2]);
        const int b = cut.cell_of(k, x, q), from = Shape::index(q[0], q[1], q[2]), p = Shape::index(x[0], x[1], x[2]);
        f0(p, k) = r0(from, b);
        f1(p, k) = r1(from, b);
        fx(p, k) = ex(from, b);
      });
  if (fv_.levels[L].bc_u.data() != nullptr) {
    const FView u = fv_.levels[L].bc_u;
    if (!l.bc_u.data()) l.bc_u = FView("lattiflow::finer_wall_velocity", Shape::cells, u.extent(1), l.nblocks);
    const FView v = l.bc_u;
    const int n = int(u.extent(1));
    Kokkos::parallel_for(
        "lattiflow::finer_wall_velocity", Policy(0, index_t(Shape::cells) * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int k = idx / Shape::cells, p = idx - index_t(k) * Shape::cells;
          int x[3], q[3];
          Shape::place(p, x[0], x[1], x[2]);
          const int b = cut.cell_of(k, x, q), from = Shape::index(q[0], q[1], q[2]);
          for (int a = 0; a < n; ++a) v(p, a, k) = u(from, a, b);
        });
  }
  finer_.fv.face_mass(L);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_copy(const CView& from, CView& to) const {
  const CutBlock<D, B> cut{finer_.r};
  if (!from.data()) {
    to = CView();
    return;
  }
  const std::size_t n = from.extent(1) * cut.parts();
  if (to.extent(1) != n) to = CView("lattiflow::finer_source", Shape::cells, n);
  const CView out = to;
  Kokkos::parallel_for(
      "lattiflow::finer_copy", Policy(0, index_t(Shape::cells) * n), KOKKOS_LAMBDA(const index_t idx) {
        const int k = idx / Shape::cells, p = idx - index_t(k) * Shape::cells;
        int x[3], q[3];
        Shape::place(p, x[0], x[1], x[2]);
        const int b = cut.cell_of(k, x, q);
        out(p, k) = from(Shape::index(q[0], q[1], q[2]), b);
      });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_step(int L, int s, typename Weno::Source src) {
  Level& l = levels_[L];
  typename Level::Scalar& sc = l.sc[s];
  const int r = finer_.r;
  const CutBlock<D, B> cut{r};
  finer_copy(src.q, sc.finer_q);
  const auto a = l.area_flux;
  if (a.cells.extent(0) > 0 || flat_ice_gives(s)) {  // what flux_by_area gives beside the faces: in the finer cells at the face, r times as much
    if (!sc.finer_q.data()) sc.finer_q = CView("lattiflow::finer_source", Shape::cells, l.nblocks * cut.parts());
    const CView q = sc.finer_q;
    Kokkos::parallel_for(
        "lattiflow::finer_area_flux", Policy(0, index_t(a.cells.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          const int b = a.cells(j) / Shape::interior;
          int x[3];
          Shape::coords(a.cells(j) - b * Shape::interior, x[0], x[1], x[2]);
          for (int i = 1; i < SS::Q; ++i) {
            const int o[3] = {-SS::cx(i), -SS::cy(i), -SS::cz(i)};
            for (int k = 0; k < cut.parts(); ++k) {
              const int m[3] = {k % r, k / r % r, k / (r * r)};
              int c[3] = {x[0], x[1], x[2]};
              bool at = true;
              for (int d = 0; d < D; ++d) {
                at = at && (o[d] == 0 || m[d] == (o[d] > 0 ? r - 1 : 0));
                c[d] = r * x[d] + m[d];
              }
              if (!at) continue;
              const int part = cut.part_of(b, c);
              q(Shape::index(c[0], c[1], c[2]), part) += Real(r) * a.more(j, s, i);
            }
          }
        });
    flat_ice_salt(L, s, q);
  }
  finer_copy(src.sig, l.finer_sig);
  finer_copy(src.tf, sc.finer_tf);
  src.q = sc.finer_q;
  src.sig = l.finer_sig;
  src.tf = sc.finer_tf;
  for (double& g : src.g) g /= r;  // the mass fluxes are r times larger in finer cells
  const double d = std::ldexp(scalars_[s].diffusivity, L) * r * r;
  const int parts = std::max(1, int(std::ceil(std::max(finer_.cfl / kFvCfl, 4.0 * D * d * fv_.levels[L].m) - 1e-9)));
  finer_.fv.step_parts(L, s, d, src, parts, finer_.table);
  fv_.levels[L].sc[s].D = std::ldexp(scalars_[s].diffusivity, L);
  fv_.take(L, s, finer_.fv.levels[L].sc[s].now, r, true, table_);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_finish(int L) {
  if (finer_.r == 1 || L + 1 == num_levels()) return;
  finer_.fv.finish(L, finer_.table);
  for (int s = 0; s < int(scalars_.size()); ++s)
    if (scalars_[s].finer > 1) fv_.take(L, s, finer_.fv.levels[L].sc[s].now, finer_.r, false, table_);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::finer_transfer(int s, const Weno& was, const std::vector<Level>& before) {
  // Where the values of every new block of finer cells come from: 0 the same block, 1 a block of the coarser
  // level, 2 the 2^dim blocks of the finer level in it, 3 the cells of the flow.
  constexpr int kids = 1 << D;
  using Rows = Kokkos::View<int**, Kokkos::LayoutLeft, DeviceT>;
  const int r = finer_.r, nlev = num_levels(), olds = std::min(int(before.size()), int(was.levels.size()));
  const CutBlock<D, B> cut{r};
  const int parts = cut.parts();
  std::vector<std::map<std::array<int, 3>, int>> index(olds);
  for (int L = 0; L < olds; ++L)
    if (was.levels[L].sc.count(s) > 0)
      for (int b = 0; b < int(before[L].coords.size()); ++b) index[L][before[L].coords[b]] = b;
  const auto find = [&](int L, const std::array<int, 3>& c) {  // the old block c of finer cells, or -1
    if (L < 0 || L >= olds) return -1;
    const auto at = index[L].find({c[0] / r, c[1] / r, c[2] / r});
    return at == index[L].end() ? -1 : at->second * parts + c[0] % r + r * (c[1] % r + r * (c[2] % r));
  };
  for (int L = 0; L < nlev; ++L) {
    const Level& l = levels_[L];
    auto& to = finer_.fv.levels[L];
    if (l.nblocks == 0) continue;
    const Rows rows("lattiflow::finer_rows", to.nblocks, 1 + kids);
    auto h = Kokkos::create_mirror_view(rows);
    for (int k = 0; k < to.nblocks; ++k) {
      const auto& at = l.coords[k / parts];
      const int n = k % parts;
      const std::array<int, 3> c = {r * at[0] + n % r, r * at[1] + n / r % r, D == 3 ? r * at[2] + n / (r * r) : 0};
      h(k, 0) = 3;
      if (const int same = find(L, c); same >= 0) {
        h(k, 0) = 0;
        h(k, 1) = same;
      } else if (const int up = find(L - 1, {c[0] / 2, c[1] / 2, c[2] / 2}); up >= 0) {
        h(k, 0) = 1;
        h(k, 1) = up;
      } else {
        bool all = true;
        for (int i = 0; i < kids; ++i) {
          h(k, 1 + i) = find(L + 1, {2 * c[0] + (i & 1), 2 * c[1] + (i >> 1 & 1), D == 3 ? 2 * c[2] + (i >> 2) : 0});
          all = all && h(k, 1 + i) >= 0;
        }
        if (all) h(k, 0) = 2;
      }
    }
    Kokkos::deep_copy(rows, h);
    using Padded = typename Weno::Shape;
    const auto field = [&](int M) { return M < 0 || M >= olds || was.levels[M].sc.count(s) == 0 ? FView() : was.levels[M].sc.at(s).now; };
    const auto ids = [&](int M) { return M < 0 || M >= olds ? typename Weno::FlagView() : was.levels[M].flags; };
    const FView v = to.sc.at(s).now, same = field(L), coarse = field(L - 1), fine = field(L + 1);
    const typename Weno::FlagView cid = ids(L - 1), fid = ids(L + 1);
    const CView c = l.sc[s].c;
    Kokkos::parallel_for(
        "lattiflow::finer_values", Policy(0, index_t(Shape::interior) * to.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int k = idx / Shape::interior, kind = rows(k, 0);
          int x[3], q[3];
          Shape::coords(idx - index_t(k) * Shape::interior, x[0], x[1], x[2]);
          const int p = Padded::index(x[0], x[1], x[2]);
          if (kind == 0) {
            v(p, 0, k) = same(p, 0, rows(k, 1));
            return;
          }
          const int b = cut.cell_of(k, x, q), n = k % cut.parts();
          double value = c(Shape::index(q[0], q[1], q[2]), b);
          if (kind == 1) {
            const int odd[3] = {n % r & 1, n / r % r & 1, n / (r * r) & 1}, from = rows(k, 1);
            const int o = Padded::index((odd[0] * B + x[0]) / 2, (odd[1] * B + x[1]) / 2, D == 3 ? (odd[2] * B + x[2]) / 2 : 0);
            if (!is_boundary(cid(o, from))) {
              const double mid = coarse(o, 0, from);
              value = mid;
              for (int a = 0; a < D; ++a) {
                const int st = Padded::stride(a);
                if (is_boundary(cid(o - st, from)) || is_boundary(cid(o + st, from))) continue;
                const double lo = mid - double(coarse(o - st, 0, from)), hi = double(coarse(o + st, 0, from)) - mid;
                if (lo * hi > 0) value += (x[a] & 1 ? 0.25 : -0.25) * (Kokkos::fabs(lo) < Kokkos::fabs(hi) ? lo : hi);
              }
            }
          } else if (kind == 2) {
            double sum = 0;
            int fluid = 0;
            for (int i = 0; i < kids; ++i) {
              int f[3] = {2 * x[0] + (i & 1), 2 * x[1] + (i >> 1 & 1), D == 3 ? 2 * x[2] + (i >> 2) : 0}, kid = 0;
              for (int a = D - 1; a >= 0; --a) {
                kid = 2 * kid + f[a] / B;
                f[a] %= B;
              }
              const int from = rows(k, 1 + kid), o = Padded::index(f[0], f[1], f[2]);
              if (is_boundary(fid(o, from))) continue;
              sum += double(fine(o, 0, from));
              ++fluid;
            }
            if (fluid > 0) value = sum / fluid;
          }
          v(p, 0, k) = Real(value);
        });
    // The transfer of the flow has found C of its cells such that the sum of rho C is kept. The finer cells
    // take what they lack of it, evenly over the cells that come from one cell of the coarser level, and
    // the cells of the flow their means.
    const FView g = l.cur;
    const FlagView flags = l.flags;
    const CView add("lattiflow::finer_lack", Shape::cells, l.nblocks);
    const CutMean<D, B, FView> mean{cut, v};
    Kokkos::parallel_for(
        "lattiflow::finer_lack", Policy(0, index_t(Shape::interior) * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior;
          int x[3];
          Shape::coords(idx - index_t(b) * Shape::interior, x[0], x[1], x[2]);
          const int p = Shape::index(x[0], x[1], x[2]);
          int first[3] = {r * x[0], r * x[1], D == 3 ? r * x[2] : 0};
          const int kind = rows(cut.part_of(b, first), 0);
          if (kind == 0 || kind == 3 || is_boundary(flags(p, b))) return;
          double lack = 0, mass = 0;
          for (int i = 0; i < (kind == 1 ? kids : 1); ++i) {
            int y[3] = {x[0], x[1], x[2]};
            for (int a = 0; kind == 1 && a < D; ++a) y[a] = (x[a] & ~1) + (i >> a & 1);
            const int q = Shape::index(y[0], y[1], y[2]);
            if (is_boundary(flags(q, b))) continue;
            double rho = 0;
            for (int j = 0; j < S::Q; ++j) rho += double(g(q, j, b));
            lack += rho * (double(c(q, b)) - mean(y[0], y[1], y[2], b));
            mass += rho;
          }
          add(p, b) = Real(lack / mass);
        });
    Kokkos::parallel_for(
        "lattiflow::finer_new_means", Policy(0, index_t(Shape::interior) * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - index_t(b) * Shape::interior, x, y, z);
          const int p = Shape::index(x, y, z);
          if (is_boundary(flags(p, b))) return;
          const Real more = add(p, b);
          cut.each(x, y, z, b, [&](int part, const int(&f)[3]) { v(Padded::index(f[0], f[1], f[2]), 0, part) += more; });
          c(p, b) = Real(mean(x, y, z, b));
        });
  }
  for (int L = 0; L < nlev; ++L) fv_copy(L, s, true);
  finer_refresh(s);
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::finer_scalar(int M, int s) const {
  require_built("finer_scalar");
  if (info(s, "finer_scalar").finer == 1)
    throw std::invalid_argument("lattiflow::finer_scalar: scalar " + std::to_string(s) + " is on the cells of the flow");
  const int r = finer_.r;
  const CutBlock<D, B> cut{r};
  const auto g = grid(M);
  const std::array<std::size_t, 3> n = {std::size_t(r) * g[0], std::size_t(r) * g[1], D == 3 ? std::size_t(r) * g[2] : 1};
  std::vector<double> out(n[0] * n[1] * n[2], 0.0), part(M < num_levels() - 1 ? out.size() : 0, 0.0);
  // two passes: the walls show their value, and count in a mean only where there is no fluid
  for (const bool fluid : {true, false})
    for (int L = 0; L < num_levels(); ++L) {
      const auto v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), finer_.fv.levels[L].sc.at(s).now);
      const auto ids = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), finer_.fv.levels[L].flags);
      const int down = std::max(0, L - M), m = 1 << std::max(0, M - L), side = r * B;
      levels_[L].for_each_place([&](const std::array<int, 3>& at, int b) {
        int f[3];
        for (f[2] = 0; f[2] < (D == 3 ? side : 1); ++f[2])
          for (f[1] = 0; f[1] < side; ++f[1])
            for (f[0] = 0; f[0] < side; ++f[0]) {
              int x[3] = {f[0], f[1], f[2]};
              const int k = cut.part_of(b, x), p = Weno::Shape::index(x[0], x[1], x[2]);
              const CellId id = ids(p, k);
              if (is_boundary(id) == fluid) continue;
              const double value = fluid ? double(v(p, 0, k)) : double(table_host_(id).scalar_value[s]);
              const std::size_t c[3] = {std::size_t(at[0]) * side + f[0], std::size_t(at[1]) * side + f[1],
                                        std::size_t(at[2]) * side + f[2]};
              if (!part.empty() && L >= M) {
                const std::size_t o = ((c[0] >> down) * n[1] + (c[1] >> down)) * n[2] + (D == 3 ? c[2] >> down : 0);
                if (!fluid && part[o] > 0.0) continue;
                out[o] += value;
                part[o] += fluid ? 1.0 : -1.0;
                continue;
              }
              for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j)
                  for (int l = 0; l < (D == 3 ? m : 1); ++l)
                    out[((c[0] * m + i) * n[1] + c[1] * m + j) * n[2] + (D == 3 ? c[2] * m + l : 0)] = value;
            }
      });
    }
  for (std::size_t o = 0; o < part.size(); ++o)
    if (part[o] != 0.0) out[o] /= std::abs(part[o]);
  return out;
}

template <class S, class Exec, class Real, int B>
std::string RefinedKokkosSolver<S, Exec, Real, B>::finer_unsupported() const {
  if (finer_.r == 1) return "";
  if (ice_.on) return "does not work with ice on a refined grid; on a regular grid it does";
  for (int id = 1; id < next_id_; ++id) {
    const auto& e = table_host_(id);
    const bool inlet = e.type == kBcBounceBack && !e.local_rho && (e.profile || e.ux != Real(0) || e.uy != Real(0) || e.uz != Real(0));
    if (!ibm_.has(CellId(id)) && (inlet || (e.type != kBcBounceBack && e.type != kBcSlip)))
      return "works with walls, free-slip and periodic sides, not with an inlet or an outlet";
  }
  return "";
}

}  // namespace lattiflow::detail
