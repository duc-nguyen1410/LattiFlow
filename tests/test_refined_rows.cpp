// The refined solver on a CPU steps a row of cells at a time and fills several halo cells at a time
// (detail/refined/refined_rows.hpp). Both must give what the kernels for one cell give (BlockStreamCollide,
// StoreMoments, HaloFill), here on random populations:
//
//  1. step_rows() on blocks with boundary cells of every type at random places, porous cells, block
//     faces with and without a neighbour block, a body force, two scalars (one of them buoyant):
//     populations, scalars and the records for the other levels.
//  2. FillCells on random records from the coarser and the finer level.
//  3. LinkFluxRow: the mass flux of the links for the finite-volume scalars, as link_flux().
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "lattiflow/detail/refined/refined_rows.hpp"
#include "worst.hpp"

namespace {

using namespace lattiflow::detail;
using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Collision;

int failures = 0;
std::mt19937 rng(7);
double uniform(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
int below(int n) { return int(rng() % unsigned(n)); }

using Exec = Kokkos::DefaultHostExecutionSpace;
template <class T, class Layout = Kokkos::LayoutLeft>
using HostView = Kokkos::View<T, Layout, Kokkos::Device<Exec, Kokkos::HostSpace>>;

// Largest difference of two views over the size of their largest entry.
template <class V>
double difference(const V& a, const V& b) {
  double d = 0, m = 0;
  for (size_t n = 0; n < a.size(); ++n) {
    d = worst(d, std::abs(double(a.data()[n]) - double(b.data()[n])));
    m = std::max(m, std::abs(double(a.data()[n])));
  }
  return d / m;
}
template <class Real>
void check(const std::string& what, double d) {
  const double limit = sizeof(Real) == 8 ? 1e-14 : 1e-5;
  const bool ok = d <= limit;
  std::printf("%-52s %.1e %s\n", what.c_str(), d, ok ? "ok" : "FAILED");
  failures += !ok;
}

// Populations of about density 1 and velocity 0.05, or of a scalar of about 1.
template <class S, class V>
void random_populations(const V& f) {
  for (size_t b = 0; b < f.extent(2); ++b)
    for (int i = 0; i < S::Q; ++i)
      for (size_t p = 0; p < f.extent(0); ++p) f(p, i, b) = S::w(i) * uniform(0.9, 1.1);
}

using FlagView = HostView<CellId**>;
using NbrView = HostView<int**>;

// 2 blocks per direction, periodic; some of their faces show the halo instead of the next block.
template <class S, class Real>
struct Blocks {
  static constexpr int B = 8, D = S::dim, nb = D == 2 ? 4 : 8;
  using Shape = BlockShape<D, B, Real>;
  using TableView = HostView<BcEntry<Real>*>;
  NbrView nbr{"nbr", 27, nb};
  TableView table{"table", kMaxBoundaryIds};  // one boundary id per type, and a porous zone
  FlagView flags{"flags", Shape::cells, nb};  // the ids, those of the halo as in the next block
  FlagView marks{"marks", Shape::cells, nb};  // a boundary id in the cells beside a boundary or a porous zone too

  explicit Blocks(bool boundaries) {
    const auto block = [&](int x, int y, int z) { return (x & 1) + 2 * (y & 1) + (D == 3 ? 4 * (z & 1) : 0); };
    for (int b = 0; b < nb; ++b)
      for (int d = 0; d < 27; ++d)
        nbr(d, b) = d != 13 && (below(4) == 0 || (D == 2 && d / 9 != 1))
                        ? -1
                        : block(b + d % 3 - 1, b / 2 + (d / 3) % 3 - 1, b / 4 + d / 9 - 1);
    int types = 0;
    for (BoundaryType t : {BoundaryType::Wall, BoundaryType::Wall, BoundaryType::Velocity, BoundaryType::Pressure,
                           BoundaryType::Outflow, BoundaryType::FreeSlip, BoundaryType::PartialSlip}) {
      Boundary e;
      e.type = t;
      if (types > 0) e.velocity = {0.05, 0.01, D == 3 ? 0.02 : 0.0};
      e.density = 1.01;
      if (t == BoundaryType::PartialSlip) e.slip_length = 0.7;
      table(++types) = make_bc_entry<Real>(e, D);
    }
    table(lattiflow::kFirstPorousId).porosity = Real(0.6);
    table(lattiflow::kFirstPorousId).inv_k = Real(0.1);

    constexpr int G = 2 * B, gz = D == 3 ? G : 1;
    std::vector<CellId> grid(G * G * gz, lattiflow::kFluid);
    if (boundaries)
      for (CellId& c : grid)
        if (below(60) == 0) c = CellId(1 + below(types));
        else if (below(200) == 0) c = lattiflow::kFirstPorousId;
    const auto id = [&](int x, int y, int z) { return grid[(x & (G - 1)) + G * ((y & (G - 1)) + G * (z & (gz - 1)))]; };
    const int z0 = D == 3 ? -1 : 0, z1 = D == 3 ? B : 0;
    for (int b = 0; b < nb; ++b)
      for (int z = z0; z <= z1; ++z)
        for (int y = -1; y <= B; ++y)
          for (int x = -1; x <= B; ++x) {
            const int X = x + B * (b & 1), Y = y + B * ((b >> 1) & 1), Z = z + B * (b >> 2), p = Shape::index(x, y, z);
            flags(p, b) = marks(p, b) = id(X, Y, Z);
            for (int d = 0; d < 27; ++d)
              if (const CellId near = id(X + d % 3 - 1, Y + (d / 3) % 3 - 1, Z + d / 9 - 1);
                  (D == 3 || d / 9 == 1) && (is_boundary(near) || near >= lattiflow::kFirstPorousId))
                marks(p, b) = 1;
          }
  }
};

// General: with boundaries, a force or scalars, if there are any; else the short kernel.
template <class S, class Real, bool General, bool Scalars, class Model>
void rows(const std::string& name, const Model& model, bool boundaries, bool force) {
  using Grid = Blocks<S, Real>;
  constexpr int B = Grid::B, D = S::dim, nb = Grid::nb;
  using Shape = BlockShape<D, B, Real>;
  using SS = ScalarLattice<S>;
  using FView = HostView<Real***>;
  using TableView = typename Grid::TableView;
  using CView = HostView<Real**>;
  using ScalarsT = BlockScalars<Real, FView, CView>;
  using Store = StoreMoments<S, Real, FView, FlagView, TableView, CView, NbrView, NbrView, ScalarsT, B>;
  const Grid grid(boundaries);
  const auto& nbr = grid.nbr;
  const auto &flags = grid.flags, &marks = grid.marks;
  const auto& table = grid.table;

  // Records of a third of the cells, boundary cells among them, by rows.
  constexpr int kRows = Shape::interior / B;
  HostView<index_t*> first("first", kRows * nb + 1);
  std::vector<std::array<int, 3>> cells;  // x, padded cell, block
  for (int r = 0; r < kRows * nb; ++r) {
    for (int x = 0; x < B; ++x)
      if (below(3) == 0) cells.push_back({x, Shape::index(x, r % kRows % B, r % kRows / B), r / kRows});
    first(r + 1) = cells.size();
  }
  const int n = int(cells.size());
  NbrView of_rows("of_rows", n, 2), list("list", n, 2);
  for (int k = 0; k < n; ++k) {
    const int record = n - 1 - k;  // the records are not in the order of the rows
    of_rows(k, 0) = cells[k][0];
    of_rows(k, 1) = record;
    list(record, 0) = cells[k][1];
    list(record, 1) = cells[k][2];
  }

  FView f("f", Shape::cells, S::Q, nb), h[2], out[2], hout[2][2];
  random_populations<S>(f);
  CView c[2][2], rec[2];
  ScalarsT sc[2];
  for (int v = 0; v < 2; ++v) {
    out[v] = FView("out", Shape::cells, S::Q, nb);
    rec[v] = CView("rec", n, kRecord<D>);
  }
  for (int s = 0; s < (Scalars ? 2 : 0); ++s) {
    h[s] = FView("h", Shape::cells, SS::Q, nb);
    random_populations<SS>(h[s]);
    for (int v = 0; v < 2; ++v) {
      hout[v][s] = FView("hout", Shape::cells, SS::Q, nb);
      c[v][s] = CView("c", Shape::cells, nb);
      for (size_t k = 0; k < c[v][s].size(); ++k) c[v][s].data()[k] = 1 + 0.001 * (k % 13);
      sc[v].n = 2;
      sc[v].n_buoyant = 1;
      sc[v].h_in[s] = h[s];
      sc[v].h_out[s] = hout[v][s];
      sc[v].c[s] = c[v][s];
      sc[v].omega[s] = Real(1.2 + 0.3 * s);
      sc[v].buoy.n = 1;
      for (int a = 0; a < D; ++a) sc[v].buoy.f0[a] = Real(1e-4 * (a + 1)), sc[v].buoy.b[0][a] = Real(2e-4 * (a - 1));
    }
  }
  const Real F = force ? Real(1e-4) : Real(0), lev = Real(0.5), omega = Real(1.7);
  int v = 0;
  const auto make = [&](auto general, auto, const auto& ids, const auto& own_ids) {
    BlockStreamCollide<S, Real, FView, std::decay_t<decltype(ids)>, TableView, NbrView, ScalarsT, B,
                       decltype(general)::value, Scalars, Model, NoBlockSources, std::decay_t<decltype(own_ids)>>
        kernel{f, out[v], ids, table, nbr, sc[v], omega, F, 2 * F, D == 3 ? 3 * F : Real(0), lev, model};
    kernel.own_ids = own_ids;
    return kernel;
  };
  const auto store = [&] {
    Store st{f, flags, table, list, rec[v], nbr, sc[v]};
    st.omega = omega;
    st.lev = lev;
    return st;
  };
  const auto each = [&](const auto& cell) {
    for (index_t k = 0; k < Shape::interior * nb; ++k) cell(k);
  };
  if constexpr (General)
    each(make(std::true_type{}, std::true_type{}, flags, flags));
  else
    each(make(std::false_type{}, std::false_type{}, FluidIds{}, FluidIds{}));
  for (int k = 0; k < n; ++k) store()(k);
  v = 1;
  const RowRecords<Store, HostView<index_t*>, NbrView> records{store(), first, of_rows};
  step_rows<Exec, General, !Scalars>("rows", nb, make, flags, marks, boundaries, force, records);
  double d = worst(difference(out[0], out[1]), difference(rec[0], rec[1]));
  for (int s = 0; s < (Scalars ? 2 : 0); ++s) d = worst(d, worst(difference(hout[0][s], hout[1][s]), difference(c[0][s], c[1][s])));
  check<Real>("rows, " + name + (boundaries ? ", boundaries" : "") + (force ? ", force" : "") + (Scalars ? ", scalars" : ""), d);
}

// The mass flux of the links through the faces of all cells, against link_flux() face by face; the
// second flow step of a window adds to the first.
template <class S, class Real>
void fluxes(const std::string& name, bool boundaries) {
  using Grid = Blocks<S, Real>;
  constexpr int B = Grid::B, D = S::dim, nb = Grid::nb;
  using Shape = BlockShape<D, B, Real>;
  using FView = HostView<Real***>;
  using RhoView = HostView<double**>;
  using WallsView = HostView<bool*>;
  const Grid grid(boundaries);
  WallsView walls("walls", nb);
  for (int b = 0; b < nb; ++b) walls(b) = boundaries;
  const Real nu3 = Real(0.1), lev = Real(0.5);
  FView f("f", Shape::cells, S::Q, nb), js[2];
  RhoView rho[2];
  for (int v = 0; v < 2; ++v) {
    js[v] = FView("js", Shape::cells, D, nb);
    rho[v] = RhoView("rho", Shape::cells, nb);
  }
  for (const bool first : {true, false}) {
    random_populations<S>(f);
    for (int b = 0; b < nb; ++b)
      for (int z = 0; z <= (D == 3 ? B : 0); ++z)
        for (int y = 0; y <= B; ++y)
          for (int x = 0; x <= B; ++x) {
            const auto id = [&](const int(&o)[3]) { return grid.flags(Shape::index(x + o[0], y + o[1], z + o[2]), b); };
            const auto pop = [&](const int(&o)[3], int i) {
              const int c[3] = {x + o[0], y + o[1], z + o[2]};
              int d[3] = {0, 0, 0};
              for (int a = 0; a < D; ++a) d[a] = c[a] < 0 ? -1 : c[a] >= B;
              const int n = d[0] == 0 && d[1] == 0 && d[2] == 0 ? b : grid.nbr(d[0] + 1 + 3 * (d[1] + 1) + 9 * (d[2] + 1), b);
              return n < 0 ? f(Shape::index(c[0], c[1], c[2]), i, b)
                           : f(Shape::index(c[0] - d[0] * B, c[1] - d[1] * B, c[2] - d[2] * B), i, n);
            };
            const int p = Shape::index(x, y, z);
            for (int a = 0; a < D; ++a) {
              if ((a != 0 && x == B) || (a != 1 && y == B) || (a != 2 && z == B)) continue;
              const Real J = link_flux<S, Real, true>(a, id, pop, grid.table, nu3, lev);
              js[0](p, a, b) = first ? J : js[0](p, a, b) + J;
            }
            if (!first || x == B || y == B || z == B) continue;
            for (int i = 0; i < S::Q; ++i) rho[0](p, b) += double(f(p, i, b));
          }
    using Row = LinkFluxRow<S, Real, B, FView, FlagView, typename Grid::TableView, NbrView, RhoView, WallsView>;
    const Row row{f, js[1], grid.flags, grid.marks, grid.table, grid.nbr, rho[1], walls, first, nu3, lev};
    for (int r = 0; r < Row::kRows * nb; ++r) row(r);
  }
  check<Real>("mass flux of the links, " + name + (boundaries ? ", boundaries" : ""), worst(difference(js[0], js[1]), difference(rho[0], rho[1])));
}

template <class S, class Real, class Model>
void halo(const std::string& name, const Model& model) {
  constexpr int D = S::dim, cells = 300, records = 90, nf = D == 2 ? 4 : 8;
  using SS = ScalarLattice<S>;
  using FView = HostView<Real***>;
  using MView = HostView<Real**>;
  using HaloView = HostView<HaloEntry*>;
  using Fill = HaloFill<S, 16, Real, FView, MView, HaloView, HostView<int**>, Model>;
  const auto random_records = [&] {
    MView m("m", records, kRecord<D>);
    for (int r = 0; r < records; ++r) {
      Real f[S::Q], k[kMoments<D>];
      for (int i = 0; i < S::Q; ++i) f[i] = S::w(i) * uniform(0.9, 1.1);
      raw_moments<S, Real>(f, k);
      for (int j = 0; j < kMoments<D>; ++j) m(r, j) = k[j];
      for (int j = kMoments<D>; j < kRecord<D>; ++j) m(r, j) = (j - kMoments<D>) % (1 + D) == 0 ? uniform(0.9, 1.1) : uniform(-0.05, 0.05);
    }
    return m;
  };
  Fill fill;
  fill.coarse_old = random_records();
  fill.coarse_new = random_records();
  fill.own = random_records();
  fill.fine = random_records();
  fill.stencil = HostView<int**>("stencil", records, kStencil);
  for (int r = 0; r < records; ++r)
    for (int k = 0; k < kStencil; ++k) fill.stencil(r, k) = k % 9 == 0 ? below(3) : below(records);
  fill.entries = HaloView("entries", cells);
  for (int k = 0; k < cells; ++k) {
    HaloEntry& e = fill.entries(k);
    e.dst_cell = k;
    e.dst_block = 0;
    e.kind = below(3) == 0 ? kHaloFromFine : kHaloFromCoarse;
    e.sub = below(1 << D);
    for (int j = 0; j < nf; ++j) e.m[j] = below(records);
    if (k > 0 && below(2) == 0) e.m[0] = fill.entries(k - 1).m[0];
  }
  fill.w = Real(0.5);
  fill.omega = Real(1.6);
  fill.scale_c = Real(0.7);
  fill.scale_f = Real(1.3);
  fill.lev = Real(0.5);
  fill.lev_c = Real(1);
  fill.lev_f = Real(0.25);
  fill.nsc = 2;
  fill.buoy.n = 1;
  for (int a = 0; a < D; ++a) fill.buoy.f0[a] = Real(1e-4 * (a + 1)), fill.buoy.b[0][a] = Real(2e-4 * (a - 1));
  for (int s = 0; s < 2; ++s) fill.omega_s[s] = Real(1.2), fill.scale_sc[s] = Real(0.8), fill.scale_sf[s] = Real(1.2);
  fill.model = model;
  fill.tau_l = Real(0.625);
  fill.tau_lc = Real(0.5625);
  fill.tau_lf = Real(0.75);
  fill.lam_c = fill.lam_f = Real(3.0 / 16);
  FView f[2], h[2][2];
  for (int v = 0; v < 2; ++v) {
    fill.dst = f[v] = FView("f", cells, S::Q, 1);
    for (int s = 0; s < 2; ++s) fill.hdst[s] = h[v][s] = FView("h", cells, SS::Q, 1);
    if (v == 0)
      for (int k = 0; k < cells; ++k) fill(k);
    else
      for (int part = 0; part < 3; ++part) FillCells<S, Real, Fill>{fill, 3, false}(part);
  }
  check<Real>("halo cells, " + name, worst(difference(f[0], f[1]), worst(difference(h[0][0], h[1][0]), difference(h[0][1], h[1][1]))));
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  const auto trt = CollisionModel<double>{Collision::TRT, 3.0 / 16, 0}, mrt = CollisionModel<double>{Collision::MRT, 3.0 / 16, 0},
             les = CollisionModel<double>{Collision::BGK, 3.0 / 16, 0.02},
             first_order = CollisionModel<double>{Collision::TRT, 3.0 / 16, 0.02, 0};
  for (bool boundaries : {false, true})
    for (bool force : {false, true}) rows<D2Q9, double, true, false>("D2Q9 BGK", BgkOnly{}, boundaries, force);
  rows<D2Q9, double, true, true>("D2Q9 TRT", trt, true, true);
  rows<D2Q9, double, true, true>("D2Q9 MRT", mrt, true, true);
  rows<D2Q9, double, true, true>("D2Q9 LES", les, true, true);
  rows<D2Q9, double, true, true>("D2Q9 TRT, LES, force of first order", first_order, true, true);
  rows<D3Q19, double, false, false>("D3Q19 BGK", BgkOnly{}, false, false);
  rows<D3Q27, float, false, false>("D3Q27 BGK, single precision", BgkOnly{}, false, false);
  halo<D2Q9, double>("D2Q9 BGK", BgkOnly{});
  halo<D2Q9, double>("D2Q9 TRT", trt);
  halo<D2Q9, double>("D2Q9 MRT", mrt);
  halo<D2Q9, double>("D2Q9 LES", les);
  halo<D2Q9, double>("D2Q9 TRT, LES, force of first order", first_order);
  halo<D3Q19, double>("D3Q19 BGK", BgkOnly{});
  halo<D3Q27, float>("D3Q27 BGK, single precision", BgkOnly{});
  for (bool boundaries : {false, true}) {
    fluxes<D2Q9, double>("D2Q9", boundaries);
    fluxes<D3Q19, double>("D3Q19", boundaries);
    fluxes<D3Q27, double>("D3Q27", boundaries);
  }
  std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
