// The two forms of one stage of a finite-volume scalar (weno_inner.hpp) give the same values:
// the short form with the cells near boundaries on a list, and the full form (ScalarStage) on all
// cells. Random values, mass fluxes and densities in a box with walls at both ends of one axis, an
// inlet with a profile and an outlet at the ends of another, and a body; every kind of face
// values, a sponge layer, a source per cell, one from the flow and a part of a window; 2D and 3D,
// both precisions, CPU and GPU. The forms may differ by round-off, where the compiler fuses a
// product and a sum in only one of them. Also: the stages of the uniform solver do take the short
// form on a GPU, also with an eddy diffusivity and with bounds (whose sums are compared too), and a stage
// with an option that the short form does not know does not.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/uniform/weno_inner.hpp"

#include "worst.hpp"

namespace {

using namespace lattiflow::detail;
using lattiflow::CellId;

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// bounds: the stage 0 or 1 of a scalar with bounds, -1: without
template <class S, class Real, class Exec, bool kEddy = false, class Faces>
void same_values(const Faces& faces, const char* name, bool boundaries, int bounds = -1) {
  using Device = Kokkos::Device<Exec, typename Exec::memory_space>;
  using Layout = typename Exec::array_layout;
  using CView = Kokkos::View<Real***, Layout, Device>;
  using FView = Kokkos::View<Real****, Layout, Device>;
  using RView = Kokkos::View<double***, Kokkos::LayoutRight, Device>;
  using Flags = Kokkos::View<CellId***, Layout, Device>;
  using Table = Kokkos::View<BcEntry<Real>*, Device>;
  using List = Kokkos::View<index_t*, Device>;
  constexpr int D = S::dim;
  const int nx = 19, ny = 14, nz = D == 3 ? 13 : 1;

  std::mt19937 gen(7);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const auto field = [&](const auto& view, double lo, double hi) {
    auto h = Kokkos::create_mirror_view(view);
    for (std::size_t i = 0; i < h.span(); ++i) h.data()[i] = lo + (hi - lo) * unit(gen);
    Kokkos::deep_copy(view, h);
  };
  Flags flags("flags", nx, ny, nz), marks;
  auto ids = Kokkos::create_mirror_view(flags);
  if (boundaries)
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z) {
          const bool body = std::abs(x - 9) <= 1 && std::abs(y - 6) <= 1 && (D == 2 || std::abs(z - 6) <= 1);
          ids(x, y, z) = y == 0 ? 1 : (y == ny - 1 ? 2 : (body ? 3 : (x == 0 ? 4 : (x == nx - 1 ? 5 : 0))));
        }
  Kokkos::deep_copy(flags, ids);

  // a wall with zero flux, one with a value that moves, a body with a value, an inlet with a profile, an outlet
  Table table("table", 6);
  auto t = Kokkos::create_mirror_view(table);
  for (int i = 0; i < 6; ++i) t(i) = BcEntry<Real>{};
  t(2).ux = Real(0.05), t(2).uy = Real(0.01), t(2).scalar_type[1] = kScValue, t(2).scalar_value[1] = Real(0.7);
  t(3).scalar_type[1] = kScValue, t(3).scalar_value[1] = Real(0.2);
  t(4).ux = Real(0.1), t(4).profile = true, t(4).amp = Real(0.8), t(4).scalar_type[1] = kScValue, t(4).scalar_value[1] = 1;
  t(5).type = kBcPressure, t(5).scalar_type[1] = kScOutflow;
  Kokkos::deep_copy(table, t);

  ScalarStage<Faces, Real, CView, FView, RView, Flags, Table, FView,
              std::conditional_t<kEddy, FvEddy<Real, CView>, FvNoEddy>> st;
  st.faces = faces;
  st.c0 = CView("c0", nx, ny, nz), st.c = CView("c", nx, ny, nz);
  st.js = FView("js", nx, ny, nz, D), st.bc_u = FView("bc_u", nx, ny, nz, 3);
  st.r0 = RView("r0", nx, ny, nz), st.r1 = RView("r1", nx, ny, nz);
  st.ex = CView("ex", nx, ny, nz), st.q = CView("q", nx, ny, nz);
  st.sig = CView("sig", nx, ny, nz), st.tf = CView("tf", nx, ny, nz);
  field(st.c0, 0, 1), field(st.c, 0, 1), field(st.js, -0.2, 0.2), field(st.bc_u, 0, 0.1);
  field(st.r0, 0.95, 1.05), field(st.r1, 0.95, 1.05), field(st.q, -0.01, 0.01), field(st.sig, 0, 0.1), field(st.tf, 0, 1);
  // as fv_exchange() leaves it: mass through boundaries only beside one
  field(st.ex, -0.01, 0.01);
  auto ex = Kokkos::create_mirror_view(st.ex);
  Kokkos::deep_copy(ex, st.ex);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        bool beside = false;
        for (int k = 0; k < (D == 3 ? 27 : 9); ++k)
          beside |= is_boundary(ids(wrap(x + k % 3 - 1, nx), wrap(y + k / 3 % 3 - 1, ny),
                                    D == 3 ? wrap(z + k / 9 - 1, nz) : 0));
        if (!beside) ex(x, y, z) = 0;
      }
  Kokkos::deep_copy(st.ex, ex);
  st.flags = flags, st.table = table;
  st.n[0] = nx, st.n[1] = ny, st.n[2] = nz;
  st.dim = D, st.s = 1;
  st.dt = Real(2.5), st.D = Real(0.004), st.rate = Real(0.001);
  st.g[0] = Real(0.01), st.g[1] = Real(-0.02), st.g[2] = Real(D == 3 ? 0.03 : 0);
  st.part.from = 0.25, st.part.size = 0.5, st.face = 2;
  st.rk = fv_rk<Real>(bounds == 0 ? 0 : 1, 3);
  if constexpr (kEddy) {
    st.eddy.sum = CView("nu_t", nx, ny, nz), st.eddy.share = Real(0.6);
    field(st.eddy.sum, 0, 0.02);
  }
  FView full_sums, brief_sums;
  if (bounds >= 0) {
    st.weight = Real(1.0 / 6);
    full_sums = FView("full_sums", nx, ny, nz, D + 1), brief_sums = FView("brief_sums", nx, ny, nz, D + 1);
    field(full_sums, -0.1, 0.1);
    Kokkos::deep_copy(brief_sums, full_sums);
  }

  const CView full("full", nx, ny, nz), brief("brief", nx, ny, nz);
  st.out = full, st.anti = full_sums;
  Kokkos::parallel_for("full", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}), st);
  List list;
  if (boundaries) {
    marks = Flags("marks", nx, ny, nz);
    list = fv_rule_cells<S, Exec, List>(flags, marks);
  }
  Kokkos::deep_copy(brief, Real(-1));
  st.out = brief, st.anti = brief_sums;
  run_short_form<D, Exec>("brief", st, marks, list);
  Kokkos::fence();

  double most = 0;
  int differ = 0;
  const auto compare = [&](const auto& u, const auto& v) {
    const auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, u);
    const auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, v);
    for (std::size_t i = 0; i < a.span(); ++i) {
      most = worst(most, std::fabs(double(a.data()[i]) - double(b.data()[i])));
      differ += a.data()[i] != b.data()[i];
    }
  };
  compare(full, brief);
  if (bounds >= 0) compare(full_sums, brief_sums);
  const double eps = sizeof(Real) == 8 ? 2.3e-16 : 1.2e-7;
  char what[200];
  std::snprintf(what, sizeof what, "%dD %s, %s%s%s, %s, %d of %d cells on the list: largest difference %.1e, in %d cells",
                D, sizeof(Real) == 8 ? "double" : "single", name, kEddy ? ", eddy diffusivity" : "",
                bounds < 0 ? "" : bounds == 0 ? ", bounds, first stage" : ", bounds, second stage",
                boundaries ? "boundaries" : "periodic", int(list.extent(0)), nx * ny * nz, most, differ);
  check(most <= 8 * eps, what);
  if (boundaries)
    check(int(list.extent(0)) > 0 && int(list.extent(0)) < nx * ny * nz / 1.05, "the list holds a part of the cells");
}

// ScalarStage with the views of the uniform solver: known to the short form, which a GPU then takes
// for every box of 3 cells or more along each axis. If this fails, ScalarStage has a new member: the
// results stay right, but the steps on a GPU take two to three times as long; see fv_known_members().
template <class Faces, class Exec>
void takes_short_form(const char* name) {
  ScalarStage<Faces, double, Kokkos::View<double***, Exec>, Kokkos::View<double****, Exec>,
              Kokkos::View<double***, Exec>, Kokkos::View<CellId***, Exec>,
              Kokkos::View<BcEntry<double>*, Exec>, Kokkos::View<double****, Exec>> st;
  check(fv_known_members<decltype(st)>(), std::string("the short form knows every option of the stage, ") + name);
  st.n[0] = 3, st.n[1] = 8, st.n[2] = 1, st.dim = 2;
  check(fv_short_form<Exec>(st) == !kOnCpu<Exec>, std::string(kOnCpu<Exec> ? "a CPU does not take" : "a GPU takes") + " it");
  st.n[0] = 2;
  check(!fv_short_form<Exec>(st), "not with fewer than 3 cells along an axis");
  st.n[0] = 3, st.anti = decltype(st.anti)("anti", 3, 8, 1, 3);
  check(fv_short_form<Exec>(st) == !kOnCpu<Exec>, "the same for a scalar with bounds");
  ScalarStage<Faces, double, Kokkos::View<double***, Exec>, Kokkos::View<double****, Exec>,
              Kokkos::View<double***, Exec>, Kokkos::View<CellId***, Exec>,
              Kokkos::View<BcEntry<double>*, Exec>, Kokkos::View<double****, Exec>,
              FvEddy<double, Kokkos::View<double***, Exec>>> eddy;
  eddy.n[0] = 3, eddy.n[1] = 8, eddy.n[2] = 1, eddy.dim = 2;
  check(fv_short_form<Exec>(eddy) == !kOnCpu<Exec>, "the same with an eddy diffusivity");
}
struct OneMore {  // than the short form knows
  int a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z, aa, bb, cc;
};

template <class Exec>
void all_forms() {
  using lattiflow::ScalarScheme;
  std::printf("== %s ==\n", Exec::name());
  takes_short_form<WenoFaces, Exec>("Weno5");
  takes_short_form<MusclFaces, Exec>("Muscl");
  for (bool boundaries : {false, true}) {
    same_values<D2Q9, double, Exec>(WenoFaces{}, "Weno5", boundaries);
    same_values<D3Q19, double, Exec>(WenoFaces{}, "Weno5", boundaries);
    same_values<D2Q9, float, Exec>(WenoFaces{}, "Weno5", boundaries);
    same_values<D3Q19, float, Exec>(WenoFaces{}, "Weno5", boundaries);
    for (int bounds : {-1, 0, 1}) {
      same_values<D2Q9, double, Exec, true>(WenoFaces{}, "Weno5", boundaries, bounds);
      same_values<D3Q19, double, Exec, true>(MusclFaces{ScalarScheme::Muscl}, "Muscl", boundaries, bounds);
      same_values<D3Q19, float, Exec, true>(WenoFaces{}, "Weno5", boundaries, bounds);
    }
    for (int bounds : {0, 1}) {
      same_values<D2Q9, float, Exec>(WenoFaces{}, "Weno5", boundaries, bounds);
      same_values<D3Q19, double, Exec>(WenoFaces{}, "Weno5", boundaries, bounds);
    }
    for (auto s : {ScalarScheme::Muscl, ScalarScheme::MusclMinmod, ScalarScheme::Upwind3, ScalarScheme::Upwind1,
                   ScalarScheme::Centered2}) {
      same_values<D2Q9, double, Exec>(MusclFaces{s}, fv_name(s).c_str() + 14, boundaries);
      same_values<D3Q19, double, Exec>(MusclFaces{s}, fv_name(s).c_str() + 14, boundaries);
      same_values<D3Q19, float, Exec>(MusclFaces{s}, fv_name(s).c_str() + 14, boundaries);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  using Host = Kokkos::DefaultHostExecutionSpace;
  check(!fv_known_members<OneMore>(), "a stage with one more takes the full form");
  all_forms<Host>();
  if constexpr (!std::is_same_v<Kokkos::DefaultExecutionSpace, Host>) all_forms<Kokkos::DefaultExecutionSpace>();
  std::printf("%s\n", failures ? "FAILED" : "all passed");
  return failures ? 1 : 0;
}
