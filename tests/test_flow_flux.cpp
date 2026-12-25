// The flow step with the mass flux of its links in the same kernel (flow_flux.hpp) gives what the
// two kernels give one after the other: the populations of StreamCollide and the sums of link_flux().
// The cells beside a boundary keep their sums, for the kernel with the rules of boundaries. Random
// populations; a box with walls, one of them moving, and a body, and a periodic box; 2D and 3D, both
// precisions, CPU and GPU.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/flow_flux.hpp"
#include "lattiflow/detail/scalar.hpp"
#include "lattiflow/detail/weno_scalar.hpp"

namespace {

using namespace lattiflow::detail;
using lattiflow::CellId;

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

template <class View>
double largest_difference(const View& a, const View& b) {
  const auto p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
  const auto q = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, b);
  double most = 0;
  for (std::size_t i = 0; i < p.span(); ++i)
    most = std::fmax(most, std::fabs(double(p.data()[i]) - double(q.data()[i])));
  return most;
}

template <class S, class Real, class Exec, bool Walls>
void same_step(const char* lattice) {
  using Device = Kokkos::Device<Exec, typename Exec::memory_space>;
  using Layout = typename Exec::array_layout;
  using CView = Kokkos::View<Real***, Layout, Device>;
  using FView = Kokkos::View<Real****, Layout, Device>;
  using Flags = Kokkos::View<CellId***, Layout, Device>;
  using Table = Kokkos::View<BcEntry<Real>*, Device>;
  using LinkIdx = Kokkos::View<int***, Layout, Device>;
  using LinkQ = Kokkos::View<float**, Kokkos::LayoutRight, Device>;
  using SS = std::conditional_t<S::dim == 2, D2Q5, D3Q7>;
  using Scalars = LatticeScalarsOnly<ScalarSetBase<SS, Real, FView, CView>, Real, CView>;
  using Ids = std::conditional_t<Walls, Flags, FluidIds>;
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  constexpr int D = S::dim;
  const int nx = 17, ny = 12, nz = D == 3 ? 11 : 1, cells = nx * ny * nz;

  FView f("f", nx, ny, nz, S::Q), g("g", nx, ny, nz, S::Q), g2("g2", nx, ny, nz, S::Q);
  FView js("js", nx, ny, nz, D), js2("js2", nx, ny, nz, D);
  Flags flags("flags", nx, ny, nz), inner("inner", nx, ny, nz);
  std::mt19937 gen(5);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  auto hf = Kokkos::create_mirror_view(f);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z)
        for (int i = 0; i < S::Q; ++i)
          hf(x, y, z, i) = Real(feq<S, double>(i, 1.0, 0.05, -0.03, 0.02 * (D - 2)) * (1 + 0.05 * unit(gen)));
  Kokkos::deep_copy(f, hf);
  Table table("table", 3);
  auto t = Kokkos::create_mirror_view(table);
  for (int i = 0; i < 3; ++i) t(i) = BcEntry<Real>{};
  t(2).ux = Real(0.05);
  Kokkos::deep_copy(table, t);
  int fluid = cells;
  if (Walls) {
    auto ids = Kokkos::create_mirror_view(flags);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)
        for (int z = 0; z < nz; ++z)
          ids(x, y, z) = y == 0 ? 1 : (y == ny - 1 ? 2 : (x == 6 && y == 5 && (D == 2 || z == 4) ? 1 : 0));
    Kokkos::deep_copy(flags, ids);
    Kokkos::parallel_reduce("inner", Range(0, cells), KOKKOS_LAMBDA(const index_t idx, int& n) {
      int x, y, z;
      cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
      inner(x, y, z) = fv_near_boundary<S>([&](const int(&o)[3]) {
        return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
      }) ? CellId(1) : flags(x, y, z);
      n += !is_boundary(inner(x, y, z));
    }, fluid);
  }
  Ids ids{};
  if constexpr (Walls) ids = flags;
  // plain BGK: the collision model does not matter here
  using Flow = StreamCollide<S, Real, FView, Ids, Table, NoForcing, Scalars, LinkIdx, LinkQ, Walls, false,
                             BgkOnly, false, Ids>;
  const auto flow = [&](const FView& out) {
    return Flow{f, out, ids, table, NoForcing(0), Scalars{}, LinkIdx{}, LinkQ{}, Real(1.7), nx, ny, nz, {}, FView{}, ids};
  };
  // two kernels, twice: the second adds to the sums of the first
  Kokkos::parallel_for("flow", Range(0, cells), flow(g));
  Kokkos::deep_copy(js, Real(7));
  Kokkos::deep_copy(js2, Real(7));
  for (int step = 0; step < 2; ++step) {
    Kokkos::parallel_for("links", Range(0, cells), KOKKOS_LAMBDA(const index_t idx) {
      int x, y, z;
      cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
      if (Walls && is_boundary(inner(x, y, z))) return;
      const auto id = [&](const int(&)[3]) { return CellId(0); };
      const auto pop = [&](const int(&o)[3], int i) {
        return f(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz), i);
      };
      for (int a = 0; a < D; ++a) {
        const Real J = link_flux<S, Real, false>(a, id, pop, table, Real(0), Real(1));
        js(x, y, z, a) = step == 0 ? J : js(x, y, z, a) + J;
      }
    });
    Kokkos::parallel_for("both", Range(0, cells),
                         FlowAndFlux<S, Real, Flow, FView, Flags>{flow(g2), js2, Walls ? inner : Flags(), step == 0});
  }
  Kokkos::fence();
  const double eps = sizeof(Real) == 8 ? 2.3e-16 : 1.2e-7, df = largest_difference(g, g2), dj = largest_difference(js, js2);
  char what[200];
  std::snprintf(what, sizeof what, "%s %s, %s, flux of %d of %d cells: largest difference of the populations %.1e, of the flux %.1e",
                lattice, sizeof(Real) == 8 ? "double" : "single", Walls ? "walls" : "periodic", fluid, cells, df, dj);
  check(df <= 2 * eps && dj <= eps && fluid > cells / 5, what);
}

template <class Exec>
void all_steps() {
  std::printf("== %s ==\n", Exec::name());
  same_step<D2Q9, double, Exec, false>("D2Q9");
  same_step<D2Q9, double, Exec, true>("D2Q9");
  same_step<D3Q19, double, Exec, false>("D3Q19");
  same_step<D3Q19, double, Exec, true>("D3Q19");
  same_step<D2Q9, float, Exec, true>("D2Q9");
  same_step<D3Q19, float, Exec, true>("D3Q19");
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  all_steps<Kokkos::DefaultHostExecutionSpace>();
  if constexpr (!std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>)
    all_steps<Kokkos::DefaultExecutionSpace>();
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures != 0;
}
