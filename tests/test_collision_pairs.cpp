// The collision with two opposite directions at a time (CollisionModel::collide_pairs in
// collision.hpp: TRT, BGK with the Smagorinsky model, and MRT on a GPU) gives the populations of
// the textbook form, feq() and guo_force() of every direction put into relax(), to round-off; also
// the density, the sum over the directions, and the eddy viscosity that a scalar gets. MRT on a CPU
// is the textbook form itself. Random populations, velocities and forces; every lattice, with and
// without the eddy viscosity, a porosity, both precisions, CPU and GPU.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/cell/collision.hpp"

#include "worst.hpp"

namespace {

using namespace lattiflow::detail;
using lattiflow::Collision;

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

template <class S, class Real, class Exec, bool Force>
void same_populations(const char* lattice, Collision kind, double cs2, double inv_eps, double second = 1) {
  using View = Kokkos::View<Real**, Kokkos::LayoutRight, Exec>;
  const int cells = 4000;
  View f("f", cells, S::Q), state("state", cells, 7), pairs("pairs", cells, S::Q), sums("sums", cells, S::Q);
  View nu_t("nu_t", cells, 2);  // the eddy viscosity of both, which a scalar uses
  auto hf = Kokkos::create_mirror_view(f);
  auto hs = Kokkos::create_mirror_view(state);
  std::mt19937 gen(11);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  for (int n = 0; n < cells; ++n) {
    double v[7] = {1 + 0.05 * unit(gen)};  // rho, u, F
    for (int k = 0; k < S::dim; ++k) v[1 + k] = 0.1 * unit(gen), v[4 + k] = 1e-3 * unit(gen);
    for (int k = 0; k < 7; ++k) hs(n, k) = Real(v[k]);
    for (int i = 0; i < S::Q; ++i)
      hf(n, i) = Real(feq<S, double>(i, v[0], v[1], v[2], v[3]) * (1 + 0.05 * unit(gen)));
  }
  Kokkos::deep_copy(f, hf);
  Kokkos::deep_copy(state, hs);
  const CollisionModel<Real> model{kind, Real(3.0 / 16.0), Real(cs2), Real(second)};
  const Real omega = Real(1.0 / 0.52), k = Real(inv_eps);
  Kokkos::parallel_for("collide", Kokkos::RangePolicy<Exec>(0, cells), KOKKOS_LAMBDA(const int n) {
    Real g[S::Q], eq[S::Q], F[S::Q];
    for (int i = 0; i < S::Q; ++i) g[i] = f(n, i);
    const Real rho = state(n, 0), ux = state(n, 1), uy = state(n, 2), uz = state(n, 3);
    const Real fx = state(n, 4), fy = state(n, 5), fz = state(n, 6);
    model.template collide<S, Force>(g, omega, rho, ux, uy, uz, fx, fy, fz, k,
                                     [&](int i, Real v) { pairs(n, i) = v; }, &nu_t(n, 0));
    for (int i = 0; i < S::Q; ++i) {
      eq[i] = feq<S>(i, rho, ux, uy, uz, k);
      F[i] = Force ? guo_force<S>(i, ux, uy, uz, fx, fy, fz, model.second * k) : Real(0);
    }
    const Real wp =
        model.cs2 > 0 ? smagorinsky_omega<S>(g, eq, F, omega, rho, model.cs2, &nu_t(n, 1)) : omega;
    model.template relax<S>(g, eq, F, wp, [&](int i, Real v) { sums(n, i) = v; });
  });
  const auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pairs);
  const auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sums);
  const auto nu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, nu_t);
  double most = 0, mass = 0, seen = 0;
  for (int n = 0; n < cells; ++n) {
    double m[2] = {0, 0};
    for (int i = 0; i < S::Q; ++i) {
      most = worst(most, std::fabs(double(a(n, i)) - double(b(n, i))));
      m[0] += double(a(n, i)), m[1] += double(b(n, i));
    }
    mass = worst(mass, std::fabs(m[0] - m[1]));
    most = worst(most, std::fabs(double(nu(n, 0)) - double(nu(n, 1))));
    seen = std::fmax(seen, double(nu(n, 1)));
  }
  const double eps = sizeof(Real) == 8 ? 2.3e-16 : 1.2e-7;
  char what[220];
  std::snprintf(what, sizeof what, "%s %s, %s%s, %s force%s, 1/eps = %.1f: largest difference %.1e, of the density %.1e",
                lattice, sizeof(Real) == 8 ? "double" : "single", kind == Collision::BGK ? "BGK" : (kind == Collision::TRT ? "TRT" : "MRT"),
                cs2 > 0 ? " with eddy viscosity" : "", Force ? "with" : "without", second == 0 ? " of first order" : "",
                inv_eps, most, mass);
  check(most <= 4 * eps && mass <= 8 * eps && (seen > 0) == (cs2 > 0), what);
}

template <class S, class Exec>
void all_models(const char* lattice) {
  const auto both = [&]<class Real>(Real) {
    same_populations<S, Real, Exec, true>(lattice, Collision::TRT, 0.0, 1.0);
    same_populations<S, Real, Exec, true>(lattice, Collision::TRT, 0.01, 1.0);
    same_populations<S, Real, Exec, true>(lattice, Collision::BGK, 0.01, 1.0);
    same_populations<S, Real, Exec, true>(lattice, Collision::TRT, 0.01, 2.5);
    same_populations<S, Real, Exec, true>(lattice, Collision::TRT, 0.01, 2.5, 0.0);
    same_populations<S, Real, Exec, true>(lattice, Collision::BGK, 0.0, 1.0, 0.0);
    same_populations<S, Real, Exec, false>(lattice, Collision::TRT, 0.01, 1.0);
    if constexpr (MrtBasis<S>::defined) {
      same_populations<S, Real, Exec, true>(lattice, Collision::MRT, 0.0, 1.0);
      same_populations<S, Real, Exec, true>(lattice, Collision::MRT, 0.01, 2.5);
      same_populations<S, Real, Exec, true>(lattice, Collision::MRT, 0.01, 1.0, 0.0);
      same_populations<S, Real, Exec, false>(lattice, Collision::MRT, 0.0, 1.0);
    }
  };
  both(double{});
  both(float{});
}

template <class Exec>
void all_lattices() {
  std::printf("== %s ==\n", Exec::name());
  all_models<D2Q9, Exec>("D2Q9");
  all_models<D3Q19, Exec>("D3Q19");
  all_models<D3Q19C, Exec>("D3Q19, corrected");
  all_models<D3Q27, Exec>("D3Q27");
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  all_lattices<Kokkos::DefaultHostExecutionSpace>();
  if constexpr (!std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>)
    all_lattices<Kokkos::DefaultExecutionSpace>();
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures != 0;
}
