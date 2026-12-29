// lattiflow_cavity: 2D lid-driven cavity, compared with Ghia, Ghia & Shin (1982).
//
//   lattiflow_cavity --re 100 --n 128 --steps 100000 --device gpu
//
// Prints the u-velocity on the vertical centre line next to the reference
// values (available for Re = 100, 400, 1000) and writes it to cavity_u.csv.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/vtk.hpp"

namespace {

// Ghia et al. (1982), Table I: (y, u/U) on the vertical centre line.
const std::map<int, std::vector<std::pair<double, double>>> kGhia = {
    {100,
     {{1.0000, 1.00000},  {0.9766, 0.84123},  {0.9688, 0.78871},  {0.9609, 0.73722},
      {0.9531, 0.68717},  {0.8516, 0.23151},  {0.7344, 0.00332},  {0.6172, -0.13641},
      {0.5000, -0.20581}, {0.4531, -0.21090}, {0.2813, -0.15662}, {0.1719, -0.10150},
      {0.1016, -0.06434}, {0.0703, -0.04775}, {0.0625, -0.04192}, {0.0547, -0.03717},
      {0.0000, 0.00000}}},
    {400,
     {{1.0000, 1.00000},  {0.9766, 0.75837},  {0.9688, 0.68439},  {0.9609, 0.61756},
      {0.9531, 0.55892},  {0.8516, 0.29093},  {0.7344, 0.16256},  {0.6172, 0.02135},
      {0.5000, -0.11477}, {0.4531, -0.17119}, {0.2813, -0.32726}, {0.1719, -0.24299},
      {0.1016, -0.14612}, {0.0703, -0.10338}, {0.0625, -0.09266}, {0.0547, -0.08186},
      {0.0000, 0.00000}}},
    {1000,
     {{1.0000, 1.00000},  {0.9766, 0.65928},  {0.9688, 0.57492},  {0.9609, 0.51117},
      {0.9531, 0.46604},  {0.8516, 0.33304},  {0.7344, 0.18719},  {0.6172, 0.05702},
      {0.5000, -0.06080}, {0.4531, -0.10648}, {0.2813, -0.27805}, {0.1719, -0.38289},
      {0.1016, -0.29730}, {0.0703, -0.22220}, {0.0625, -0.20196}, {0.0547, -0.18109},
      {0.0000, 0.00000}}},
};

}  // namespace

int main(int argc, char** argv) {
  int N = 128, re = 100;
  long steps = -1;
  double U = 0.1;
  std::string vtk_prefix;
  lattiflow::Config cfg;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value after " + a);
        return argv[++i];
      };
      if (a == "--n") N = std::stoi(value());
      else if (a == "--re") re = std::stoi(value());
      else if (a == "--u") U = std::stod(value());
      else if (a == "--steps") steps = std::stol(value());
      else if (a == "--device") cfg.device = lattiflow::parse_device(value());
      else if (a == "--precision") cfg.precision = lattiflow::parse_precision(value());
      else if (a == "--vtk") vtk_prefix = value();
      else if (a == "-h" || a == "--help") {
        std::cout << "usage: lattiflow_cavity [--re 100|400|1000] [--n N] [--u lid_speed]\n"
                     "                    [--steps S] [--device cpu|gpu] [--precision ...]\n"
                     "                    [--vtk PREFIX]   write PREFIX.pvd + PREFIX_*.vti\n";
        return 0;
      } else if (a.rfind("--kokkos", 0) != 0)
        throw std::invalid_argument("unknown option " + a);
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 2;
  }
  // Default run length: 100 lid passes (L / U each).
  if (steps < 0) steps = long(100.0 * N / U);

  lattiflow::ScopeGuard kokkos(argc, argv);
  try {
    cfg.lattice = lattiflow::Lattice::D2Q9;
    cfg.nx = cfg.ny = N + 2;  // fluid cells 1..N, walls/lid around them
    cfg.tau = 0.5 + 3.0 * U * N / re;
    auto sim = lattiflow::make_solver(cfg);
    std::printf("cavity Re %d, %dx%d, lid %.3f, tau %.4f, %ld steps on %s (%s, %s)\n", re, N, N,
                U, cfg.tau, steps, lattiflow::to_string(sim->config().device).c_str(),
                sim->backend().c_str(), lattiflow::to_string(sim->config().precision).c_str());

    const auto wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
    const auto lid = sim->add_boundary({lattiflow::BoundaryType::Wall, {U, 0.0, 0.0}});
    const int n = N + 2;
    auto at = [&](int x, int y) { return std::size_t(x) * n + y; };
    // Lid over the fluid columns only; both top corners stay stationary wall,
    // so the moving-wall mass terms cancel exactly and mass is conserved.
    std::vector<lattiflow::CellId> ids(std::size_t(n) * n, lattiflow::kFluid);
    for (int i = 1; i <= N; ++i) ids[at(i, n - 1)] = lid;
    for (int i = 0; i < n; ++i) ids[at(0, i)] = ids[at(n - 1, i)] = ids[at(i, 0)] = wall;
    sim->set_geometry(ids);
    const double mass0 = sim->total_mass();

    // Run in chunks and report how much the centre-line profile still changes.
    // u on the line x = 1/2: the mean of the two columns next to it. With an odd N the line goes
    // through column m: this one and half of its two neighbours.
    auto centre = [&]() {
      const auto u = sim->velocity();
      std::vector<double> c(N);
      const int m = (N + 1) / 2;
      for (int y = 1; y <= N; ++y)
        c[y - 1] = (N % 2 ? 0.25 * (u[at(m - 1, y)] + 2 * u[at(m, y)] + u[at(m + 1, y)])
                          : 0.5 * (u[at(m, y)] + u[at(m + 1, y)])) / U;
      return c;
    };
    std::vector<double> prev = centre();
    const long chunk = std::max(1L, steps / 10);
    // Grid points at the cell centres of the unit cavity: x = (i - 0.5) / N.
    lattiflow::VtkOptions vtk_opt;
    vtk_opt.pressure = true;
    vtk_opt.spacing = {1.0 / N, 1.0 / N, 1.0 / N};
    vtk_opt.origin = {-0.5 / N, -0.5 / N, 0.0};
    lattiflow::VtkSeries series(vtk_prefix.empty() ? "unused" : vtk_prefix, vtk_opt, U / N);
    if (!vtk_prefix.empty()) series.write(*sim);
    double total_time = 0;
    for (long done = 0; done < steps; done += chunk) {
      const int s = int(std::min(chunk, steps - done));
      sim->run(s);
      total_time += sim->last_run_seconds();
      const auto now = centre();
      double change = 0;
      for (int k = 0; k < N; ++k) change = std::max(change, std::abs(now[k] - prev[k]));
      prev = now;
      std::printf("  step %8lld  max change of centre-line u/U %.2e  (%.0f MLUPS)\n",
                  sim->time_step(), change, sim->last_mlups());
      if (!vtk_prefix.empty()) series.write(*sim);
    }
    if (!vtk_prefix.empty())
      std::printf("wrote %zu VTK snapshots; open %s in ParaView\n", series.size(),
                  series.pvd_path().c_str());

    // Compare with Ghia (linear interpolation between cell centres).
    auto sample = [&](double y) {
      const double yc = y * N - 0.5;  // index into prev (cell k centred at (k+0.5)/N)
      if (yc <= 0) return prev[0] * (y * N) / 0.5;  // to the wall (u=0)
      if (yc >= N - 1) return prev[N - 1] + (1.0 - prev[N - 1]) * (yc - (N - 1)) / 0.5;
      const int k = int(yc);
      const double t = yc - k;
      return (1 - t) * prev[k] + t * prev[k + 1];
    };
    if (FILE* csv = std::fopen("cavity_u.csv", "w")) {
      std::fprintf(csv, "y,u_over_U\n");
      for (int k = 0; k < N; ++k) std::fprintf(csv, "%.6f,%.8f\n", (k + 0.5) / N, prev[k]);
      std::fclose(csv);
    }

    auto it = kGhia.find(re);
    if (it != kGhia.end()) {
      double max_err = 0;
      std::printf("\n     y      Ghia      LattiFlow\n");
      for (const auto& [y, ug] : it->second) {
        const double un = sample(y);
        max_err = std::max(max_err, std::abs(un - ug));
        std::printf("  %.4f  %+.5f  %+.5f\n", y, ug, un);
      }
      std::printf("max |u - u_Ghia| / U = %.4f\n", max_err);
    }
    std::printf("mass drift %.2e\n", std::abs(sim->total_mass() - mass0) / mass0);
    std::printf("wrote cavity_u.csv; %.2f s of solver time\n", total_time);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
