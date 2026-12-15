// Runnable checks of the MPI guide (docs/mpi-guide.md). Run with mpirun:
//
//   mpirun -n P --bind-to none mpi_checks <mode> [args] [--device cpu|gpu] [Kokkos args]
//
// Modes
//   equality                  five cases, each also run on one device in the same
//                             process; prints the largest differences (§7.1)
//   halo                      a scalar pulse carried across the slab cuts in +x and
//                             in -x, compared with one device (§7.2)
//   save <file> <steps>       run the restart case, write its populations (§7.3)
//   restart <file> <steps>    read them, run on, compare with an uninterrupted
//                             one-device run of save-steps + steps (§7.3)
//   scaling <n> <steps>       D3Q19, periodic n^3 box: seconds and MLUPS (§7.4)
//   limits                    which calls throw with MPI, and two traps (§7.5)
//
// Every rank prints nothing; rank 0 prints the results. Exit code 1 if a
// check fails.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "lattiflow/vtk.hpp"

namespace {

using lattiflow::CellId;
using lattiflow::Config;
using lattiflow::Solver;

int rank = 0, nranks = 1, failures = 0;
lattiflow::Device device = lattiflow::Device::CPU;
MPI_Comm world = MPI_COMM_WORLD;

// Largest |a - b|; NaN if any difference is NaN (std::max would drop it).
double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return INFINITY;
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (std::isnan(d)) return NAN;
    m = std::max(m, d);
  }
  return m;
}

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    if (rank == 0) std::printf("  FAIL: %s\n", what.c_str());
  }
}

std::size_t at(int x, int y, int z, int ny, int nz) { return (std::size_t(x) * ny + y) * nz + z; }

// ---- the cases of the equality check -----------------------------------------

// 2D channel: velocity inlet (scalar value 1) at x = 0, pressure outlet (scalar
// outflow) at x = nx - 1, walls in y, a square block of wall cells that
// straddles the cut between ranks, a passive scalar; TRT.
Config channel2d_cfg() {
  Config c;
  c.lattice = lattiflow::Lattice::D2Q9;
  c.nx = 61;  // 2 ranks: 31 + 30 planes, cut at x = 31; 4 ranks: 16, 15, 15, 15
  c.ny = 24;
  c.tau = 0.7;
  c.collision = lattiflow::Collision::TRT;
  return c;
}
void channel2d(Solver& s) {
  const auto [nx, ny, nz] = s.shape();
  lattiflow::Boundary in{lattiflow::BoundaryType::Velocity, {0.05, 0, 0}};
  in.scalar_bc[0] = lattiflow::ScalarBC::Value;
  in.scalar_value[0] = 1.0;
  lattiflow::Boundary out{lattiflow::BoundaryType::Pressure};
  out.density = 1.0;  // scalar: Auto = Outflow
  const CellId wall = s.add_boundary({lattiflow::BoundaryType::Wall});
  const CellId inlet = s.add_boundary(in), outlet = s.add_boundary(out);
  std::vector<CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x) ids[at(x, 0, 0, ny, 1)] = ids[at(x, ny - 1, 0, ny, 1)] = wall;
  for (int y = 1; y < ny - 1; ++y) {
    ids[at(0, y, 0, ny, 1)] = inlet;
    ids[at(nx - 1, y, 0, ny, 1)] = outlet;
  }
  for (int x = 28; x <= 33; ++x)  // block across the cut at x = 31
    for (int y = 9; y <= 14; ++y) ids[at(x, y, 0, ny, 1)] = wall;
  s.set_geometry(ids);
  s.add_scalar(0.02);
  s.set_uniform(1.0, 0.05, 0.0);
}

// Couette flow between walls at x = 0 (moving in y) and x = nx - 1, no force,
// no scalar: on 4 ranks the two middle slabs have no boundary cell, so they run
// the fast periodic kernel while the outer slabs run the general one.
Config couette_cfg() {
  Config c;
  c.lattice = lattiflow::Lattice::D2Q9;
  c.nx = 40;
  c.ny = 16;
  c.tau = 0.8;
  return c;
}
void couette(Solver& s) {
  const auto [nx, ny, nz] = s.shape();
  const CellId lid = s.add_boundary({lattiflow::BoundaryType::Wall, {0, 0.05, 0}});
  const CellId wall = s.add_boundary({lattiflow::BoundaryType::Wall});
  std::vector<CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
  for (int y = 0; y < ny; ++y) {
    ids[at(0, y, 0, ny, 1)] = lid;
    ids[at(nx - 1, y, 0, ny, 1)] = wall;
  }
  s.set_geometry(ids);
}

// 3D duct (D3Q19, MRT + Smagorinsky LES): walls in y and z, body force in x
// (normal to the cuts), a porous block across the cut, a buoyant scalar with a
// hot and a cold wall.
Config duct3d_cfg() {
  Config c;
  c.lattice = lattiflow::Lattice::D3Q19;
  c.nx = 30;  // 2 ranks: cut at 15; 4 ranks: 8, 8, 7, 7 (cuts at 8, 16, 23)
  c.ny = 12;
  c.nz = 10;
  c.tau = 0.6;
  c.collision = lattiflow::Collision::MRT;
  c.smagorinsky = 0.1;
  return c;
}
void duct3d(Solver& s) {
  const auto [nx, ny, nz] = s.shape();
  lattiflow::Boundary hot{lattiflow::BoundaryType::Wall}, cold = hot;
  hot.scalar_bc[0] = cold.scalar_bc[0] = lattiflow::ScalarBC::Value;
  hot.scalar_value[0] = 1.0;
  const CellId h = s.add_boundary(hot), c = s.add_boundary(cold);
  const CellId wall = s.add_boundary({lattiflow::BoundaryType::Wall});
  const CellId porous = s.add_porous({0.6, 5.0, -1.0});
  std::vector<CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        CellId& id = ids[at(x, y, z, ny, nz)];
        if (y == 0) id = h;
        else if (y == ny - 1) id = c;
        else if (z == 0 || z == nz - 1) id = wall;
        else if (x >= 12 && x <= 17 && y >= 3 && y <= 8) id = porous;
      }
  s.set_geometry(ids);
  s.set_body_force(1e-5, 0.0, 0.0);
  s.add_scalar(0.05);
  std::vector<double> t(std::size_t(s.num_cells()));
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z)
        t[at(x, y, z, ny, nz)] = 1.0 - double(y) / (ny - 1) + 0.05 * std::sin(2 * M_PI * x / nx);
  s.set_scalar(t);
  s.set_gravity(0.0, -1e-4, 0.0);
  s.set_buoyancy(0, 1.0, 0.5);
}

// D3Q27 periodic box in single precision, a smooth 3D velocity field.
Config box3d_cfg() {
  Config c;
  c.lattice = lattiflow::Lattice::D3Q27;
  c.precision = lattiflow::Precision::Single;
  c.nx = 18;  // 4 ranks: 5, 5, 4, 4
  c.ny = 10;
  c.nz = 8;
  c.tau = 0.6;
  return c;
}
void box3d(Solver& s) {
  const auto [nx, ny, nz] = s.shape();
  const std::size_t n = std::size_t(s.num_cells());
  std::vector<double> rho(n, 1.0), u(3 * n);
  const double kx = 2 * M_PI / nx, ky = 2 * M_PI / ny, kz = 2 * M_PI / nz;
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const std::size_t i = at(x, y, z, ny, nz);
        u[i] = 0.03 * std::sin(ky * y) * std::cos(kz * z);
        u[n + i] = 0.03 * std::sin(kz * z) * std::cos(kx * x);
        u[2 * n + i] = 0.03 * std::sin(kx * x) * std::cos(ky * y);
        rho[i] = 1.0 + 0.01 * std::sin(kx * x + ky * y);
      }
  s.set_fields(rho, u);
}

// nx = 4: on 4 ranks every slab is one plane (the smallest allowed). A shear
// wave along x, a body force in y and a scalar with a sine profile in x.
Config thin_cfg() {
  Config c;
  c.lattice = lattiflow::Lattice::D2Q9;
  c.nx = 4;
  c.ny = 32;
  c.tau = 0.7;
  return c;
}
void thin(Solver& s) {
  const auto [nx, ny, nz] = s.shape();
  const std::size_t n = std::size_t(s.num_cells());
  std::vector<double> rho(n, 1.0), u(2 * n, 0.0), c(n);
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y) {
      u[n + at(x, y, 0, ny, 1)] = 0.02 * std::sin(2 * M_PI * x / nx);
      c[at(x, y, 0, ny, 1)] = 1.0 + 0.5 * std::cos(2 * M_PI * x / nx);
    }
  s.set_fields(rho, u);
  s.set_body_force(0.0, 1e-5);
  s.add_scalar(0.1);
  s.set_scalar(c);
}

struct Case {
  const char* name;
  Config (*cfg)();
  void (*setup)(Solver&);
  int steps;
};

const Case kCases[] = {
    {"channel2d: inlet, outlet, block, scalar, TRT", channel2d_cfg, channel2d, 1000},
    {"couette: x walls only, mixed kernels", couette_cfg, couette, 1500},
    {"duct3d: MRT+LES, force, porous, buoyancy", duct3d_cfg, duct3d, 400},
    {"box3d: D3Q27 single precision, periodic", box3d_cfg, box3d, 300},
    {"thin: nx = 4, force, scalar", thin_cfg, thin, 300},
};

// The same case on one device (in this process) and on the communicator.
struct Pair {
  std::unique_ptr<Solver> ref, sim;
};

Pair make_both(Config cfg, MPI_Comm* comm) {
  cfg.device = device;
  Pair p;
  p.ref = lattiflow::make_solver(cfg);
  cfg.mpi_comm = comm;
  p.sim = lattiflow::make_solver(cfg);
  return p;
}

struct Diffs {
  double rho = 0, u = 0, f = 0, h = 0, c = 0, probe = 0, mass = 0, scalar = 0;
  double max_field() const { return std::max({rho, u, f, h, c, probe}); }
};

Diffs compare(const Solver& ref, const Solver& sim) {
  Diffs d;
  d.rho = max_diff(ref.density(), sim.density());
  d.u = max_diff(ref.velocity(), sim.velocity());
  d.f = max_diff(ref.populations(-1), sim.populations(-1));
  for (int s = 0; s < sim.num_scalars(); ++s) {
    d.h = std::max(d.h, max_diff(ref.populations(s), sim.populations(s)));
    d.c = std::max(d.c, max_diff(ref.scalar(s), sim.scalar(s)));
    const double c0 = ref.total_scalar(s);
    d.scalar = std::max(d.scalar, std::abs(sim.total_scalar(s) - c0) / std::abs(c0));
  }
  const auto [nx, ny, nz] = sim.shape();
  std::vector<std::array<int, 3>> cells;
  for (int x = 0; x < nx; ++x) cells.push_back({x, ny / 2, nz / 2});  // one per plane
  d.probe = max_diff(ref.probe(cells), sim.probe(cells));
  d.mass = std::abs(sim.total_mass() - ref.total_mass()) / ref.total_mass();
  return d;
}

// GPU kernels may contract a*b + c differently from launch to launch only in
// principle; Lattiflow uses the same kernels, so 0 is expected on both.
void equality() {
  if (rank == 0)
    std::printf("%-46s %5s %9s %9s %9s %9s %9s %9s %9s %9s %8s\n", "case", "ranks", "d_rho",
                "d_u", "d_f", "d_h", "d_C", "d_probe", "mass_rel", "C_rel", "MLUPS");
  for (const Case& c : kCases) {
    Pair p = make_both(c.cfg(), &world);
    c.setup(*p.ref);
    c.setup(*p.sim);
    p.ref->run(c.steps);
    p.sim->run(c.steps);
    const Diffs d = compare(*p.ref, *p.sim);
    if (rank == 0)
      std::printf("%-46s %5d %9.1e %9.1e %9.1e %9.1e %9.1e %9.1e %9.1e %9.1e %8.2f\n", c.name,
                  p.sim->mpi_size(), d.rho, d.u, d.f, d.h, d.c, d.probe, d.mass, d.scalar,
                  p.sim->last_mlups());
    check(d.max_field() == 0.0, std::string(c.name) + ": fields bit-identical to one device");
    check(d.mass < 1e-13 && d.scalar < 1e-13, std::string(c.name) + ": sums equal to round-off");
    check(p.sim->geometry() == p.ref->geometry(), std::string(c.name) + ": geometry gathered");
  }
}

// ---- halo: a scalar pulse carried across the cuts --------------------------------
void halo() {
  if (rank == 0)
    std::printf("%-12s %5s %10s %10s %10s %12s %s\n", "flow", "ranks", "x_expect", "x_1dev",
                "x_mpi", "max|dC|", "scalar per slab (mpi / 1 device)");
  for (const double U : {0.1, -0.1}) {
    Config cfg;
    cfg.lattice = lattiflow::Lattice::D2Q9;
    cfg.nx = 64;
    cfg.ny = 8;
    cfg.tau = 0.6;
    Pair p = make_both(cfg, &world);
    const int steps = 200;  // the pulse moves 20 cells and crosses at least one cut
    const double x0 = U > 0 ? 20.0 : 44.0, sigma = 3.0;
    for (Solver* s : {p.ref.get(), p.sim.get()}) {
      s->set_uniform(1.0, U, 0.0);
      s->add_scalar(0.02);
      std::vector<double> c(std::size_t(s->num_cells()));
      for (int x = 0; x < cfg.nx; ++x)
        for (int y = 0; y < cfg.ny; ++y)
          c[at(x, y, 0, cfg.ny, 1)] = std::exp(-0.5 * (x - x0) * (x - x0) / (sigma * sigma));
      s->set_scalar(c);
      s->run(steps);
    }
    const std::vector<double> a = p.ref->scalar(0), b = p.sim->scalar(0);
    const auto centroid = [&](const std::vector<double>& v) {
      double m = 0, mx = 0;
      for (int x = 0; x < cfg.nx; ++x)
        for (int y = 0; y < cfg.ny; ++y) {
          m += v[at(x, y, 0, cfg.ny, 1)];
          mx += x * v[at(x, y, 0, cfg.ny, 1)];
        }
      return mx / m;
    };
    std::string slabs;
    for (int r = 0; r < nranks; ++r) {  // the slabs of src/mpi.cpp
      const int x0r = r * (cfg.nx / nranks) + std::min(r, cfg.nx % nranks);
      const int n = cfg.nx / nranks + (r < cfg.nx % nranks ? 1 : 0);
      double sa = 0, sb = 0;
      for (int x = x0r; x < x0r + n; ++x)
        for (int y = 0; y < cfg.ny; ++y) {
          sa += a[at(x, y, 0, cfg.ny, 1)];
          sb += b[at(x, y, 0, cfg.ny, 1)];
        }
      char buf[64];
      std::snprintf(buf, sizeof buf, " %.3f/%.3f", sb, sa);
      slabs += buf;
    }
    const double d = max_diff(a, b);
    if (rank == 0)
      std::printf("%-12s %5d %10.3f %10.3f %10.3f %12.3e%s\n", U > 0 ? "+x (U=0.1)" : "-x (U=-0.1)",
                  nranks, x0 + U * steps, centroid(a), centroid(b), d, slabs.c_str());
    check(d == 0.0, std::string("halo, flow ") + (U > 0 ? "+x" : "-x") + ": scalar bit-identical");
  }
}

// ---- restart through populations() / set_populations() ------------------------------
// The restart case: duct3d (walls, force, porous block, buoyant scalar).
void save(const std::string& path, int steps) {
  Config cfg = duct3d_cfg();
  cfg.device = device;
  cfg.mpi_comm = &world;
  auto sim = lattiflow::make_solver(cfg);
  duct3d(*sim);
  sim->run(steps);
  const std::vector<double> f = sim->populations(-1), h = sim->populations(0);  // collective
  if (rank == 0) {
    std::ofstream out(path, std::ios::binary);
    const long long t = sim->time_step();
    const std::size_t nf = f.size(), nh = h.size();
    out.write(reinterpret_cast<const char*>(&t), sizeof t);
    out.write(reinterpret_cast<const char*>(&nf), sizeof nf);
    out.write(reinterpret_cast<const char*>(f.data()), std::streamsize(nf * sizeof(double)));
    out.write(reinterpret_cast<const char*>(&nh), sizeof nh);
    out.write(reinterpret_cast<const char*>(h.data()), std::streamsize(nh * sizeof(double)));
    std::printf("saved %s: step %lld on %d ranks, %zu + %zu values\n", path.c_str(), t, nranks, nf,
                nh);
  }
}

void restart(const std::string& path, int steps) {
  // Every rank reads the global arrays (small here; on a cluster read on rank 0
  // and MPI_Bcast, or keep one file per rank).
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  long long t0 = 0;
  std::size_t nf = 0, nh = 0;
  in.read(reinterpret_cast<char*>(&t0), sizeof t0);
  in.read(reinterpret_cast<char*>(&nf), sizeof nf);
  std::vector<double> f(nf);
  in.read(reinterpret_cast<char*>(f.data()), std::streamsize(nf * sizeof(double)));
  in.read(reinterpret_cast<char*>(&nh), sizeof nh);
  std::vector<double> h(nh);
  in.read(reinterpret_cast<char*>(h.data()), std::streamsize(nh * sizeof(double)));

  Pair p = make_both(duct3d_cfg(), &world);
  duct3d(*p.ref);  // reference: uninterrupted, one device
  p.ref->run(int(t0) + steps);
  duct3d(*p.sim);  // geometry, boundaries, scalar, force: the set-up is not in the file
  p.sim->set_populations(f, -1);
  p.sim->set_populations(h, 0);
  p.sim->run(steps);
  const Diffs d = compare(*p.ref, *p.sim);
  if (rank == 0)
    std::printf("restart from step %lld on %d ranks, +%d steps: max|d f| %.1e  max|d h| %.1e  "
                "max|d u| %.1e  max|d C| %.1e  time_step() %lld (1 device: %lld)\n",
                t0, nranks, steps, d.f, d.h, d.u, d.c, p.sim->time_step(), p.ref->time_step());
  check(d.max_field() == 0.0, "restart: bit-identical to the uninterrupted run");
}

// ---- strong scaling ---------------------------------------------------------------
void scaling(int n, int steps) {
  Config cfg;
  cfg.lattice = lattiflow::Lattice::D3Q19;
  cfg.nx = cfg.ny = cfg.nz = n;
  cfg.tau = 0.6;
  cfg.device = device;
  cfg.mpi_comm = &world;
  auto sim = lattiflow::make_solver(cfg);
  sim->set_uniform(1.0, 0.01, 0.0, 0.0);
  sim->run(20);  // warm-up
  double best = 0, secs = 0;
  for (int k = 0; k < 3; ++k) {  // best of three
    sim->run(steps);
    if (sim->last_mlups() > best) {
      best = sim->last_mlups();
      secs = sim->last_run_seconds();
    }
  }
  if (rank == 0)
    std::printf("scaling D3Q19 %d^3 %s ranks %d: %.3f s for %d steps, %.1f MLUPS\n", n,
                lattiflow::to_string(device).c_str(), nranks, secs, steps, best);
}

// ---- limits: what throws, and two traps -----------------------------------------
// Collective: prints on which ranks a call threw and the first line of the
// message of the lowest such rank. No outcome is assumed.
void report_throw(const char* label, bool threw, const std::string& msg) {
  enum { kLen = 400 };
  int t = threw ? 1 : 0;
  std::vector<int> who(std::size_t(nranks), 0);
  MPI_Allgather(&t, 1, MPI_INT, who.data(), 1, MPI_INT, world);
  char line[kLen] = {0};
  std::snprintf(line, sizeof line, "%s", msg.substr(0, msg.find('\n')).c_str());
  std::vector<char> lines(std::size_t(nranks) * kLen, 0);
  MPI_Allgather(line, kLen, MPI_CHAR, lines.data(), kLen, MPI_CHAR, world);
  if (rank != 0) return;
  std::string ranks;
  int count = 0, first = -1;
  for (int r = 0; r < nranks; ++r)
    if (who[r]) {
      ranks += " " + std::to_string(r);
      ++count;
      if (first < 0) first = r;
    }
  if (count == 0)
    std::printf("%s: did not throw (0 of %d ranks)\n", label, nranks);
  else
    std::printf("%s: threw on %d of %d ranks (ranks:%s); message on rank %d: %s\n", label, count,
                nranks, ranks.c_str(), first, &lines[std::size_t(first) * kLen]);
}

void limits() {
  Config cfg = channel2d_cfg();
  cfg.device = device;
  cfg.mpi_comm = &world;
  auto sim = lattiflow::make_solver(cfg);
  channel2d(*sim);
  Solver& s = *sim;
  const lattiflow::Polygon square{{{10, 10}, {14, 10}, {14, 14}, {10, 14}}};
  const std::vector<std::pair<const char*, std::function<void()>>> calls = {
      {"add_geometry(Polygon)", [&] { s.add_geometry(square); }},
      {"boundary_force", [&] { s.boundary_force(1); }},
      {"set_body_motion", [&] { s.set_body_motion(1, {0, 0, 0}); }},
      {"body_position", [&] { s.body_position(1); }},
      {"body_displacement", [&] { s.body_displacement(1); }},
      {"body_velocity", [&] { s.body_velocity(1); }},
      {"body_history", [&] { s.body_history(1); }},
      {"device_populations", [&] { s.device_populations(); }},
      {"device_density", [&] { s.device_density(); }},
      {"device_velocity", [&] { s.device_velocity(); }},
      {"device_scalar", [&] { s.device_scalar(0); }},
      {"add_phase_field", [&] { s.add_phase_field({}); }},
      {"set_phase", [&] { s.set_phase(std::vector<double>(std::size_t(s.num_cells()), 0.0)); }},
      {"phase", [&] { s.phase(); }},
      {"derived(\"vorticity\")", [&] { s.vorticity(); }},
      {"device_derived", [&] { s.device_derived("vorticity"); }},
      {"reduce(\"mean\")", [&] { s.reduce("mean", "velocity"); }},
      {"kinetic_energy", [&] { s.kinetic_energy(); }},
      {"nusselt", [&] { s.nusselt(0, 1); }},
      {"start_averaging", [&] { s.start_averaging({"velocity"}); }},
      {"stop_averaging", [&] { s.stop_averaging(); }},
      {"reset_averaging", [&] { s.reset_averaging(); }},
      {"time_covariance", [&] { s.time_covariance("velocity", "velocity"); }},
      {"write_vtk with extra fields", [&] {
         lattiflow::VtkOptions o;
         o.extra = {"vorticity"};
         lattiflow::write_vtk(s, "mpi_limits_extra.vti", o);
       }},
  };
  if (rank == 0) std::printf("%-30s %s\n", "call", "result on every rank");
  for (const auto& [name, call] : calls) {
    std::string what = "returned";
    try {
      call();
    } catch (const std::exception& e) {
      const std::string msg = e.what();  // "lattiflow::<name>: not available with MPI ..."
      what = std::string("throws, ") + (msg.find(" yet") != std::string::npos ? "not ported yet"
                                                                                : "not available");
    }
    int threw = what != "returned", all = 0;
    MPI_Allreduce(&threw, &all, 1, MPI_INT, MPI_SUM, world);
    if (rank == 0) std::printf("%-30s %s on %d of %d ranks\n", name, what.c_str(), all, nranks);
    check(all == nranks, std::string(name) + ": throws on every rank");
  }
  // Still allowed: probes, pressure(), a plain VTK file, update_boundary.
  s.run(10);
  const std::vector<double> pr = s.probe({{30, 12, 0}});
  const std::vector<double> p = s.pressure();
  lattiflow::write_vtk(s, "mpi_limits_plain.vti");
  if (rank == 0)
    std::printf("still available: probe -> rho %.6f, pressure() size %zu, write_vtk plain\n", pr[0],
                p.size());

  // Trap 1 (closed): an error found in one slab only was thrown on that rank
  // only. set_geometry() now agrees on the outcome, so every rank throws.
  {
    Config c2 = couette_cfg();
    c2.device = device;
    c2.mpi_comm = &world;
    auto t = lattiflow::make_solver(c2);
    t->add_boundary({lattiflow::BoundaryType::Wall});  // id 1 only
    std::vector<CellId> ids(std::size_t(t->num_cells()), lattiflow::kFluid);
    // An unregistered id inside the last slab, away from every ghost plane
    // (x = nx - 1 would also sit in rank 0's lower ghost plane: periodic ring).
    ids[at(c2.nx - 5, c2.ny / 2, 0, c2.ny, 1)] = 7;
    bool threw = false;
    std::string msg;
    try {
      t->set_geometry(ids);
    } catch (const std::exception& e) {
      threw = true;
      msg = e.what();
    }
    report_throw("trap 1: set_geometry with an unregistered id in the last slab", threw, msg);
  }
  // Trap 2 (closed): make_refined_solver() ignored Config::mpi_comm and every
  // rank built the whole refined grid. It now throws std::invalid_argument
  // when the communicator has more than one rank.
  {
    Config c3;
    c3.lattice = lattiflow::Lattice::D2Q9;
    c3.nx = c3.ny = 32;
    c3.device = device;
    c3.mpi_comm = &world;
    bool threw = false;
    std::string msg;
    long long cells = 0;
    try {
      auto r = lattiflow::make_refined_solver(c3);
      r->build([](std::size_t n, const double*, const double*, const double*, CellId* ids) {
        std::fill(ids, ids + n, lattiflow::kFluid);
      }, {});
      r->set_uniform(1.0, 0.0, 0.0);
      r->run(2);
      cells = r->num_cells();
    } catch (const std::exception& e) {
      threw = true;
      msg = e.what();
    }
    report_throw("trap 2: make_refined_solver with mpi_comm set", threw, msg);
    if (rank == 0 && !threw)
      std::printf("trap 2: the accepted solver holds %lld cells on rank 0 (grid 32 x 32)\n", cells);
  }
  // nx < ranks is refused on every rank.
  {
    Config c4 = thin_cfg();
    c4.nx = nranks - 1;
    c4.device = device;
    c4.mpi_comm = &world;
    if (nranks > 1) {
      int threw = 0;
      try {
        lattiflow::make_solver(c4);
      } catch (const std::invalid_argument&) {
        threw = 1;
      }
      int all = 0;
      MPI_Allreduce(&threw, &all, 1, MPI_INT, MPI_SUM, world);
      if (rank == 0) std::printf("nx = %d < %d ranks: invalid_argument on %d ranks\n", c4.nx, nranks, all);
      check(all == nranks, "nx < ranks refused on every rank");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(world, &rank);
  MPI_Comm_size(world, &nranks);
  std::vector<char*> kokkos;  // everything that is not ours goes to Kokkos
  std::vector<std::string> args;
  for (int i = 0; i < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
      device = lattiflow::parse_device(argv[++i]);
    } else if (i > 0 && std::strncmp(argv[i], "--kokkos", 8) != 0) {
      args.emplace_back(argv[i]);
    } else {
      kokkos.push_back(argv[i]);
    }
  }
  const std::string mode = args.empty() ? "" : args[0];
  int code = 0;
  {
    lattiflow::ScopeGuard guard(int(kokkos.size()), kokkos.data());
    try {
      if (mode == "equality") equality();
      else if (mode == "halo") halo();
      else if (mode == "save" && args.size() == 3) save(args[1], std::stoi(args[2]));
      else if (mode == "restart" && args.size() == 3) restart(args[1], std::stoi(args[2]));
      else if (mode == "scaling" && args.size() == 3) scaling(std::stoi(args[1]), std::stoi(args[2]));
      else if (mode == "limits") limits();
      else {
        if (rank == 0)
          std::printf("usage: mpi_checks equality | halo | save F N | restart F N | scaling n N | "
                      "limits  [--device cpu|gpu]\n");
        code = 2;
      }
    } catch (const std::exception& e) {
      std::printf("rank %d: error: %s\n", rank, e.what());
      MPI_Abort(world, 3);
    }
  }
  if (code == 0 && mode != "scaling" && mode != "save" && rank == 0)
    std::printf(failures == 0 ? "PASSED\n" : "FAILED (%d checks)\n", failures);
  MPI_Finalize();
  return code != 0 ? code : (failures == 0 ? 0 : 1);
}
