// Validation: MPI domain decomposition of the regular Solver.
//
// Run with mpirun -n P (ctest: P = 1, 2, 4 on the CPU, 2 on the GPU). Every
// rank also runs the same case on one device (no MPI) and compares:
//   * density, velocity, populations, scalar and probes: bit-identical
//     (each interior cell does the same arithmetic as on one device);
//   * total mass: conserved (relative drift < 1e-13) and equal to the
//     one-device mass to round-off (< 1e-13; the sum runs in another order);
//   * write_vtk: rank 0 writes the same file bytes as the one-device run.
// Cases: Taylor-Green vortex (D2Q9, nx not a multiple of P), a 3D shear wave
// varying along the cut axis (D3Q19), Poiseuille between walls on the slab
// ends (walls at x = 0 and nx - 1, TRT), Rayleigh-Benard convection
// (walls in y, a buoyant scalar), a scalar source with a sponge layer (per-cell
// fields across the slab boundaries), and the boundary catalogue: a parabolic
// inlet profile and a zero-gradient outlet on the slab ends, free and
// partial slip walls, fixed-flux and Robin scalar walls. Checkpoint and
// restart: bit-identical to the run that was not interrupted; a file of
// another grid or rank count is refused on every rank. Error paths: a bad
// id in set_geometry throws on every rank; make_refined_solver refuses more
// than one rank.
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "lattiflow/vtk.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Solver;

int rank = 0, failures = 0;
lattiflow::Device device = lattiflow::Device::CPU;

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return INFINITY;
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (std::isnan(d)) return INFINITY;  // a NaN run must fail (std::max would drop the NaN)
    m = worst(m, d);
  }
  return m;
}

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    if (rank == 0) std::printf("  FAIL: %s\n", what.c_str());
  }
}

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Set up the same case on a one-device solver and on the MPI solver, run both,
// compare.
void compare(const std::string& name, lattiflow::Config cfg, int steps,
             const std::function<void(Solver&)>& setup, bool vtk = false, bool closed = true) {
  MPI_Comm comm = MPI_COMM_WORLD;
  cfg.device = device;
  auto ref = lattiflow::make_solver(cfg);
  cfg.mpi_comm = &comm;
  auto sim = lattiflow::make_solver(cfg);
  setup(*ref);
  setup(*sim);
  const double mass0 = sim->total_mass();
  ref->run(steps);
  sim->run(steps);
  const double mass = sim->total_mass(), mass_ref = ref->total_mass();

  const double d_rho = max_diff(ref->density(), sim->density());
  const double d_u = max_diff(ref->velocity(), sim->velocity());
  const double d_f = max_diff(ref->populations(), sim->populations());
  double d_c = 0;
  for (int s = 0; s < sim->num_scalars(); ++s) {
    d_c = worst(d_c, max_diff(ref->scalar(s), sim->scalar(s)));
    const double c0 = ref->total_scalar(s);
    check(std::abs(sim->total_scalar(s) - c0) <= 1e-13 * std::abs(c0) + 1e-14,
          name + ": total_scalar matches one device");
  }
  const auto [nx, ny, nz] = sim->shape();
  const std::vector<std::array<int, 3>> cells = {
      {0, ny / 2, 0}, {nx / 2, ny / 3, nz - 1}, {nx - 1, ny - 1, nz / 2}};
  const double d_p = max_diff(ref->probe(cells), sim->probe(cells));
  const double drift = std::abs(mass - mass0) / mass0, vs_ref = std::abs(mass - mass_ref) / mass_ref;

  if (rank == 0)
    std::printf("%-34s ranks %d  max|d rho| %.1e  max|d u| %.1e  max|d f| %.1e  max|d C| %.1e  "
                "max|d probe| %.1e  mass drift %.1e  mass vs 1 device %.1e  %.1f MLUPS\n",
                name.c_str(), sim->mpi_size(), d_rho, d_u, d_f, d_c, d_p, drift, vs_ref,
                sim->last_mlups());
  // Same kernels, same arithmetic per cell: bit-identical on the CPU. On a
  // GPU allow round-off (a different kernel launch could contract differently).
  const double tol = device == lattiflow::Device::CPU ? 0.0 : 1e-12;
  check(d_rho <= tol && d_u <= tol && d_f <= tol && d_c <= tol && d_p <= tol,
        name + ": fields equal the one-device run");
  if (closed) check(drift < 1e-13, name + ": mass conserved");  // no inlet or outlet
  check(vs_ref < 1e-13, name + ": mass equals the one-device mass");
  check(sim->geometry() == ref->geometry(), name + ": geometry gathered");

  if (vtk) {
    const std::string a = "test_mpi_" + std::to_string(sim->mpi_size()) + "_ref.vti";
    const std::string b = "test_mpi_" + std::to_string(sim->mpi_size()) + "_mpi.vti";
    if (rank == 0) lattiflow::write_vtk(*ref, a);
    lattiflow::write_vtk(*sim, b);  // collective; rank 0 writes
    if (rank == 0) check(slurp(a) == slurp(b) && !slurp(a).empty(), name + ": VTK file identical");
    // The parent "folder" is a file: rank 0 cannot write, and every rank throws.
    bool threw = false;
    try {
      lattiflow::write_vtk(*sim, b + "/x.vti");
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, name + ": a failed write_vtk throws on every rank");
  }
}

void taylor_green() {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 38;  // not a multiple of 4: slabs of 10, 10, 9, 9
  cfg.ny = 32;
  cfg.tau = 0.8;
  compare("Taylor-Green D2Q9 (periodic)", cfg, 300, [](Solver& s) {
    const auto [nx, ny, nz] = s.shape();
    const std::size_t n = std::size_t(s.num_cells());
    const double U = 0.02, kx = 2 * M_PI / nx, ky = 2 * M_PI / ny;
    std::vector<double> rho(n, 1.0), u(2 * n);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y) {
        const std::size_t c = std::size_t(x) * ny + y;
        u[c] = -U * std::cos(kx * x) * std::sin(ky * y);
        u[n + c] = U * std::sin(kx * x) * std::cos(ky * y);
      }
    s.set_fields(rho, u);
  }, true);
}

void shear_wave_3d() {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D3Q19;
  cfg.nx = 22;
  cfg.ny = 8;
  cfg.nz = 6;
  cfg.tau = 0.7;
  compare("shear wave D3Q19 (periodic)", cfg, 200, [](Solver& s) {
    const auto [nx, ny, nz] = s.shape();
    const std::size_t n = std::size_t(s.num_cells());
    std::vector<double> rho(n, 1.0), u(3 * n, 0.0);
    for (int x = 0; x < nx; ++x)
      for (int c = 0; c < ny * nz; ++c) {
        u[n + std::size_t(x) * ny * nz + c] = 0.01 * std::sin(2 * M_PI * x / nx);   // uy(x)
        u[2 * n + std::size_t(x) * ny * nz + c] = 0.005 * std::cos(2 * M_PI * x / nx);  // uz(x)
      }
    s.set_fields(rho, u);
  });
}

void poiseuille_x_walls() {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 27;  // walls at x = 0 and 26 (on the first and last rank)
  cfg.ny = 12;
  cfg.tau = 0.9;
  cfg.collision = lattiflow::Collision::TRT;
  compare("Poiseuille, walls on slab ends", cfg, 1500, [](Solver& s) {
    const auto [nx, ny, nz] = s.shape();
    const auto wall = s.add_boundary({lattiflow::BoundaryType::Wall});
    std::vector<lattiflow::CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
    for (int y = 0; y < ny; ++y) ids[y] = ids[std::size_t(nx - 1) * ny + y] = wall;
    s.set_geometry(ids);
    s.set_body_force(0.0, 1e-6);
  });
}

void convection() {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 40;
  cfg.ny = 21;  // walls at y = 0 (hot) and 20 (cold)
  cfg.tau = 0.6;
  compare("Rayleigh-Benard, scalar + walls", cfg, 800, [](Solver& s) {
    const auto [nx, ny, nz] = s.shape();
    lattiflow::Boundary hot{lattiflow::BoundaryType::Wall}, cold = hot;
    hot.scalar_bc[0] = cold.scalar_bc[0] = lattiflow::ScalarBC::Value;
    hot.scalar_value[0] = 1.0;
    const auto h = s.add_boundary(hot), c = s.add_boundary(cold);
    std::vector<lattiflow::CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
    for (int x = 0; x < nx; ++x) {
      ids[std::size_t(x) * ny] = h;
      ids[std::size_t(x) * ny + ny - 1] = c;
    }
    s.set_geometry(ids);
    s.add_scalar(0.05);
    std::vector<double> t(std::size_t(s.num_cells()));
    for (int x = 0; x < nx; ++x)  // linear profile plus a perturbation along x
      for (int y = 0; y < ny; ++y)
        t[std::size_t(x) * ny + y] = 1.0 - double(y) / (ny - 1) + 0.01 * std::sin(2 * M_PI * x / nx);
    s.set_scalar(t);
    s.set_gravity(0.0, -1e-4);
    s.set_buoyancy(0, 1.0, 0.5);
  });
}

// A scalar with a constant, a velocity and a per-cell source, and a sponge
// with a per-cell rate, a target velocity profile and a target scalar profile:
// every per-cell field crosses the slab boundaries.
void source_sponge() {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 37;
  cfg.ny = 18;
  cfg.tau = 0.6;
  compare("Scalar source and sponge", cfg, 400, [](Solver& s) {
    const auto [nx, ny, nz] = s.shape();
    const std::size_t n = std::size_t(s.num_cells());
    s.add_scalar(0.05);
    s.set_gravity(0.0, -1e-4);
    s.set_buoyancy(0, 1.0, 0.0);
    lattiflow::ScalarSource src;
    src.rate = 1e-5;
    src.velocity = {0.0, -0.01, 0.0};
    src.field.resize(n);
    lattiflow::Sponge sp;
    sp.rate = lattiflow::sponge_ramp({nx, ny, nz}, {6, 9, 0, 0, 0, 0}, 0.1);
    sp.velocity_field.resize(2 * n);
    sp.scalar_fields.resize(1);
    sp.scalar_fields[0].resize(n);
    std::vector<double> rho(n, 1.0), u(2 * n), t(n);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y) {
        const std::size_t c = std::size_t(x) * ny + y;
        src.field[c] = 1e-5 * std::sin(2 * M_PI * x / nx) * std::cos(2 * M_PI * y / ny);
        sp.velocity_field[c] = 0.01 * std::sin(2 * M_PI * y / ny);
        sp.scalar_fields[0][c] = 0.02 * std::cos(2 * M_PI * y / ny);
        u[c] = 0.02 * std::sin(2 * M_PI * y / ny);
        u[n + c] = 0.02 * std::sin(2 * M_PI * x / nx);
        t[c] = 0.1 * std::cos(2 * M_PI * x / nx);
      }
    s.set_sponge(sp);
    s.set_scalar_source(0, src);
    s.set_fields(rho, u);
    s.set_scalar(t);
  }, false, false);
}

// A body force per cell that varies along x, across the slab boundaries.
void body_force_field() {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 37;
  cfg.ny = 18;
  cfg.tau = 0.6;
  compare("Body force per cell", cfg, 400, [](Solver& s) {
    const auto [nx, ny, nz] = s.shape();
    const std::size_t n = std::size_t(s.num_cells());
    std::vector<double> f(2 * n);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y) {
        f[std::size_t(x) * ny + y] = 1e-5 * std::sin(2 * M_PI * y / ny);
        f[n + std::size_t(x) * ny + y] = 1e-5 * std::sin(2 * M_PI * x / nx);
      }
    s.set_body_force_field(f);
    s.set_uniform(1.0, 0.01, 0.0, 0.0);
  });
}

void boundary_types() {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 30;  // inlet at x = 0, outlet at x = 29 (first and last rank)
  cfg.ny = 14;
  cfg.tau = 0.7;
  compare("Inlet profile, slip walls, scalar flux", cfg, 1200, [](Solver& s) {
    const auto [nx, ny, nz] = s.shape();
    lattiflow::Boundary in{lattiflow::BoundaryType::Velocity}, slip{lattiflow::BoundaryType::PartialSlip},
        free{lattiflow::BoundaryType::FreeSlip}, out{lattiflow::BoundaryType::ZeroGradient};
    in.amplitude = 0.8;
    slip.slip_length = 3.0;
    slip.scalar_bc[0] = lattiflow::ScalarBC::Flux;
    slip.scalar_value[0] = 1e-3;
    free.scalar_bc[0] = lattiflow::ScalarBC::Robin;
    free.scalar_value[0] = 1.0;
    free.scalar_transfer[0] = 0.05;
    const auto i = s.add_boundary(in), b = s.add_boundary(slip), t = s.add_boundary(free),
               o = s.add_boundary(out);
    std::vector<lattiflow::CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
    std::vector<double> u(std::size_t(2 * s.num_cells()), 0.0);
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y) {
        const std::size_t c = std::size_t(x) * ny + y;
        ids[c] = y == 0 ? b : y == ny - 1 ? t : x == 0 ? i : x == nx - 1 ? o : 0;
        if (x == 0) u[c] = 0.05 * (y - 0.5) * (ny - 1.5 - y) / ((ny - 2) * (ny - 2) / 4.0);
      }
    s.set_geometry(ids);
    s.set_boundary_profile(i, u);
    s.add_scalar(0.05);
  }, false, false);
}

// Checkpoint and restart: run 60 steps, save, run 40 more. A new solver with
// the same setup loads the file and runs the 40 steps: the same bits. (With
// more than one rank the checkpoint is an index file plus one file per rank.)
void restart() {
  MPI_Comm comm = MPI_COMM_WORLD;
  int size = 1;
  MPI_Comm_size(comm, &size);
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 42;  // not a multiple of 4
  cfg.ny = 17;
  cfg.tau = 0.6;
  cfg.device = device;
  cfg.mpi_comm = &comm;
  const auto setup = [](Solver& s) {  // walls in y, a buoyant scalar, a body force
    const auto [nx, ny, nz] = s.shape();
    lattiflow::Boundary hot{lattiflow::BoundaryType::Wall}, cold = hot;
    hot.scalar_bc[0] = cold.scalar_bc[0] = lattiflow::ScalarBC::Value;
    hot.scalar_value[0] = 1.0;
    const auto h = s.add_boundary(hot), c = s.add_boundary(cold);
    std::vector<lattiflow::CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
    std::vector<double> t(ids.size());
    for (int x = 0; x < nx; ++x) {
      ids[std::size_t(x) * ny] = h;
      ids[std::size_t(x) * ny + ny - 1] = c;
      for (int y = 0; y < ny; ++y)
        t[std::size_t(x) * ny + y] = 1.0 - double(y) / (ny - 1) + 0.05 * std::sin(2 * M_PI * x / nx);
    }
    s.set_geometry(ids);
    s.add_scalar(0.05);
    s.set_scalar(t);
    s.set_gravity(0.0, -1e-3);
    s.set_buoyancy(0, 1.0, 0.5);
    s.set_body_force(1e-5, 0.0);
  };
  const auto diff = [](Solver& a, Solver& b) {
    return std::max({max_diff(a.populations(), b.populations()), max_diff(a.populations(0), b.populations(0)),
                     max_diff(a.density(), b.density()), max_diff(a.velocity(), b.velocity()),
                     max_diff(a.scalar(), b.scalar()), std::abs(double(a.time_step() - b.time_step()))});
  };
  const std::string file =
      "test_mpi_" + std::to_string(size) + "_" + lattiflow::to_string(device) + ".chk";

  auto ref = lattiflow::make_solver(cfg);
  setup(*ref);
  ref->run(60);
  ref->save_checkpoint(file);
  auto sim = lattiflow::make_solver(cfg);
  setup(*sim);
  const double d_before = diff(*ref, *sim);
  sim->load_checkpoint(file);
  const double d_load = diff(*ref, *sim);
  ref->run(40);
  sim->run(40);
  const double d_run = diff(*ref, *sim);
  check(d_before > 0, "restart: the state has changed before the save");
  check(d_load == 0, "restart: the loaded state equals the saved one");
  const double tol = device == lattiflow::Device::CPU ? 0.0 : 1e-12;  // as in compare()
  check(d_run <= tol, "restart: the restarted run equals the uninterrupted one");

  // A save that fails on the last rank only (a directory has the name of its temporary
  // file): every rank throws and the checkpoint of step 60 stays whole.
  namespace fs = std::filesystem;
  bool kept = true, finished = true;
  if (size > 1) {
    const auto on_all = [&](bool ok) {
      int mine = ok, all = 0;
      MPI_Allreduce(&mine, &all, 1, MPI_INT, MPI_MIN, comm);
      return all == 1;
    };
    const auto save_throws = [&] {
      try {
        ref->save_checkpoint(file);
      } catch (const std::runtime_error&) {
        return true;
      }
      return false;
    };
    const std::string mine = file + ".rank" + std::to_string(rank), before = slurp(mine);
    if (rank == size - 1) fs::create_directory(mine + ".tmp");
    check(on_all(save_throws()), "failed save: every rank throws");
    kept = on_all(slurp(mine) == before);
    check(kept, "failed save: every rank keeps its file of the earlier checkpoint");
    fs::remove_all(mine + ".tmp");
    check(on_all(!fs::exists(mine + ".tmp.tmp")), "failed save: no temporary file left");
    auto again = lattiflow::make_solver(cfg);
    setup(*again);
    again->load_checkpoint(file);
    again->run(40);
    check(diff(*ref, *again) <= tol, "failed save: the earlier checkpoint still restarts");

    // The last rename fails instead (the final name is a directory): every rank throws, and
    // the new state is complete under the temporary name.
    if (rank == size - 1) {
      fs::remove(mine);
      fs::create_directory(mine);
    }
    check(on_all(save_throws()), "failed rename: every rank throws");
    if (rank == size - 1) {
      fs::remove(mine);
      fs::rename(mine + ".tmp", mine);
    }
    MPI_Barrier(comm);
    again->run(1);
    again->load_checkpoint(file);
    finished = on_all(diff(*ref, *again) == 0);
    check(finished, "failed rename: the new checkpoint can be completed by hand");
    if (rank == 0) fs::remove(file + ".tmp");
    if (rank == 0)
      std::printf("%-34s ranks %d  earlier checkpoint kept: %s  completed after a failed rename: %s\n",
                  "failed checkpoint", size, kept ? "yes" : "no", finished ? "yes" : "no");
  }

  // A file that does not fit: every rank throws, none is left waiting.
  const auto refuses = [&](Solver& s, const std::string& word) {
    int ok = 0, all = 0;
    try {
      s.load_checkpoint(file);
    } catch (const std::runtime_error& e) {
      ok = std::string(e.what()).find(word) != std::string::npos;
    }
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, comm);
    return all == 1;
  };
  cfg.nx = 44;
  auto other = lattiflow::make_solver(cfg);
  setup(*other);
  const bool grid = refuses(*other, "nx is 42 in the file but 44");
  check(grid, "restart: a file of another grid size is refused on every rank");
  other->run(2);  // collective: would hang if a rank had gone on
  cfg.nx = 42;
  cfg.mpi_comm = nullptr;  // one device per process: not the rank layout of the file
  bool ranks = true;
  if (size > 1) {
    auto single = lattiflow::make_solver(cfg);
    setup(*single);
    ranks = refuses(*single, "MPI ranks is " + std::to_string(size) + " in the file but 1");
    check(ranks, "restart: a file of " + std::to_string(size) + " ranks is refused by one device");
  }
  if (rank == 0) {
    std::printf("%-34s ranks %d  max|d| after load %.1e  after 40 more steps %.1e  "
                "other grid refused: %s  other rank count refused: %s\n",
                "checkpoint and restart", size, d_load, d_run, grid ? "yes" : "no",
                size == 1 ? "-" : ranks ? "yes" : "no");
    std::remove(file.c_str());
  }
  if (size > 1) std::remove((file + ".rank" + std::to_string(rank)).c_str());
}

// Error paths: they must behave the same on every rank (no rank left waiting).
void errors() {
  // A NaN in the results must fail the comparison.
  check(max_diff({1.0}, {NAN}) == INFINITY, "max_diff turns a NaN into a failure");

  MPI_Comm comm = MPI_COMM_WORLD;
  int size = 1;
  MPI_Comm_size(comm, &size);
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.nx = 16;
  cfg.ny = 16;
  cfg.device = device;
  cfg.mpi_comm = &comm;

  // set_geometry with an id that was never registered, only in the last x
  // plane (the last rank's slab): every rank must throw.
  auto sim = lattiflow::make_solver(cfg);
  const auto wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
  std::vector<lattiflow::CellId> ids(std::size_t(sim->num_cells()), lattiflow::kFluid);
  for (int y = 0; y < cfg.ny; ++y) ids[std::size_t(cfg.nx - 1) * cfg.ny + y] = lattiflow::CellId(wall + 1);
  int threw = 0;
  try {
    sim->set_geometry(ids);
  } catch (const std::invalid_argument&) {
    threw = 1;
  }
  int all = 0;
  MPI_Allreduce(&threw, &all, 1, MPI_INT, MPI_MIN, comm);
  check(all == 1, "set_geometry with an unregistered id throws on every rank");
  check(sim->num_fluid_cells() == sim->num_cells(), "a failed set_geometry keeps the old geometry");
  sim->run(2);  // collective: would hang if a rank had gone on
  check(std::isfinite(sim->total_mass()), "the solver still runs after a failed set_geometry");

  // The refined solver is not decomposed: more than one rank is refused.
  bool refused = false;
  try {
    lattiflow::make_refined_solver(cfg);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused == (size > 1), "make_refined_solver refuses a communicator with > 1 rank");
  if (rank == 0)
    std::printf("%-34s ranks %d  bad id threw on all ranks: %s  refined refused: %s\n",
                "error paths", size, all == 1 ? "yes" : "no", refused ? "yes" : "no");
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  // --device cpu|gpu is ours; the rest goes to Kokkos.
  std::vector<char*> args;
  for (int i = 0; i < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
      device = lattiflow::parse_device(argv[++i]);
      continue;
    }
    args.push_back(argv[i]);
  }
  {
    lattiflow::ScopeGuard guard(int(args.size()), args.data());
    if (device == lattiflow::Device::GPU && !lattiflow::gpu_available()) {
      if (rank == 0) std::printf("no GPU compiled in; skipped\n");
    } else {
      taylor_green();
      shear_wave_3d();
      poiseuille_x_walls();
      convection();
      source_sponge();
      body_force_field();
      boundary_types();
      restart();
      errors();
    }
  }
  if (rank == 0) std::printf(failures == 0 ? "PASSED\n" : "FAILED (%d checks)\n", failures);
  MPI_Finalize();
  return failures == 0 ? 0 : 1;
}
