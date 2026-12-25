// Checkpoint and restart (save_checkpoint / load_checkpoint).
//
// Every case does the same: run n steps, save, run m more steps (the
// reference). A new solver, set up the same way, loads the file and runs the
// m steps. Checked:
//   * right after the load, populations and every reported field equal those
//     of the run that saved (max |difference| exactly 0);
//   * loading and saving again gives the same file, byte for byte;
//   * after the m steps, populations and fields equal the reference with
//     max |difference| exactly 0, and both runs save the same bytes;
//   * a third run of n + m steps without a checkpoint equals the reference
//     (saving does not disturb a run; this is also the run-to-run difference).
// Cases: body force (double and single precision, HRR collision); walls, velocity inlet,
// convective outflow and an interpolated body; two scalars with buoyancy;
// phase field; an IBM cylinder on a spring plus a rotating one; running
// averages; the refined solver with two levels (scalar and buoyancy), and
// with a moving IBM body and one on a spring; on the CPU and, when compiled in, on the GPU.
// Then the errors: a file of another grid, lattice, precision, solver or
// format version, a truncated file, a file that is not a checkpoint, no file.
//
// IBM bodies: the markers add their forces to the grid in parallel
// (atomic adds), so the order of the sums, and with it the last bits, can
// change from run to run with more than one thread or on a GPU. There the
// restart is compared to 1e-10; with one CPU thread (ctest: checkpoint_serial)
// it is exact like the other cases.
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "precisions.hpp"

#include "worst.hpp"

namespace {

using lattiflow::Boundary, lattiflow::BoundaryType, lattiflow::CellId, lattiflow::Device, lattiflow::Lattice,
    lattiflow::Precision, lattiflow::RefinedSolver, lattiflow::Solver;

int failures = 0, threads = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("  FAIL: %s\n", what.c_str());
  }
}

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

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

std::string file_name(std::string name) {
  for (char& c : name)
    if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
  return "test_checkpoint_t" + std::to_string(threads) + "_" + name + ".chk";
}

template <class T>
void append(std::vector<double>& out, const T& values) {
  out.insert(out.end(), values.begin(), values.end());
}

// A solver that is set up, behind the four calls the test needs.
struct Sim {
  std::function<void(int)> run;
  std::function<void(const std::string&)> save, load;
  std::function<std::vector<double>()> state;  // populations and every reported field
};
using Extra = std::function<void(Solver&, std::vector<double>&)>;

Sim wrap(std::shared_ptr<Solver> s, Extra extra = {}) {
  Sim sim;
  sim.run = [s](int n) { s->run(n); };
  sim.save = [s](const std::string& p) { s->save_checkpoint(p); };
  sim.load = [s](const std::string& p) { s->load_checkpoint(p); };
  sim.state = [s, extra] {
    std::vector<double> v = s->populations();
    append(v, s->density());
    append(v, s->velocity());
    for (int k = 0; k < s->num_scalars(); ++k) {
      append(v, s->populations(k));
      append(v, s->scalar(k));
    }
    v.push_back(double(s->time_step()));
    if (extra) extra(*s, v);
    return v;
  };
  return sim;
}

Sim wrap(std::shared_ptr<RefinedSolver> s, std::vector<CellId> bodies = {}, CellId spring = 0) {
  Sim sim;
  sim.run = [s](int n) { s->run(n); };
  sim.save = [s](const std::string& p) { s->save_checkpoint(p); };
  sim.load = [s](const std::string& p) { s->load_checkpoint(p); };
  sim.state = [s, bodies, spring] {  // the populations of the levels are compared through the files
    std::vector<double> v;
    for (int L = 0; L < s->num_levels(); ++L) {
      append(v, s->density(L));
      append(v, s->velocity(L));
      for (int k = 0; k < s->num_scalars(); ++k) append(v, s->scalar(L, k));
    }
    for (CellId id : bodies) {
      append(v, s->body_position(id));
      append(v, s->boundary_force(id));
      append(v, s->body_velocity(id));
    }
    if (spring)
      for (const lattiflow::BodyRecord& r : s->body_history(spring)) {
        append(v, r.displacement);
        append(v, r.velocity);
        append(v, r.force);
      }
    v.push_back(double(s->time_step()));
    return v;
  };
  return sim;
}

// make(restart): a solver that is set up; restart = true for the one that loads.
// tol: 0, or the round-off of a case that is not repeatable run to run.
void restart(const std::string& name, Device d, const std::function<Sim(bool)>& make, int n, int m,
             double tol = 0.0) {
  const std::string file = file_name(name + "_" + lattiflow::to_string(d));
  Sim a = make(false);
  a.run(n);
  a.save(file);
  const std::vector<double> at_n = a.state();

  Sim b = make(true);
  b.load(file);
  const double d_load = max_diff(at_n, b.state());
  b.save(file + ".2");
  const bool same_file = !slurp(file).empty() && slurp(file) == slurp(file + ".2");

  a.run(m);
  b.run(m);
  const std::vector<double> ref = a.state();
  const double d_run = max_diff(ref, b.state());
  a.save(file);
  b.save(file + ".2");
  const bool same_end = slurp(file) == slurp(file + ".2");

  Sim c = make(false);
  c.run(n + m);
  const double d_repeat = max_diff(ref, c.state());

  std::printf("%-34s %s  after load %.1e  after %d more steps %.1e  files %s / %s  "
              "run to run %.1e  (%zu values, %zu bytes)\n",
              name.c_str(), lattiflow::to_string(d).c_str(), d_load, m, d_run,
              same_file ? "same" : "DIFFER", same_end ? "same" : "differ", d_repeat, ref.size(),
              slurp(file).size());
  check(max_diff(at_n, ref) > 0, name + ": the state changes in the m steps");
  check(d_load == 0, name + ": the loaded state equals the saved one");
  check(same_file, name + ": load + save gives the same file");
  check(d_run <= tol, name + ": the restarted run equals the uninterrupted one");
  check(d_repeat <= tol, name + ": a run without a checkpoint equals the one that saved");
  if (tol == 0) check(same_end, name + ": both runs save the same file at the end");
  std::remove(file.c_str());
  std::remove((file + ".2").c_str());
}

lattiflow::Config config(Lattice lat, Device d, int nx, int ny, int nz, double tau,
                         Precision p = Precision::Double) {
  lattiflow::Config cfg;
  cfg.lattice = lat;
  cfg.device = d;
  cfg.precision = p;
  cfg.nx = nx;
  cfg.ny = ny;
  cfg.nz = nz;
  cfg.tau = tau;
  return cfg;
}

// Walls at y = 0 and ny - 1.
std::vector<CellId> y_walls(const Solver& s, CellId bottom, CellId top) {
  const auto [nx, ny, nz] = s.shape();
  std::vector<CellId> ids(std::size_t(s.num_cells()), lattiflow::kFluid);
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) {
      ids[(std::size_t(x) * ny) * nz + z] = bottom;
      ids[(std::size_t(x) * ny + ny - 1) * nz + z] = top;
    }
  return ids;
}

// ---------------------------------------------------------------------------
std::shared_ptr<Solver> channel(Lattice lat, Device d, Precision p,
                                lattiflow::Collision collision = lattiflow::Collision::TRT) {
  auto cfg = lat == Lattice::D2Q9 ? config(lat, d, 20, 14, 1, 0.8, p) : config(lat, d, 12, 10, 8, 0.8, p);
  cfg.collision = collision;
  std::shared_ptr<Solver> s = lattiflow::make_solver(cfg);
  const CellId wall = s->add_boundary({BoundaryType::Wall});
  s->set_geometry(y_walls(*s, wall, wall));
  s->set_body_force(1e-5, 0.0, lat == Lattice::D2Q9 ? 0.0 : 2e-6);
  return s;
}

void body_force(Device d, Precision p) {
  restart(p == Precision::Double ? "body force D3Q19" : "body force D3Q19, single", d,
          [=](bool) { return wrap(channel(Lattice::D3Q19, d, p)); }, 40, 30);
}

// The HRR collision keeps no field of its own between steps: its velocity
// gradient is taken from the populations.
void hrr(Device d) {
  restart("body force D2Q9, HRR collision", d, [=](bool) {
    return wrap(channel(Lattice::D2Q9, d, Precision::Double, lattiflow::Collision::HRR));
  }, 40, 30);
}

// Velocity inlet, convective outflow (its ghost populations stay in the
// boundary cells from step to step), walls and an interpolated cylinder.
void boundaries(Device d) {
  restart("inlet, outflow, walls, body", d, [=](bool) {
    std::shared_ptr<Solver> s = lattiflow::make_solver(config(Lattice::D2Q9, d, 48, 18, 1, 0.6));
    const auto [nx, ny, nz] = s->shape();
    const CellId wall = s->add_boundary({BoundaryType::Wall});
    const CellId in = s->add_boundary({BoundaryType::Velocity, {0.04, 0, 0}});
    const CellId out = s->add_boundary({BoundaryType::Outflow});
    auto ids = y_walls(*s, wall, wall);
    for (int y = 1; y < ny - 1; ++y) {
      ids[y] = in;
      ids[std::size_t(nx - 1) * ny + y] = out;
    }
    s->set_geometry(ids);
    s->add_geometry(lattiflow::circle_polygon({14.3, 8.7}, 3.0, 64));
    s->set_uniform(1.0, 0.04, 0.0);
    return wrap(s);
  }, 70, 50);
}

void scalars(Device d) {
  restart("two scalars, buoyancy", d, [=](bool) {
    std::shared_ptr<Solver> s = lattiflow::make_solver(config(Lattice::D2Q9, d, 24, 13, 1, 0.6));
    const auto [nx, ny, nz] = s->shape();
    Boundary hot{BoundaryType::Wall}, cold = hot;
    hot.scalar_bc[0] = cold.scalar_bc[0] = lattiflow::ScalarBC::Value;
    hot.scalar_value[0] = 1.0;
    const CellId h = s->add_boundary(hot), c = s->add_boundary(cold);
    s->set_geometry(y_walls(*s, h, c));
    s->add_scalar(0.05);
    s->add_scalar(0.01);
    std::vector<double> t(std::size_t(s->num_cells())), q(t.size());
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y) {
        t[std::size_t(x) * ny + y] = 1.0 - double(y) / (ny - 1) + 0.05 * std::sin(2 * M_PI * x / nx);
        q[std::size_t(x) * ny + y] = x < nx / 2 ? 1.0 : 0.0;
      }
    s->set_scalar(t, 0);
    s->set_scalar(q, 1);
    s->set_gravity(0.0, -1e-3);
    s->set_buoyancy(0, 1.0, 0.5);
    s->set_buoyancy(1, -0.2, 0.0);
    return wrap(s);
  }, 50, 50);
}

void phase_field(Device d) {
  restart("phase field (drop, ratio 10)", d, [=](bool) {
    std::shared_ptr<Solver> s = lattiflow::make_solver(config(Lattice::D2Q9, d, 32, 28, 1, 0.8));
    const auto [nx, ny, nz] = s->shape();
    lattiflow::PhaseField p;
    p.rho_heavy = 10.0;
    p.sigma = 5e-3;
    s->add_phase_field(p);
    std::vector<double> phi(std::size_t(s->num_cells()));
    for (int x = 0; x < nx; ++x)
      for (int y = 0; y < ny; ++y)  // an ellipse: it oscillates
        phi[std::size_t(x) * ny + y] =
            0.5 - 0.5 * std::tanh(2 * (std::hypot((x - 15.5) / 1.4, y - 13.5) - 6.0) / p.width);
    s->set_phase(phi);
    s->set_body_force(0.0, -1e-6);
    return wrap(s, [](Solver& sim, std::vector<double>& v) {
      append(v, sim.phase());
      append(v, sim.pressure());
    });
  }, 30, 30);
}

// A cylinder on a spring (both axes free) and a second one that turns and
// moves at a given velocity, in a periodic box with a body force.
void ibm_spring(Device d, double tol) {
  restart("IBM: spring-mounted + moving", d, [=](bool) {
    std::shared_ptr<Solver> s = lattiflow::make_solver(config(Lattice::D2Q9, d, 56, 48, 1, 0.6));
    lattiflow::GeometryOptions spring;
    spring.velocity = {0.0, 0.004, 0.0};
    spring.spring.mass = 3.0 * M_PI * 25.0;
    spring.spring.stiffness = spring.spring.mass * std::pow(2 * M_PI / 150.0, 2);
    spring.spring.damping = 0.05;
    spring.spring.dof = {true, true, false};
    lattiflow::GeometryOptions moving;
    moving.velocity = {-0.01, 0.005, 0.0};
    moving.angular_velocity = {0.0, 0.0, 0.002};
    const CellId a = s->add_geometry(lattiflow::circle_polygon({18.3, 24.6}, 5.0, 96), spring);
    const CellId b = s->add_geometry(lattiflow::circle_polygon({40.2, 20.4}, 4.0, 80), moving);
    s->set_body_force(2e-5, 0.0);
    return wrap(s, [a, b](Solver& sim, std::vector<double>& v) {
      for (CellId id : {a, b}) {
        append(v, sim.body_position(id));
        append(v, sim.body_velocity(id));
        append(v, sim.boundary_force(id, {20.0, 20.0, 0.0}));
      }
      for (const lattiflow::BodyRecord& r : sim.body_history(a)) {
        append(v, r.displacement);
        append(v, r.velocity);
        append(v, r.force);
      }
    });
  }, 40, 40, tol);
}

// Running averages, saved between two samples (every 3 steps, 20 steps). The
// solver that loads does not call start_averaging: the file has the settings.
void averages(Device d) {
  restart("running averages", d, [=](bool loads) {
    std::shared_ptr<Solver> s = channel(Lattice::D2Q9, d, Precision::Double);
    if (!loads) s->start_averaging({"velocity", "density"}, 3);
    return wrap(s, [](Solver& sim, std::vector<double>& v) {
      v.push_back(double(sim.averaging_samples()));
      if (sim.averaging_samples() == 0) return;
      append(v, sim.time_average("velocity").values);
      append(v, sim.time_average("density").values);
      append(v, sim.time_covariance("velocity", "density").values);
    });
  }, 20, 25);
}

// Two levels: a channel with a round obstacle inside the fine box, a body
// force, a scalar between a hot and a cold wall with buoyancy.
std::shared_ptr<RefinedSolver> refined_channel(Device d, int nx = 64) {
  std::shared_ptr<RefinedSolver> s = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, nx, 32, 1, 0.7));
  Boundary hot{BoundaryType::Wall}, cold = hot;
  hot.scalar_bc[0] = cold.scalar_bc[0] = lattiflow::ScalarBC::Value;
  hot.scalar_value[0] = 1.0;
  const CellId h = s->add_boundary(hot), c = s->add_boundary(cold), o = s->add_boundary({BoundaryType::Wall});
  s->add_scalar(0.05);
  lattiflow::Refinement r;
  r.boxes = {{{16, 8, 0}, {48, 24, 0}, 1}};
  s->build([=](std::size_t n, const double* x, const double* y, const double*, CellId* ids) {
    for (std::size_t k = 0; k < n; ++k)
      ids[k] = y[k] < 1 ? h : y[k] > 31 ? c : std::hypot(x[k] - 30.0, y[k] - 15.0) < 3.0 ? o : lattiflow::kFluid;
  }, r);
  s->set_scalar_uniform(0.5);
  s->set_body_force(2e-5, 0.0);
  s->set_gravity(0.0, -1e-3);
  s->set_buoyancy(0, 1.0, 0.5);
  return s;
}

void refined(Device d) {
  restart("refined, 2 levels, scalar", d, [=](bool) { return wrap(refined_channel(d)); }, 20, 20);
}

// A file without running averages, loaded by a solver that has collected samples of
// another run (8 steps, a sample every 3): the settings stay, the samples start again.
// The reference starts averaging after the load.
template <class Make, class Mean>
void averages_not_in_file(const std::string& name, const Make& make, const Mean& mean) {
  const std::string file = file_name(name);
  auto saved = make(), ref = make(), sim = make();
  saved->run(10);
  saved->save_checkpoint(file);
  ref->load_checkpoint(file);
  ref->start_averaging({"velocity"}, 3);
  sim->start_averaging({"velocity"}, 3);
  sim->run(8);
  sim->load_checkpoint(file);
  const long long after_load = sim->averaging_samples();
  ref->run(7);
  sim->run(7);
  const double diff = max_diff(mean(*ref), mean(*sim));
  std::printf("%s: %lld samples after the load, then %lld (reference %lld), max|d mean u| %.1e\n",
              name.c_str(), after_load, sim->averaging_samples(), ref->averaging_samples(), diff);
  check(after_load == 0, name + ": no sample of the earlier run after the load");
  check(sim->averaging_samples() == ref->averaging_samples() && diff == 0,
        name + ": the averages are those of the restarted run");
  std::remove(file.c_str());
}
void averages_not_in_file(Device d) {
  averages_not_in_file("file without averages", [=] { return channel(Lattice::D2Q9, d, Precision::Double); },
                       [](Solver& s) { return s.time_average("velocity").values; });
  averages_not_in_file("file without averages, refined", [=] { return refined_channel(d); },
                       [](RefinedSolver& s) { return s.derived("time_average", 1, "velocity").values; });
}

void refined_ibm(Device d, double tol) {
  restart("refined, 2 levels, moving IBM", d, [=](bool) {
    std::shared_ptr<RefinedSolver> s = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, 64, 64, 1, 0.7));
    lattiflow::GeometryOptions o;
    o.method = lattiflow::WallMethod::IBM;
    o.velocity = {0.01, 0.004, 0.0};
    o.angular_velocity = {0.0, 0.0, 0.003};
    const CellId id = s->add_geometry(lattiflow::circle_polygon({30.3, 33.6}, 5.0, 96), o);
    lattiflow::Refinement r;
    r.boxes = {{{16, 16, 0}, {48, 48, 0}, 1}};
    s->build({}, r);
    s->set_body_force(1e-5, 0.0);
    return wrap(s, {id});
  }, 20, 20, tol);
}

// ---------------------------------------------------------------------------
// load must throw std::runtime_error with a message that contains `word`.
template <class S>
void refuses(S& sim, const std::string& file, const std::string& word, const std::string& what) {
  std::string message = "no error";
  try {
    sim.load_checkpoint(file);
  } catch (const std::runtime_error& e) {
    message = e.what();
  } catch (const std::exception& e) {
    message = std::string("another exception: ") + e.what();
  }
  const bool ok = message.find(word) != std::string::npos && message.find(file) != std::string::npos;
  std::printf("  %-28s -> %s\n", what.c_str(), message.c_str());
  check(ok, what + ": error names '" + word + "' and the file");
}

// A cylinder on a spring (both axes free) and a moving one on level 1 of a grid
// with level-0 blocks at x > 64, with a body force: the history goes on from the file.
void refined_spring(Device d, double tol) {
  const auto make = [=](bool on_spring) {
    std::shared_ptr<RefinedSolver> s = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, 96, 48, 1, 0.6));
    lattiflow::GeometryOptions spring;
    spring.velocity = {0.0, 0.004, 0.0};
    if (on_spring) {
      spring.spring.mass = 3.0 * M_PI * 9.0;
      spring.spring.stiffness = spring.spring.mass * std::pow(2 * M_PI / 150.0, 2);
      spring.spring.damping = 0.05;
      spring.spring.dof = {true, true, false};
    }
    lattiflow::GeometryOptions moving;
    moving.velocity = {-0.01, 0.005, 0.0};
    moving.angular_velocity = {0.0, 0.0, 0.002};
    const CellId a = s->add_geometry(lattiflow::circle_polygon({20.3, 24.6}, 3.0, 96), spring);
    const CellId b = s->add_geometry(lattiflow::circle_polygon({44.2, 22.4}, 2.5, 80), moving);
    lattiflow::Refinement r;
    r.boxes.push_back({{8, 8, 0}, {56, 40, 0}, 1});
    s->build({}, r);
    s->set_body_force(2e-5, 0.0);
    return std::tuple(s, a, b);
  };
  restart("refined, 2 levels, spring-mounted + moving", d, [=](bool) {
    const auto t = make(true);
    return wrap(std::get<0>(t), {std::get<1>(t), std::get<2>(t)}, std::get<1>(t));
  }, 40, 40, tol);
  const std::string file = file_name("refined_spring");
  std::get<0>(make(true))->save_checkpoint(file);
  refuses(*std::get<0>(make(false)), file, "immersed bodies is 2 (spring-mounted: 1) in the file but 2",
          "refined: body without its spring");
  std::remove(file.c_str());
}

void errors() {
  std::printf("Files that do not fit the solver\n");
  const Device d = Device::CPU;
  const std::string file = file_name("errors"), fine = file_name("errors_refined"),
                    bad = file_name("errors_bad");
  auto sim = channel(Lattice::D3Q19, d, Precision::Double);
  sim->run(5);
  sim->save_checkpoint(file);
  auto ref = refined_channel(d);
  ref->run(2);
  ref->save_checkpoint(fine);

  auto cfg = config(Lattice::D3Q19, d, 12, 10, 8, 0.8);
  cfg.nx = 14;
  refuses(*lattiflow::make_solver(cfg), file, "nx is 12 in the file but 14", "other grid size");
  cfg.nx = 12;
  cfg.lattice = Lattice::D3Q27;
  refuses(*lattiflow::make_solver(cfg), file, "lattice is D3Q19 in the file but D3Q27", "other lattice");
  cfg.lattice = Lattice::D3Q19;
  if (lattiflow::single_precision_available()) {
    cfg.precision = Precision::Single;
    refuses(*lattiflow::make_solver(cfg), file, "precision is double in the file but single",
            "other precision");
  }
  cfg.precision = Precision::Double;
  {
    auto other = lattiflow::make_solver(cfg);  // no walls
    refuses(*other, file, "boundary cells is", "other geometry");
    other->add_scalar(0.1);
    refuses(*other, file, "scalars is 0 in the file but 1", "other number of scalars");
  }
  refuses(*lattiflow::make_solver(config(Lattice::D2Q9, d, 64, 32, 1, 0.7)), fine,
          "solver is refined in the file but regular", "file of the refined solver");
  refuses(*refined_channel(d, 80), fine, "nx is 64 in the file but 80", "refined: other grid size");
  {
    auto other = lattiflow::make_refined_solver(config(Lattice::D2Q9, d, 64, 32, 1, 0.7));
    other->add_scalar(0.05);
    other->build({}, {});  // no refinement
    refuses(*other, fine, "levels is 2 in the file but 1", "refined: other levels");
  }

  // A failed load leaves the solver as it was.
  auto same = channel(Lattice::D3Q19, d, Precision::Double);
  same->run(3);
  const auto before = same->populations();
  std::string whole = slurp(file);
  std::ofstream(bad, std::ios::binary).write(whole.data(), std::streamsize(whole.size() / 2));
  refuses(*same, bad, "incomplete", "half of a file");
  whole[20] = 2;  // the format version: bytes 20 to 23, after the magic and the byte-order mark
  std::ofstream(bad, std::ios::binary).write(whole.data(), std::streamsize(whole.size()));
  refuses(*same, bad, "format version is 2 in the file but 1", "other format version");
  std::ofstream(bad, std::ios::binary) << "this is not a checkpoint, but it is long enough to be read";
  refuses(*same, bad, "not a LattiFlow checkpoint", "another kind of file");
  refuses(*same, file_name("errors_missing"), "cannot open", "no file");
  check(max_diff(before, same->populations()) == 0 && same->time_step() == 3,
        "a refused file leaves the solver unchanged");
  same->load_checkpoint(file);  // and the right file still loads
  check(same->time_step() == 5 && max_diff(same->populations(), sim->populations()) == 0,
        "the right file loads after the refused ones");
  for (const std::string& f : {file, fine, bad}) std::remove(f.c_str());
}

void all(Device d) {
  // IBM: exact with one CPU thread, round-off otherwise (see the top of the file).
  const double ibm_tol = d == Device::CPU && threads == 1 ? 0.0 : 1e-10;
  for (Precision p : precisions()) body_force(d, p);
  hrr(d);
  boundaries(d);
  scalars(d);
  phase_field(d);
  ibm_spring(d, ibm_tol);
  averages(d);
  refined(d);
  averages_not_in_file(d);
  refined_ibm(d, ibm_tol);
  refined_spring(d, ibm_tol);
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i)
    if (std::strncmp(argv[i], "--kokkos-num-threads=", 21) == 0) threads = std::atoi(argv[i] + 21);
  lattiflow::ScopeGuard kokkos(argc, argv);
  std::printf("Restart: max |difference| to the run that was not interrupted (%d CPU threads)\n", threads);
  all(Device::CPU);
  if (lattiflow::gpu_available() && threads != 1) all(Device::GPU);  // the GPU cases once is enough
  errors();
  std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}
