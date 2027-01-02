// lattiflow._core: thin nanobind layer over the public C++ API (lattiflow.hpp,
// refined.hpp, geometry.hpp, vtk.hpp).
//
// Arrays cross the boundary flattened (C order); the pure-Python package
// (python/lattiflow/__init__.py) reshapes them and offers the friendly API.
// Results are handed to NumPy without an extra copy: the std::vector filled
// by the solver is moved into a capsule that owns the memory.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "lattiflow/vtk.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// Names of the schemes of a scalar in Python (lattiflow/schemes.py), in the order of ScalarScheme.
constexpr const char* kSchemes[] = {"lattice",    "weno5",       "fv",          "fv-minmod",
                                    "fv-upwind3", "fv-upwind1", "fv-centered2"};
lattiflow::ScalarScheme scheme_named(const std::string& name) {
  for (int i = 0; i < int(std::size(kSchemes)); ++i)
    if (name == kSchemes[i]) return lattiflow::ScalarScheme(i);
  throw std::invalid_argument("unknown scheme '" + name + "' of a scalar");
}

template <class T>
using Flat = nb::ndarray<nb::numpy, T, nb::ndim<1>>;
template <class T>
using FlatIn = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Hand a std::vector to NumPy without copying it.
template <class T>
Flat<T> to_numpy(std::vector<T>&& v) {
  auto* heap = new std::vector<T>(std::move(v));
  nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return Flat<T>(heap->data(), {heap->size()}, owner);
}

template <class T>
std::vector<T> to_vector(const FlatIn<T>& a) {
  return std::vector<T>(a.data(), a.data() + a.shape(0));
}

// A Python function that a RefinedSolver keeps. The solver copies and drops what it keeps also
// inside run(), which releases the GIL: copies of this holder do not touch Python, and the last
// one frees the function with the GIL.
std::shared_ptr<nb::callable> kept(nb::callable cb) {
  return std::shared_ptr<nb::callable>(new nb::callable(std::move(cb)), [](nb::callable* p) {
    nb::gil_scoped_acquire locked;
    delete p;
  });
}

// A per-cell field of RefinedSolver.set_scalar_source / set_sponge: None
// (empty), a function of (x, y, z) arrays that returns one value per point,
// or a flat array on the level-0 grid (interpolated: lattiflow::level0_field).
lattiflow::ScalarFn refined_field(const lattiflow::RefinedSolver& sim, nb::object field) {
  if (field.is_none()) return {};
  if (nb::isinstance<nb::callable>(field)) {
    const auto cb = kept(nb::cast<nb::callable>(field));
    return [cb](std::size_t n, const double* x, const double* y, const double* z, double* values) {
      // run() releases it, and may make new blocks (set_adaptive_refinement())
      nb::gil_scoped_acquire locked;
      nb::object r = (*cb)(to_numpy(std::vector<double>(x, x + n)),
                        to_numpy(std::vector<double>(y, y + n)),
                        to_numpy(std::vector<double>(z, z + n)));
      auto a = nb::cast<FlatIn<double>>(r);
      if (a.shape(0) != n)
        throw std::invalid_argument("the field function returned " + std::to_string(a.shape(0)) +
                                    " values for " + std::to_string(n) + " points");
      std::copy(a.data(), a.data() + n, values);
    };
  }
  const lattiflow::Config& c = sim.config();
  return lattiflow::level0_field(to_vector(nb::cast<FlatIn<double>>(field)), {c.nx, c.ny, c.nz});
}

// A velocity function of RefinedSolver: called with (x, y, z) arrays, returns
// dim * n values (component by component).
lattiflow::VectorFn refined_velocity(nb::callable function, int dim, const char* what) {
  const auto cb = kept(std::move(function));
  return [cb, dim, what](std::size_t n, const double* x, const double* y, const double* z,
                         double* u) {
    // run() releases it, and may make new blocks (set_adaptive_refinement())
    nb::gil_scoped_acquire locked;
    nb::object r = (*cb)(to_numpy(std::vector<double>(x, x + n)),
                      to_numpy(std::vector<double>(y, y + n)),
                      to_numpy(std::vector<double>(z, z + n)));
    auto a = nb::cast<FlatIn<double>>(r);
    if (a.shape(0) != std::size_t(dim) * n)
      throw std::invalid_argument(std::string(what) + " returned " + std::to_string(a.shape(0)) +
                                  " values for " + std::to_string(n) + " points; expected dim * n");
    for (std::size_t k = 0; k < n; ++k)
      for (int c = 0; c < 3; ++c) u[3 * k + c] = c < dim ? a.data()[c * n + k] : 0.0;
  };
}

// Objective of Solver.objective()/adjoint() from (possibly empty) flat arrays.
lattiflow::Objective make_objective(const FlatIn<double>& a, const FlatIn<double>& b,
                                    const FlatIn<double>& c, const FlatIn<double>& ut,
                                    double dissipation, int force_id,
                                    std::array<double, 3> force_direction) {
  if (force_id < 0 || force_id > 127) throw std::invalid_argument("force_id must be 0..127");
  lattiflow::Objective o;
  o.density_weight = to_vector(a);
  o.momentum_weight = to_vector(b);
  o.velocity_weight = to_vector(c);
  o.velocity_target = to_vector(ut);
  o.dissipation = dissipation;
  o.force_id = lattiflow::CellId(force_id);
  o.force_direction = force_direction;
  return o;
}

// Scalar terms of the Objective (solvers with scalars).
void add_scalar_terms(lattiflow::Objective& o, const FlatIn<double>& sw, const FlatIn<double>& sq,
                      int flux_id, int flux_scalar, double flux_scale) {
  if (flux_id < 0 || flux_id > 127) throw std::invalid_argument("scalar_flux_id must be 0..127");
  o.scalar_weight = to_vector(sw);
  o.scalar_flux_weight = to_vector(sq);
  o.scalar_flux_id = lattiflow::CellId(flux_id);
  o.scalar_flux_scalar = flux_scalar;
  o.scalar_flux_scale = flux_scale;
}

// A view of solver memory as a framework-neutral array (DLPack: __dlpack__,
// __dlpack_device__; numpy / cupy / torch .from_dlpack), no copy. It keeps the
// Python solver `owner` alive. Axis `drop` (the z axis of a 2D solver) is
// removed, or none if drop < 0.
nb::ndarray<nb::array_api> wrap(const lattiflow::DeviceArray& a, int drop, nb::handle owner) {
  std::vector<std::size_t> shape;
  std::vector<std::int64_t> strides;
  for (int k = 0; k < int(a.shape.size()); ++k) {
    if (k == drop) continue;
    shape.push_back(std::size_t(a.shape[k]));
    strides.push_back(a.strides[k]);
  }
  return nb::ndarray<nb::array_api>(a.data, shape.size(), shape.data(), owner, strides.data(),
                       a.bits == 32 ? nb::dtype<float>() : nb::dtype<double>(),
                       a.gpu ? nb::device::cuda::value : nb::device::cpu::value, a.device_id);
}

// A post-processing input: a field by name, or an array of any framework
// (NumPy, CuPy, ... through DLPack; float32 or float64, any strides) when
// `has_array`. The array must stay alive while the FieldRef is used.
lattiflow::FieldRef field_ref(const std::string& name, const nb::ndarray<>& a, bool has_array) {
  if (!has_array) return lattiflow::FieldRef(name);
  lattiflow::DeviceArray d;
  d.data = a.data();
  if (a.dtype() == nb::dtype<double>()) d.bits = 64;
  else if (a.dtype() == nb::dtype<float>()) d.bits = 32;
  else throw std::invalid_argument("post-processing arrays must be float32 or float64");
  for (std::size_t k = 0; k < a.ndim(); ++k) {
    d.shape.push_back(std::int64_t(a.shape(k)));
    d.strides.push_back(a.stride(k));
  }
  d.gpu = a.device_type() == nb::device::cuda::value;
  if (!d.gpu && a.device_type() != nb::device::cpu::value)
    throw std::invalid_argument("post-processing arrays must be in host or CUDA memory");
  d.device_id = a.device_id();
  return lattiflow::FieldRef(d);
}

// Host results: (flat values, shape) for the Python side to reshape.
nb::tuple field_data(lattiflow::FieldData&& d) {
  return nb::make_tuple(to_numpy(std::move(d.values)), d.shape);
}

nb::dict nusselt_dict(const lattiflow::Nusselt& n) {
  nb::dict d;
  d["wall"] = n.wall;
  d["wall_low"] = n.wall_low;
  d["wall_high"] = n.wall_high;
  d["volume"] = n.volume;
  d["dissipation_u"] = n.dissipation_u;
  d["dissipation_t"] = n.dissipation_t;
  d["delta"] = n.delta;
  d["height"] = n.height;
  d["rayleigh"] = n.rayleigh;
  d["prandtl"] = n.prandtl;
  return d;
}

// Probe cells from an (n, 3) int array (z = 0 in 2D).
std::vector<std::array<int, 3>> to_cells(const FlatIn<int>& c) {
  if (c.shape(0) % 3) throw std::invalid_argument("probe cells need (x, y, z) triples");
  std::vector<std::array<int, 3>> cells(c.shape(0) / 3);
  for (std::size_t k = 0; k < cells.size(); ++k)
    cells[k] = {c.data()[3 * k], c.data()[3 * k + 1], c.data()[3 * k + 2]};
  return cells;
}

lattiflow::BoundaryType parse_boundary(const std::string& kind) {
  if (kind == "wall") return lattiflow::BoundaryType::Wall;
  if (kind == "velocity" || kind == "inlet") return lattiflow::BoundaryType::Velocity;
  if (kind == "pressure" || kind == "outlet") return lattiflow::BoundaryType::Pressure;
  if (kind == "outflow") return lattiflow::BoundaryType::Outflow;
  if (kind == "free_slip" || kind == "symmetry" || kind == "stress_free")
    return lattiflow::BoundaryType::FreeSlip;
  if (kind == "partial_slip") return lattiflow::BoundaryType::PartialSlip;
  if (kind == "zero_gradient") return lattiflow::BoundaryType::ZeroGradient;
  if (kind == "pressure_extrapolated") return lattiflow::BoundaryType::PressureExtrapolated;
  throw std::invalid_argument("unknown boundary kind '" + kind +
                              "' (use 'wall', 'velocity', 'pressure', 'outflow', 'free_slip', "
                              "'symmetry', 'stress_free', 'partial_slip', 'zero_gradient' or "
                              "'pressure_extrapolated')");
}

// Array name, field, factor, offset (lattiflow::VtkUnit).
using VtkUnits = std::vector<std::tuple<std::string, std::string, double, double>>;

lattiflow::VtkOptions make_vtk_options(const std::vector<std::string>& fields, bool single,
                                       std::array<double, 3> spacing, std::array<double, 3> origin,
                                       const VtkUnits& units) {
  lattiflow::VtkOptions o;
  for (const auto& [name, field, factor, offset] : units) o.units[name] = {field, factor, offset};
  o.density = o.velocity = o.pressure = o.cell_id = o.scalar = false;
  for (const auto& f : fields) {
    if (f == "density") o.density = true;
    else if (f == "scalar") o.scalar = true;
    else if (f == "velocity") o.velocity = true;
    else if (f == "pressure") o.pressure = true;
    else if (f == "cell_id") o.cell_id = true;
    else o.extra.push_back(f);  // a derived field (Solver::derived checks the name)
  }
  o.single_precision = single;
  o.spacing = spacing;
  o.origin = origin;
  return o;
}

lattiflow::ScalarBC parse_scalar_bc(const std::string& kind) {
  if (kind.empty() || kind == "auto") return lattiflow::ScalarBC::Auto;
  if (kind == "value") return lattiflow::ScalarBC::Value;
  if (kind == "zero_flux") return lattiflow::ScalarBC::ZeroFlux;
  if (kind == "outflow") return lattiflow::ScalarBC::Outflow;
  if (kind == "flux") return lattiflow::ScalarBC::Flux;
  if (kind == "robin") return lattiflow::ScalarBC::Robin;
  throw std::invalid_argument("unknown scalar boundary '" + kind +
                              "' (use 'auto', 'value', 'zero_flux', 'outflow', 'flux' or 'robin')");
}

lattiflow::Config make_config(const std::string& lattice, std::array<int, 3> shape, double tau,
                              const std::string& device, const std::string& precision) {
  lattiflow::Config cfg;
  cfg.lattice = lattiflow::parse_lattice(lattice);
  cfg.device = lattiflow::parse_device(device);
  cfg.precision = lattiflow::parse_precision(precision);
  cfg.nx = shape[0];
  cfg.ny = shape[1];
  cfg.nz = shape[2];
  cfg.tau = tau;
  return cfg;
}

// scalar_bc / scalar: one entry per scalar (index 0, 1, ...).
lattiflow::Boundary make_boundary(const std::string& kind, std::array<double, 3> velocity,
                                  double density, const std::vector<std::string>& scalar_bc,
                                  const std::vector<double>& scalar, double slip_length = 0.0,
                                  double amplitude = 1.0,
                                  const std::vector<double>& transfer = {},
                                  std::array<double, 3> stress = {}, double contact_angle = 90.0,
                                  bool flux_by_area = false) {
  if (scalar_bc.size() > std::size_t(lattiflow::kMaxScalars))
    throw std::invalid_argument("at most " + std::to_string(lattiflow::kMaxScalars) +
                                " scalar boundary entries");
  if (scalar.size() != scalar_bc.size())
    throw std::invalid_argument("scalar and scalar_bc need one entry per scalar");
  lattiflow::Boundary b;
  b.type = parse_boundary(kind);
  b.velocity = velocity;
  b.density = density;
  for (std::size_t s = 0; s < scalar.size(); ++s) {
    b.scalar_bc[s] = parse_scalar_bc(scalar_bc[s]);
    b.scalar_value[s] = scalar[s];
    if (s < transfer.size()) b.scalar_transfer[s] = transfer[s];
  }
  b.slip_length = slip_length;
  b.amplitude = amplitude;
  b.stress = stress;
  b.contact_angle = contact_angle;
  b.flux_by_area = flux_by_area;
  return b;
}

lattiflow::Mesh make_mesh(const FlatIn<double>& vertices, const FlatIn<int>& triangles) {
  if (vertices.shape(0) % 3 || triangles.shape(0) % 3)
    throw std::invalid_argument("mesh arrays must have 3 values per vertex / triangle");
  lattiflow::Mesh m;
  for (std::size_t k = 0; k < vertices.shape(0); k += 3)
    m.vertices.push_back({vertices.data()[k], vertices.data()[k + 1], vertices.data()[k + 2]});
  const int nv = int(m.vertices.size());
  for (std::size_t k = 0; k < triangles.shape(0); k += 3) {
    std::array<int, 3> t = {triangles.data()[k], triangles.data()[k + 1], triangles.data()[k + 2]};
    for (int v : t)
      if (v < 0 || v >= nv) throw std::invalid_argument("triangle refers to a missing vertex");
    m.triangles.push_back(t);
  }
  return m;
}

lattiflow::GeometryOptions make_geometry_options(double scale, std::array<double, 3> offset,
                                                 const std::string& method,
                                                 std::array<double, 3> velocity,
                                                 std::array<double, 3> angular_velocity,
                                                 std::array<double, 6> spring,
                                                 std::array<bool, 3> dof, bool fluid_inside = false) {
  lattiflow::GeometryOptions o;
  o.fluid_inside = fluid_inside;
  o.spring.mass = spring[0];  // spring = (mass, stiffness, damping ratio, inertia, torsion, density)
  o.spring.stiffness = spring[1];
  o.spring.damping = spring[2];
  o.spring.inertia = spring[3];
  o.spring.torsion = spring[4];
  o.density = spring[5];
  o.spring.dof = dof;
  o.placement.scale = scale;
  o.placement.offset = offset;
  o.velocity = velocity;
  o.angular_velocity = angular_velocity;
  if (method == "auto") o.method = lattiflow::WallMethod::Auto;
  else if (method == "interpolated") o.method = lattiflow::WallMethod::Interpolated;
  else if (method == "staircase") o.method = lattiflow::WallMethod::Staircase;
  else if (method == "ibm") o.method = lattiflow::WallMethod::IBM;
  else
    throw std::invalid_argument("unknown wall method '" + method +
                                "' (use 'auto', 'interpolated', 'staircase' or 'ibm')");
  return o;
}

std::pair<Flat<double>, Flat<int>> mesh_arrays(const lattiflow::Mesh& m) {
  std::vector<double> v;
  std::vector<int> t;
  for (const auto& p : m.vertices) v.insert(v.end(), p.begin(), p.end());
  for (const auto& p : m.triangles) t.insert(t.end(), p.begin(), p.end());
  return {to_numpy(std::move(v)), to_numpy(std::move(t))};
}

lattiflow::PorousZone make_porous(double porosity, double permeability, double forchheimer) {
  lattiflow::PorousZone z;
  z.porosity = porosity;
  z.permeability = permeability;
  z.forchheimer = forchheimer;
  return z;
}

// ---------------------------------------------------------------------------
// Lifetime. Kokkos must be finalised after every solver has released its
// device memory, but Python may still hold solvers when the interpreter exits.
// So all live solvers are tracked and released first by finalize().
// ---------------------------------------------------------------------------
// Anything holding device memory that finalize() must release first.
struct Releasable {
  virtual void release() = 0;
};
std::set<Releasable*>& live_solvers() {
  static std::set<Releasable*> s;
  return s;
}
bool g_shut_down = false;

void initialize(const std::vector<std::string>& args) {
  if (g_shut_down)
    throw std::runtime_error("LattiFlow was shut down and cannot be restarted in this process");
  if (lattiflow::is_initialized()) return;
  std::vector<std::string> store{"lattiflow"};
  store.insert(store.end(), args.begin(), args.end());
  std::vector<char*> argv;
  for (auto& s : store) argv.push_back(s.data());
  argv.push_back(nullptr);
  int argc = int(store.size());
  lattiflow::initialize(argc, argv.data());
}

class PySolver : public Releasable {
 public:
  PySolver(const std::string& lattice, std::array<int, 3> shape, double tau,
           const std::string& device, const std::string& precision,
           const std::string& collision, double trt_lambda, double smagorinsky,
           double hrr_sigma, const std::string& equilibrium, const std::string& forcing) {
    initialize({});
    lattiflow::Config cfg = make_config(lattice, shape, tau, device, precision);
    cfg.collision = lattiflow::parse_collision(collision);
    cfg.trt_lambda = trt_lambda;
    cfg.smagorinsky = smagorinsky;
    cfg.hrr_sigma = hrr_sigma;
    cfg.equilibrium = lattiflow::parse_equilibrium(equilibrium);
    cfg.forcing = lattiflow::parse_force_term(forcing);
    sim_ = lattiflow::make_solver(cfg);
    live_solvers().insert(this);
  }
  ~PySolver() { live_solvers().erase(this); }
  PySolver(const PySolver&) = delete;
  PySolver& operator=(const PySolver&) = delete;

  lattiflow::Solver& s() const {
    if (!sim_) throw std::runtime_error("this solver was released because LattiFlow was shut down");
    return *sim_;
  }
  void release() override { sim_.reset(); }

 private:
  std::unique_ptr<lattiflow::Solver> sim_;
};

class PyRefined : public Releasable {
 public:
  PyRefined(const std::string& lattice, std::array<int, 3> shape, double tau,
            const std::string& device, const std::string& precision, int block_size,
            const std::string& collision, double trt_lambda, double smagorinsky,
            double hrr_sigma, const std::string& forcing) {
    initialize({});
    lattiflow::Config cfg = make_config(lattice, shape, tau, device, precision);
    cfg.collision = lattiflow::parse_collision(collision);
    cfg.trt_lambda = trt_lambda;
    cfg.smagorinsky = smagorinsky;
    cfg.hrr_sigma = hrr_sigma;
    cfg.forcing = lattiflow::parse_force_term(forcing);
    sim_ = lattiflow::make_refined_solver(cfg, block_size);
    live_solvers().insert(this);
  }
  ~PyRefined() { live_solvers().erase(this); }
  PyRefined(const PyRefined&) = delete;
  PyRefined& operator=(const PyRefined&) = delete;

  lattiflow::RefinedSolver& s() const {
    if (!sim_) throw std::runtime_error("this solver was released because LattiFlow was shut down");
    return *sim_;
  }
  void release() override { sim_.reset(); }

 private:
  std::unique_ptr<lattiflow::RefinedSolver> sim_;
};

void finalize() {
  // A solver can hold a Python function that holds another solver, whose destructor then changes the set during release().
  while (!live_solvers().empty()) {
    Releasable* p = *live_solvers().begin();
    live_solvers().erase(live_solvers().begin());
    p->release();
  }
  if (lattiflow::is_initialized()) lattiflow::finalize();
  g_shut_down = true;
}

}  // namespace

NB_MODULE(_core, m) {
  // The operations of lattiflow::Formula by name (python/lattiflow/reactions.py).
  m.def("formula_operations", [] {
    using F = lattiflow::Formula;
    return std::map<std::string, int>{
            {"Constant", F::Constant}, {"X", F::X}, {"Y", F::Y}, {"Z", F::Z},
            {"Time", F::Time}, {"ShearRate", F::ShearRate}, {"VelocityX", F::VelocityX},
            {"VelocityY", F::VelocityY}, {"VelocityZ", F::VelocityZ}, {"Scalar", F::Scalar},
            {"Add", F::Add}, {"Subtract", F::Subtract}, {"Multiply", F::Multiply},
            {"Divide", F::Divide}, {"Power", F::Power}, {"Minimum", F::Minimum},
            {"Maximum", F::Maximum}, {"Less", F::Less}, {"LessEqual", F::LessEqual},
            {"Where", F::Where}, {"Exp", F::Exp}, {"Log", F::Log}, {"Sqrt", F::Sqrt}, {"Sin", F::Sin},
            {"Cos", F::Cos}, {"Tanh", F::Tanh}, {"Abs", F::Abs}, {"Decay", F::Decay},
            {"Logistic", F::Logistic}, {"MichaelisMenten", F::MichaelisMenten},
            {"SecondOrder", F::SecondOrder}};
  });
  m.doc() = "LattiFlow C++ core (use the 'lattiflow' package instead of this module)";

  m.def("initialize", &initialize, "args"_a = std::vector<std::string>{},
        "Start Kokkos with optional command-line style arguments.");
  m.def("finalize", &finalize, "Release all solvers and shut Kokkos down.");
  m.def("is_initialized", &lattiflow::is_initialized);
  m.def("num_threads", &lattiflow::num_threads, "CPU threads of the running backend.");
  m.def("load_stl", [](const std::string& path) { return mesh_arrays(lattiflow::load_stl(path)); });
  m.def("save_stl", [](const FlatIn<double>& v, const FlatIn<int>& t, const std::string& path) {
    lattiflow::save_stl(make_mesh(v, t), path);
  });
  m.def("close_ends", [](const FlatIn<double>& v, const FlatIn<int>& t) {
    return mesh_arrays(lattiflow::close_ends(make_mesh(v, t)));
  });
  m.def("sphere_mesh", [](std::array<double, 3> c, double r, int subdivisions) {
    return mesh_arrays(lattiflow::sphere_mesh(c, r, subdivisions));
  });
  m.def("gpu_available", &lattiflow::gpu_available);
  m.def("single_precision_available", &lattiflow::single_precision_available,
        "False if this build has double precision only (CMake option LATTIFLOW_SINGLE_PRECISION).");
  m.def("refined_block_sizes", &lattiflow::refined_block_sizes,
        "The block sizes of RefinedSolver in this build (CMake option LATTIFLOW_BLOCK_SIZES).");
  m.def("refined_3d_available", &lattiflow::refined_3d_available,
        "False if this build was configured with -DLATTIFLOW_REFINED_3D=OFF: then a 3D "
        "RefinedSolver (D3Q19, D3Q27) cannot be created.");
  m.def("sponge_ramp", [](std::array<int, 3> shape, std::array<double, 6> widths, double rate) {
    return to_numpy(lattiflow::sponge_ramp(shape, widths, rate));
  });

  nb::class_<PySolver>(m, "Solver")
      .def(nb::init<const std::string&, std::array<int, 3>, double, const std::string&,
                    const std::string&, const std::string&, double, double, double,
                    const std::string&, const std::string&>(),
           "lattice"_a, "shape"_a, "tau"_a, "device"_a, "precision"_a, "collision"_a = "bgk",
           "trt_lambda"_a = 3.0 / 16.0, "smagorinsky"_a = 0.0, "hrr_sigma"_a = 0.995,
           "equilibrium"_a = "standard", "forcing"_a = "guo")
      // description
      .def_prop_ro("lattice", [](const PySolver& p) { return lattiflow::to_string(p.s().config().lattice); })
      .def_prop_ro("device", [](const PySolver& p) { return lattiflow::to_string(p.s().config().device); })
      .def_prop_ro("precision",
                   [](const PySolver& p) { return lattiflow::to_string(p.s().config().precision); })
      .def_prop_ro("backend", [](const PySolver& p) { return p.s().backend(); })
      .def_prop_ro("dim", [](const PySolver& p) { return p.s().dim(); })
      .def_prop_ro("q", [](const PySolver& p) { return p.s().q(); })
      .def_prop_ro("shape", [](const PySolver& p) { return p.s().shape(); })
      .def_prop_ro("tau", [](const PySolver& p) { return p.s().config().tau; })
      .def_prop_ro("collision",
                   [](const PySolver& p) { return lattiflow::to_string(p.s().config().collision); })
      .def_prop_ro("trt_lambda", [](const PySolver& p) { return p.s().config().trt_lambda; })
      .def_prop_ro("smagorinsky", [](const PySolver& p) { return p.s().config().smagorinsky; })
      .def_prop_ro("hrr_sigma", [](const PySolver& p) { return p.s().config().hrr_sigma; })
      .def_prop_ro("equilibrium",
                   [](const PySolver& p) { return lattiflow::to_string(p.s().config().equilibrium); })
      .def_prop_ro("forcing",
                   [](const PySolver& p) { return lattiflow::to_string(p.s().config().forcing); })
      .def_prop_ro("viscosity", [](const PySolver& p) { return p.s().viscosity(); })
      .def_prop_ro("num_cells", [](const PySolver& p) { return p.s().num_cells(); })
      .def_prop_ro("num_fluid_cells", [](const PySolver& p) { return p.s().num_fluid_cells(); })
      .def_prop_ro("memory_bytes", [](const PySolver& p) { return p.s().memory_bytes(); })
      .def_prop_ro("time_step", [](const PySolver& p) { return p.s().time_step(); })
      .def_prop_ro("last_mlups", [](const PySolver& p) { return p.s().last_mlups(); })
      .def_prop_ro("last_run_seconds", [](const PySolver& p) { return p.s().last_run_seconds(); })
      // state
      .def("set_uniform",
           [](PySolver& p, double rho, double ux, double uy, double uz) {
             p.s().set_uniform(rho, ux, uy, uz);
           })
      .def("set_fields",
           [](PySolver& p, const FlatIn<double>& rho, const FlatIn<double>& u) {
             p.s().set_fields(to_vector(rho), to_vector(u));
           })
      .def("add_boundary",
           [](PySolver& p, const std::string& kind, std::array<double, 3> velocity,
              double density, const std::vector<std::string>& scalar_bc,
              const std::vector<double>& scalar, double slip_length, double amplitude,
              const std::vector<double>& transfer, std::array<double, 3> stress,
              double contact_angle) {
             return int(p.s().add_boundary(make_boundary(kind, velocity, density, scalar_bc,
                                                         scalar, slip_length, amplitude, transfer,
                                                         stress, contact_angle)));
           })
      .def("set_boundary_profile",
           [](PySolver& p, int id, const FlatIn<double>& u) {
             if (id < 1 || id > 127) throw std::invalid_argument("boundary id must be 1..127");
             p.s().set_boundary_profile(lattiflow::CellId(id), to_vector(u));
           })
      .def("add_geometry_mesh",
           [](PySolver& p, const FlatIn<double>& vertices, const FlatIn<int>& triangles,
              double scale, std::array<double, 3> offset, const std::string& method,
              std::array<double, 3> velocity, std::array<double, 3> omega,
              std::array<double, 6> spring, std::array<bool, 3> dof, bool fluid_inside) {
             return int(p.s().add_geometry(
                 make_mesh(vertices, triangles),
                 make_geometry_options(scale, offset, method, velocity, omega, spring, dof, fluid_inside)));
           })
      .def("add_geometry_polygon",
           [](PySolver& p, const FlatIn<double>& points, double scale,
              std::array<double, 3> offset, const std::string& method,
              std::array<double, 3> velocity, std::array<double, 3> omega,
              std::array<double, 6> spring, std::array<bool, 3> dof, bool fluid_inside) {
             if (points.shape(0) % 2) throw std::invalid_argument("polygon needs (x, y) pairs");
             lattiflow::Polygon poly;
             for (std::size_t k = 0; k < points.shape(0); k += 2)
               poly.points.push_back({points.data()[k], points.data()[k + 1]});
             return int(p.s().add_geometry(
                 poly, make_geometry_options(scale, offset, method, velocity, omega, spring, dof, fluid_inside)));
           })
      .def("mark_opening",
           [](PySolver& p, int id, std::array<double, 3> centre, std::array<double, 3> normal, double radius) {
             if (id < 1 || id > 255) throw std::invalid_argument("mark_opening: id must be 1..255");
             p.s().mark_opening(lattiflow::CellId(id), {centre, normal, radius});
           })
      .def("set_body_motion",
           [](PySolver& p, int id, std::array<double, 3> velocity, std::array<double, 3> omega) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             p.s().set_body_motion(lattiflow::CellId(id), velocity, omega);
           })
      .def("add_particles",
           [](PySolver& p, const FlatIn<double>& start, double diameter, double density) {
             return p.s().add_particles(to_vector(start), diameter, density);
           })
      .def("particle_limits", [](const PySolver& p, int id) { return p.s().particle_limits(id); })
      .def("particle_positions", [](const PySolver& p, int id) { return to_numpy(p.s().particle_positions(id)); })
      .def("body_position",
           [](const PySolver& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             return p.s().body_position(lattiflow::CellId(id));
           })
      .def("body_displacement",
           [](const PySolver& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             return p.s().body_displacement(lattiflow::CellId(id));
           })
      .def("body_velocity",
           [](const PySolver& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             return p.s().body_velocity(lattiflow::CellId(id));
           })
      .def("body_history",  // flat: 18 values per step (displacement, velocity, force, angle, angular velocity, torque)
           [](PySolver& p, int id, bool clear) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             std::vector<double> v;
             for (const auto& r : p.s().body_history(lattiflow::CellId(id), clear)) {
               v.insert(v.end(), r.displacement.begin(), r.displacement.end());
               v.insert(v.end(), r.velocity.begin(), r.velocity.end());
               v.insert(v.end(), r.force.begin(), r.force.end());
               v.insert(v.end(), r.angle.begin(), r.angle.end());
               v.insert(v.end(), r.angular_velocity.begin(), r.angular_velocity.end());
               v.insert(v.end(), r.torque.begin(), r.torque.end());
             }
             return to_numpy(std::move(v));
           })
      .def("boundary_force",
           [](const PySolver& p, int id, std::array<double, 3> centre) {
             if (id < 1 || id > 255)  // a boundary, a body or a porous zone
               throw std::invalid_argument("boundary id must be 1..255");
             return p.s().boundary_force(lattiflow::CellId(id), centre);
           })
      .def("boundary_flow",
           [](const PySolver& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
             return p.s().boundary_flow(lattiflow::CellId(id));
           })
      .def("scalar_flux",
           [](PySolver& p, int id, int i) {
             if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
             return p.s().scalar_flux(lattiflow::CellId(id), i);
           })
      .def("add_porous",
           [](PySolver& p, double porosity, double permeability, double forchheimer) {
             return int(p.s().add_porous(make_porous(porosity, permeability, forchheimer)));
           })
      .def("move_porous",
           [](PySolver& p, int id, std::array<int, 3> n, double spacing,
              std::array<double, 3> origin, std::array<double, 3> centre,
              const FlatIn<double>& values, std::array<double, 3> velocity,
              std::array<double, 3> omega, std::array<double, 6> spring, std::array<bool, 3> dof) {
             if (id < 128 || id > 255) throw std::invalid_argument("porous id must be 128..255");
             p.s().move_porous(lattiflow::CellId(id),
                               lattiflow::PorousCoverage{n, spacing, origin, centre, to_vector(values)},
                               make_geometry_options(1.0, {0, 0, 0}, "auto", velocity, omega, spring, dof));
           })
      .def("mark_porous",
           [](PySolver& p, int id, const FlatIn<lattiflow::CellId>& inside) {
             if (id < 128 || id > 255) throw std::invalid_argument("porous id must be 128..255");
             p.s().mark_porous(lattiflow::CellId(id), to_vector(inside));
           })
      .def("update_porous",
           [](PySolver& p, int id, double porosity, double permeability, double forchheimer) {
             if (id < 128 || id > 255) throw std::invalid_argument("porous id must be 128..255");
             p.s().update_porous(lattiflow::CellId(id),
                                 make_porous(porosity, permeability, forchheimer));
           })
      .def("update_boundary",
           [](PySolver& p, int id, const std::string& kind, std::array<double, 3> velocity,
              double density, const std::vector<std::string>& scalar_bc,
              const std::vector<double>& scalar, double slip_length, double amplitude,
              const std::vector<double>& transfer, std::array<double, 3> stress,
              double contact_angle, bool flux_by_area) {
             if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
             p.s().update_boundary(lattiflow::CellId(id),
                                   make_boundary(kind, velocity, density, scalar_bc, scalar,
                                                 slip_length, amplitude, transfer, stress,
                                                 contact_angle, flux_by_area));
           })
      // scalars and buoyancy
      .def("add_scalar", [](PySolver& p, double d) { return p.s().add_scalar(d); })
      .def("add_scalar",
           [](PySolver& p, double d, const std::string& scheme, double turbulent_prandtl, int finer) {
             return p.s().add_scalar(d, scheme_named(scheme), turbulent_prandtl, finer);
           }, "diffusivity"_a, "scheme"_a, "turbulent_prandtl"_a = 0.0, "finer"_a = 1)
      .def("set_scalar_bounds",
           [](PySolver& p, int s, double lower, double upper) { p.s().set_scalar_bounds(s, lower, upper); })
      .def("add_ice",
           [](PySolver& p, int temperature, const FlatIn<double>& share, double latent_heat, double melting_point,
              double conductivity, double heat_capacity, int salt, double melting_slope) {
             p.s().add_ice({temperature, latent_heat, melting_point, conductivity, heat_capacity, salt, melting_slope},
                           to_vector(share));
           }, "temperature"_a, "share"_a, "latent_heat"_a, "melting_point"_a, "conductivity"_a, "heat_capacity"_a,
           "salt"_a, "melting_slope"_a)
      .def("add_flat_ice",
           [](PySolver& p, int wall, int temperature, double latent_heat, double melting_point, double conductivity,
              double heat_capacity, int salt, double melting_slope) {
             if (wall < 1 || wall > 255) throw std::invalid_argument("boundary id must be 1..255");
             p.s().add_ice({temperature, latent_heat, melting_point, conductivity, heat_capacity, salt, melting_slope},
                           lattiflow::CellId(wall));
           })
      .def("melting_rate", [](PySolver& p, int wall) {
             if (wall < 1 || wall > 255) throw std::invalid_argument("boundary id must be 1..255");
             return to_numpy(p.s().melting_rate(lattiflow::CellId(wall)));
           })
      .def("ice_needles", [](const PySolver& p) { return p.s().ice_needles(); })
      .def("liquid_fraction", [](const PySolver& p) { return to_numpy(p.s().liquid_fraction()); })
      .def_prop_ro("num_scalars", [](const PySolver& p) { return p.s().num_scalars(); })
      .def("scalar_diffusivity", [](const PySolver& p, int s) { return p.s().scalar_diffusivity(s); })
      .def("set_scalar_uniform",
           [](PySolver& p, double v, int s) { p.s().set_scalar_uniform(v, s); })
      .def("set_scalar", [](PySolver& p, const FlatIn<double>& c,
                            int s) { p.s().set_scalar(to_vector(c), s); })
      .def("scalar", [](const PySolver& p, int s) { return to_numpy(p.s().scalar(s)); })
      .def("total_scalar", [](const PySolver& p, int s) { return p.s().total_scalar(s); })
      .def("finer_scalar", [](const PySolver& p, int s) { return to_numpy(p.s().finer_scalar(s)); })
      .def("scalar_finer", [](const PySolver& p, int s) { return p.s().scalar_finer(s); })
      .def("set_scalar_source",
           [](PySolver& p, int s, double rate, std::array<double, 3> velocity,
              const FlatIn<double>& field) {
             p.s().set_scalar_source(s, {rate, velocity, to_vector(field)});
           })
      .def("set_scalar_source_rate", [](PySolver& p, int s, double rate) { p.s().set_scalar_source_rate(s, rate); })
      .def("set_reaction",
           [](PySolver& p, int s, const std::vector<int>& op, const std::vector<double>& value) {
             p.s().set_reaction(s, {op, value});
           })
      .def("reaction_speed", [](const PySolver& p) { return p.s().reaction_speed(); })
      // one (op, value) per component, or none
      .def("set_body_force_formula",
           [](PySolver& p, const std::vector<std::vector<int>>& op, const std::vector<std::vector<double>>& value) {
             std::vector<lattiflow::Formula> force;
             for (std::size_t k = 0; k < op.size(); ++k) force.push_back({op[k], value.at(k)});
             p.s().set_body_force_formula(force);
           })
      .def("set_buoyancy_field",
           [](PySolver& p, int s, const FlatIn<double>& b, double reference) {
             p.s().set_buoyancy_field(s, to_vector(b), reference);
           })
      .def("set_scalar_source_formula",
           [](PySolver& p, int s, const std::vector<int>& op, const std::vector<double>& value) {
             p.s().set_scalar_source_formula(s, {op, value});
           })
      .def("set_viscosity",
           [](PySolver& p, const std::vector<int>& op, const std::vector<double>& value, double lowest,
              double highest) { p.s().set_viscosity({op, value}, lowest, highest); })
      .def("viscosity_field", [](const PySolver& p) { return to_numpy(p.s().viscosity_field()); })
      .def("viscosity_limited", [](const PySolver& p) { return p.s().viscosity_limited(); })
      // scalar_fields: the target profiles of the scalars listed in `with_field`,
      // one after the other
      .def("set_sponge",
           [](PySolver& p, const FlatIn<double>& rate, std::array<double, 3> velocity,
              const FlatIn<double>& velocity_field, const std::vector<double>& scalars,
              const std::vector<int>& with_field, const FlatIn<double>& scalar_fields,
              std::array<double, 3> directions, std::array<double, 3> rotation) {
             lattiflow::Sponge sp;
             sp.rate = to_vector(rate);
             sp.directions = directions;
             sp.rotation = rotation;
             sp.velocity = velocity;
             sp.velocity_field = to_vector(velocity_field);
             sp.scalars = scalars;
             const std::size_t n = with_field.empty() ? 0 : scalar_fields.shape(0) / with_field.size();
             for (std::size_t k = 0; k < with_field.size(); ++k) {
               if (with_field[k] < 0) throw std::invalid_argument("bad scalar index");
               if (sp.scalar_fields.size() <= std::size_t(with_field[k]))
                 sp.scalar_fields.resize(std::size_t(with_field[k]) + 1);
               sp.scalar_fields[with_field[k]].assign(scalar_fields.data() + k * n,
                                                      scalar_fields.data() + (k + 1) * n);
             }
             p.s().set_sponge(sp);
           })
      .def("set_rotation_profile",  // empty array: none
           [](PySolver& p, const FlatIn<double>& f) { p.s().set_rotation_profile(to_vector(f)); },
           "Coriolis parameter per plane of the z axis, 3 nz values (f_x, f_y, f_z of plane 0, of "
           "plane 1, ...), per time step; an empty array removes it. 3D only.")
      .def("set_gravity",
           [](PySolver& p, double gx, double gy, double gz) { p.s().set_gravity(gx, gy, gz); })
      .def("set_buoyancy", [](PySolver& p, int s, double expansion, double reference) {
        p.s().set_buoyancy(s, expansion, reference);
      })
      // two-phase flow
      .def("add_phase_field",
           [](PySolver& p, double rho_l, double rho_h, double nu_l, double nu_h, double sigma,
              double width, double mobility, const std::string& scheme) {
             p.s().add_phase_field({rho_l, rho_h, nu_l, nu_h, sigma, width, mobility, scheme_named(scheme)});
           })
      .def_prop_ro("has_phase_field", [](const PySolver& p) { return p.s().has_phase_field(); })
      .def("set_phase",  // pressure: empty array for p = 0
           [](PySolver& p, const FlatIn<double>& phi, const FlatIn<double>& pres) {
             p.s().set_phase(to_vector(phi), to_vector(pres));
           })
      .def("phase", [](const PySolver& p) { return to_numpy(p.s().phase()); })
      .def("pressure", [](const PySolver& p) { return to_numpy(p.s().pressure()); })
      .def("set_geometry",
           [](PySolver& p, const FlatIn<std::uint8_t>& ids) {
             p.s().set_geometry(to_vector(ids));
           })
      .def("geometry", [](const PySolver& p) { return to_numpy(p.s().geometry()); })
      .def("set_body_force",
           [](PySolver& p, double fx, double fy, double fz) { p.s().set_body_force(fx, fy, fz); })
      .def("set_body_force_field",  // empty array: none
           [](PySolver& p, const FlatIn<double>& f) { p.s().set_body_force_field(to_vector(f)); })
      // time stepping: release the GIL so other Python threads keep running
      .def(
          "run", [](PySolver& p, int steps) { p.s().run(steps); }, "steps"_a,
          nb::call_guard<nb::gil_scoped_release>())
      // results
      .def("density", [](const PySolver& p) { return to_numpy(p.s().density()); })
      .def("velocity", [](const PySolver& p) { return to_numpy(p.s().velocity()); })
      .def("total_mass", [](const PySolver& p) { return p.s().total_mass(); })
      // full state
      .def("populations", [](const PySolver& p, int field) { return to_numpy(p.s().populations(field)); })
      .def("set_populations",
           [](PySolver& p, const FlatIn<double>& v, int field) {
             p.s().set_populations(std::vector<double>(v.data(), v.data() + v.size()), field);
           })
      // finite-volume scalars: scheme, state and window
      .def("scalar_scheme",
           [](const PySolver& p, int s) {
             return kSchemes[int(p.s().scalar_scheme(s))];
           })
      .def("fv_state", [](const PySolver& p, int s) { return to_numpy(p.s().fv_state(s)); })
      .def("set_fv_state", [](PySolver& p, const FlatIn<double>& v,
                              int s) { p.s().set_fv_state(to_vector(v), s); })
      .def_prop_rw(
          "fv_last_window", [](const PySolver& p) { return p.s().fv_last_window(); },
          [](PySolver& p, int steps) { p.s().set_fv_last_window(steps); })
      .def_prop_rw(
          "fv_window", [](const PySolver& p) { return p.s().fv_window(); },
          [](PySolver& p, int steps) { p.s().set_fv_window(steps); })
      .def("fv_adaptive_window", [](PySolver& p, bool margin) { return p.s().fv_adaptive_window(margin); },
           "margin"_a = false)
      .def_prop_ro("_fv_last_parts", [](const PySolver& p) { return p.s().fv_last_parts(); })
      .def("set_tau", [](PySolver& p, double tau) { p.s().set_tau(tau); })
      .def("check_checkpoint", [](const PySolver& p) { p.s().check_checkpoint(); })
      .def("save_checkpoint", [](const PySolver& p, const std::string& path) { p.s().save_checkpoint(path); })
      .def("load_checkpoint", [](PySolver& p, const std::string& path) { p.s().load_checkpoint(path); })
      .def("set_scalar_diffusivity",
           [](PySolver& p, int s, double d) { p.s().set_scalar_diffusivity(s, d); })
      // zero-copy views (DLPack) and point probes
      .def("device_array",
           [](PySolver& p, const std::string& what, int field) {
             lattiflow::Solver& s = p.s();
             const bool d2 = s.dim() == 2;
             if (what == "populations") return wrap(s.device_populations(field), d2 ? 2 : -1, nb::find(&p));
             if (what == "density") return wrap(s.device_density(), d2 ? 2 : -1, nb::find(&p));
             if (what == "velocity") return wrap(s.device_velocity(), d2 ? 3 : -1, nb::find(&p));
             if (what == "scalar") return wrap(s.device_scalar(field), d2 ? 2 : -1, nb::find(&p));
             throw std::invalid_argument("unknown array '" + what +
                                         "' (use populations, density, velocity or scalar)");
           })
      // post-processing (docs/algorithms/derivatives.md, reductions.md)
      .def(
          "derived",
          [](PySolver& p, const std::string& quantity, const std::string& name, nb::object array,
             double dx, const std::string& method, bool device) -> nb::object {
            nb::ndarray<> a;
            const bool has = !array.is_none();
            if (has) a = nb::cast<nb::ndarray<>>(array);
            lattiflow::PostOptions o;
            o.dx = dx;
            o.method = method;
            const lattiflow::FieldRef f = field_ref(name, a, has);
            if (!device) return field_data(p.s().derived(quantity, f, o));
            const lattiflow::DeviceArray d = p.s().device_derived(quantity, f, o);
            return nb::cast(wrap(d, p.s().dim() == 2 ? int(d.shape.size()) - 1 : -1, nb::find(&p)));
          },
          "quantity"_a, "name"_a, "array"_a.none(), "dx"_a, "method"_a, "device"_a)
      .def(
          "reduce",
          [](const PySolver& p, const std::string& op, const std::string& name, nb::object array,
             double dx, int axis, int index, std::array<int, 3> lo, std::array<int, 3> hi,
             const std::string& mask_name, nb::object mask) {
            nb::ndarray<> a, m;
            const bool has = !array.is_none(), has_mask = !mask.is_none();
            if (has) a = nb::cast<nb::ndarray<>>(array);
            if (has_mask) m = nb::cast<nb::ndarray<>>(mask);
            lattiflow::ReduceOptions o;
            o.dx = dx;
            o.axis = axis;
            o.index = index;
            o.lo = lo;
            o.hi = hi;
            o.mask = field_ref(mask_name, m, has_mask);
            return to_numpy(p.s().reduce(op, field_ref(name, a, has), o));
          },
          "op"_a, "name"_a, "array"_a.none(), "dx"_a, "axis"_a, "index"_a, "lo"_a, "hi"_a,
          "mask_name"_a, "mask"_a.none())
      .def("nusselt",
           [](const PySolver& p, int s, int axis, double delta, double height) {
             return nusselt_dict(p.s().nusselt(s, axis, delta, height));
           })
      .def("gravity", [](const PySolver& p) { return p.s().gravity(); })
      .def("buoyancy", [](const PySolver& p, int s) { return p.s().buoyancy(s); })
      .def("start_averaging",
           [](PySolver& p, const std::vector<std::string>& fields, int every, bool products) {
             p.s().start_averaging(fields, every, products);
           })
      .def("stop_averaging", [](PySolver& p) { p.s().stop_averaging(); })
      .def("reset_averaging", [](PySolver& p) { p.s().reset_averaging(); })
      .def("averaging_samples", [](const PySolver& p) { return p.s().averaging_samples(); })
      .def("time_covariance",
           [](const PySolver& p, const std::string& a, const std::string& b) {
             return field_data(p.s().time_covariance(a, b));
           })
      .def("probe",
           [](const PySolver& p, const FlatIn<int>& cells) {
             return to_numpy(p.s().probe(to_cells(cells)));
           })
      .def("run_probes",
           [](PySolver& p, int steps, const FlatIn<int>& cells, int every) {
             const auto c = to_cells(cells);
             std::vector<double> v;
             {
               nb::gil_scoped_release unlocked;  // as in run()
               v = p.s().run_probes(steps, c, every);
             }
             return to_numpy(std::move(v));
           })
      // adjoint and design sensitivities (docs/algorithms/adjoint.md)
      .def("set_brinkman", [](PySolver& p, const FlatIn<double>& a) { p.s().set_brinkman(to_vector(a)); })
      .def("brinkman", [](const PySolver& p) { return to_numpy(p.s().brinkman()); })
      .def("objective",
           [](const PySolver& p, const FlatIn<double>& a, const FlatIn<double>& b,
              const FlatIn<double>& c, const FlatIn<double>& ut, double dissipation, int force_id,
              std::array<double, 3> force_direction, const FlatIn<double>& sw,
              const FlatIn<double>& sq, int sflux_id, int sflux_s, double sflux_scale) {
             auto o = make_objective(a, b, c, ut, dissipation, force_id, force_direction);
             add_scalar_terms(o, sw, sq, sflux_id, sflux_s, sflux_scale);
             return p.s().objective(o);
           })
      .def("adjoint",
           [](PySolver& p, const FlatIn<double>& a, const FlatIn<double>& b,
              const FlatIn<double>& c, const FlatIn<double>& ut, double dissipation, int force_id,
              std::array<double, 3> force_direction, int max_steps, double tolerance,
              int check_every, const FlatIn<double>& sw, const FlatIn<double>& sq, int sflux_id,
              int sflux_s, double sflux_scale) {
             auto o = make_objective(a, b, c, ut, dissipation, force_id, force_direction);
             add_scalar_terms(o, sw, sq, sflux_id, sflux_s, sflux_scale);
             lattiflow::AdjointOptions opt;
             opt.max_steps = max_steps;
             opt.tolerance = tolerance;
             opt.check_every = check_every;
             lattiflow::AdjointResult r;
             {
               nb::gil_scoped_release unlocked;  // as in run()
               r = p.s().adjoint(o, opt);
             }
             nb::dict d;
             d["objective"] = r.objective;
             d["gradient"] = to_numpy(std::move(r.gradient));
             d["boundary_gradient"] = to_numpy(std::move(r.boundary_gradient));
             d["steps"] = r.steps;
             d["residual"] = r.residual;
             d["converged"] = r.converged;
             d["mass_mode"] = r.mass_mode;
             d["diffusivity_gradient"] = to_numpy(std::move(r.diffusivity_gradient));
             d["scalar_boundary_gradient"] = to_numpy(std::move(r.scalar_boundary_gradient));
             return d;
           })
      .def("tangent_step",
           [](const PySolver& p, const FlatIn<double>& v, const FlatIn<double>& da,
              const FlatIn<double>& db, const std::string& part, const FlatIn<double>& dd,
              const FlatIn<double>& dsb) {
             return to_numpy(p.s().tangent_step(to_vector(v), to_vector(da), to_vector(db), part,
                                                to_vector(dd), to_vector(dsb)));
           })
      .def("adjoint_step",
           [](const PySolver& p, const FlatIn<double>& w, const std::string& part) {
             auto r = p.s().adjoint_step(to_vector(w), part);
             return nb::make_tuple(to_numpy(std::move(r.populations)), to_numpy(std::move(r.brinkman)),
                                   to_numpy(std::move(r.boundary)), to_numpy(std::move(r.diffusivity)),
                                   to_numpy(std::move(r.scalar_boundary)));
           })
      .def("set_diffusivity_field", [](PySolver& p, const FlatIn<double>& d,
                                       int s) { p.s().set_diffusivity_field(to_vector(d), s); })
      .def("diffusivity_field", [](const PySolver& p, int s) { return to_numpy(p.s().diffusivity_field(s)); })
      // unsteady adjoint and N-step tangent (docs/adjoint-guide.md §13)
      .def("unsteady_adjoint",
           [](const PySolver& p, const FlatIn<double>& a, const FlatIn<double>& b,
              const FlatIn<double>& c, const FlatIn<double>& ut, double dissipation, int force_id,
              std::array<double, 3> force_direction, const FlatIn<double>& fa, const FlatIn<double>& fb,
              const FlatIn<double>& fc, const FlatIn<double>& fut, double fdissipation, int fforce_id,
              std::array<double, 3> fforce_direction, const FlatIn<double>& final_adjoint, int steps,
              int average_from, bool average, int checkpoints, bool gradient) {
             const auto o = make_objective(a, b, c, ut, dissipation, force_id, force_direction);
             lattiflow::UnsteadyOptions opt;
             opt.final_objective = make_objective(fa, fb, fc, fut, fdissipation, fforce_id, fforce_direction);
             opt.final_adjoint = to_vector(final_adjoint);
             opt.steps = steps;
             opt.average_from = average_from;
             opt.average = average;
             opt.checkpoints = checkpoints;
             opt.gradient = gradient;
             lattiflow::UnsteadyResult r;
             {
               nb::gil_scoped_release unlocked;  // as in run()
               r = p.s().unsteady_adjoint(o, opt);
             }
             nb::dict d;
             d["objective"] = r.objective;
             d["gradient"] = to_numpy(std::move(r.gradient));
             d["boundary_gradient"] = to_numpy(std::move(r.boundary_gradient));
             d["initial"] = to_numpy(std::move(r.initial));
             d["forward_steps"] = r.forward_steps;
             d["checkpoints"] = r.checkpoints;
             return d;
           })
      .def("tangent_steps",
           [](const PySolver& p, const FlatIn<double>& v, int steps, const FlatIn<double>& da,
              const FlatIn<double>& db) {
             const auto vv = to_vector(v), dav = to_vector(da), dbv = to_vector(db);
             std::vector<double> out;
             {
               nb::gil_scoped_release unlocked;
               out = p.s().tangent_steps(vv, steps, dav, dbv);
             }
             return to_numpy(std::move(out));
           })
      // shape sensitivities (docs/adjoint-guide.md "Shape sensitivities")
      .def("set_shape_markers",
           [](PySolver& p, const FlatIn<double>& pos, const FlatIn<double>& w, std::array<double, 3> v) {
             p.s().set_shape_markers(to_vector(pos), to_vector(w), v);
           })
      .def("set_shape_links",
           [](PySolver& p, const FlatIn<int>& cells, const FlatIn<int>& dirs, const FlatIn<double>& q) {
             p.s().set_shape_links(to_vector(cells), to_vector(dirs), to_vector(q));
           })
      .def("clear_shape", [](PySolver& p) { p.s().clear_shape(); })
      .def("shape_objective",
           [](PySolver& p, const FlatIn<double>& a, const FlatIn<double>& b, const FlatIn<double>& c,
              const FlatIn<double>& ut, double dissipation, int force_id, std::array<double, 3> force_direction,
              std::array<double, 3> marker_direction) {
             return p.s().shape_objective(make_objective(a, b, c, ut, dissipation, force_id, force_direction),
                                          marker_direction);
           })
      .def("shape_adjoint",
           [](PySolver& p, const FlatIn<double>& a, const FlatIn<double>& b, const FlatIn<double>& c,
              const FlatIn<double>& ut, double dissipation, int force_id, std::array<double, 3> force_direction,
              std::array<double, 3> marker_direction, int max_steps, double tolerance, int check_every) {
             const auto o = make_objective(a, b, c, ut, dissipation, force_id, force_direction);
             lattiflow::AdjointOptions opt;
             opt.max_steps = max_steps;
             opt.tolerance = tolerance;
             opt.check_every = check_every;
             lattiflow::ShapeResult r;
             {
               nb::gil_scoped_release unlocked;
               r = p.s().shape_adjoint(o, marker_direction, opt);
             }
             nb::dict d;
             d["objective"] = r.objective;
             d["positions"] = to_numpy(std::move(r.positions));
             d["weights"] = to_numpy(std::move(r.weights));
             d["fractions"] = to_numpy(std::move(r.fractions));
             d["steps"] = r.steps;
             d["residual"] = r.residual;
             d["converged"] = r.converged;
             d["mass_mode"] = r.mass_mode;
             return d;
           })
      .def("shape_tangent_step",
           [](PySolver& p, const FlatIn<double>& v, const FlatIn<double>& dp, const FlatIn<double>& dw,
              const FlatIn<double>& dq) {
             return to_numpy(p.s().shape_tangent_step(to_vector(v), to_vector(dp), to_vector(dw), to_vector(dq)));
           })
      .def("shape_adjoint_step",
           [](PySolver& p, const FlatIn<double>& w) {
             auto r = p.s().shape_adjoint_step(to_vector(w));
             return nb::make_tuple(to_numpy(std::move(r.populations)), to_numpy(std::move(r.positions)),
                                   to_numpy(std::move(r.weights)), to_numpy(std::move(r.fractions)));
           })
      .def(
          "write_vtk",
          [](const PySolver& p, const std::string& path, const std::vector<std::string>& fields,
             bool single, std::array<double, 3> spacing, std::array<double, 3> origin,
             double time, const VtkUnits& units) {
            return lattiflow::write_vtk(p.s(), path,
                                        make_vtk_options(fields, single, spacing, origin, units), time);
          },
          "path"_a, "fields"_a, "single"_a, "spacing"_a, "origin"_a, "time"_a, "units"_a = VtkUnits());

  nb::class_<PyRefined>(m, "RefinedSolver")
      .def(nb::init<const std::string&, std::array<int, 3>, double, const std::string&,
                    const std::string&, int, const std::string&, double, double, double,
                    const std::string&>(),
           "lattice"_a, "shape"_a, "tau"_a, "device"_a, "precision"_a, "block_size"_a,
           "collision"_a = "bgk", "trt_lambda"_a = 3.0 / 16.0, "smagorinsky"_a = 0.0,
           "hrr_sigma"_a = 0.995, "forcing"_a = "guo")
      .def_prop_ro("forcing",
                   [](const PyRefined& p) { return lattiflow::to_string(p.s().config().forcing); })
      .def_prop_ro("block_size", [](const PyRefined& p) { return p.s().block_size(); })
      .def_prop_ro("lattice", [](const PyRefined& p) { return lattiflow::to_string(p.s().config().lattice); })
      .def_prop_ro("device", [](const PyRefined& p) { return lattiflow::to_string(p.s().config().device); })
      .def_prop_ro("precision",
                   [](const PyRefined& p) { return lattiflow::to_string(p.s().config().precision); })
      .def_prop_ro("backend", [](const PyRefined& p) { return p.s().backend(); })
      .def_prop_ro("num_levels", [](const PyRefined& p) { return p.s().num_levels(); })
      .def("tau", [](const PyRefined& p, int level) { return p.s().tau(level); })
      // zero-copy views (DLPack) and point probes, one level at a time
      .def("device_array",
           [](PyRefined& p, const std::string& what, int level, int field) {
             lattiflow::RefinedSolver& s = p.s();
             if (what == "populations") return wrap(s.device_populations(level, field), -1, nb::find(&p));
             if (what == "density") return wrap(s.device_density(level), -1, nb::find(&p));
             if (what == "velocity") return wrap(s.device_velocity(level), -1, nb::find(&p));
             if (what == "scalar") return wrap(s.device_scalar(level, field), -1, nb::find(&p));
             throw std::invalid_argument("unknown array '" + what +
                                         "' (use populations, density, velocity or scalar)");
           })
      .def("probe",
           [](const PyRefined& p, const FlatIn<int>& cells, int level) {
             return to_numpy(p.s().probe(to_cells(cells), level));
           })
      .def("run_probes",
           [](PyRefined& p, int steps, const FlatIn<int>& cells, int level, int every) {
             const auto c = to_cells(cells);
             std::vector<double> v;
             {
               nb::gil_scoped_release unlocked;  // as in run()
               v = p.s().run_probes(steps, c, level, every);
             }
             return to_numpy(std::move(v));
           })
      // post-processing on the uniform grid of `level`
      .def(
          "derived",
          [](const PyRefined& p, int level, const std::string& quantity, const std::string& name,
             nb::object array, double dx, const std::string& method) {
            nb::ndarray<> a;
            const bool has = !array.is_none();
            if (has) a = nb::cast<nb::ndarray<>>(array);
            lattiflow::PostOptions o;
            o.dx = dx;
            o.method = method;
            return field_data(p.s().derived(quantity, level, field_ref(name, a, has), o));
          },
          "level"_a, "quantity"_a, "name"_a, "array"_a.none(), "dx"_a, "method"_a)
      .def(
          "reduce",
          [](const PyRefined& p, int level, const std::string& op, const std::string& name,
             nb::object array, double dx, int axis, int index, std::array<int, 3> lo,
             std::array<int, 3> hi, const std::string& mask_name, nb::object mask) {
            nb::ndarray<> a, m;
            const bool has = !array.is_none(), has_mask = !mask.is_none();
            if (has) a = nb::cast<nb::ndarray<>>(array);
            if (has_mask) m = nb::cast<nb::ndarray<>>(mask);
            lattiflow::ReduceOptions o;
            o.dx = dx;
            o.axis = axis;
            o.index = index;
            o.lo = lo;
            o.hi = hi;
            o.mask = field_ref(mask_name, m, has_mask);
            return to_numpy(p.s().reduce(op, level, field_ref(name, a, has), o));
          },
          "level"_a, "op"_a, "name"_a, "array"_a.none(), "dx"_a, "axis"_a, "index"_a, "lo"_a,
          "hi"_a, "mask_name"_a, "mask"_a.none())
      .def("nusselt",
           [](const PyRefined& p, int level, int s, int axis, double delta, double height) {
             return nusselt_dict(p.s().nusselt(level, s, axis, delta, height));
           })
      .def("start_averaging",
           [](PyRefined& p, const std::vector<std::string>& fields, int every, bool products) {
             p.s().start_averaging(fields, every, products);
           })
      .def("stop_averaging", [](PyRefined& p) { p.s().stop_averaging(); })
      .def("reset_averaging", [](PyRefined& p) { p.s().reset_averaging(); })
      .def("averaging_samples", [](const PyRefined& p) { return p.s().averaging_samples(); })
      .def("time_covariance",
           [](const PyRefined& p, int level, const std::string& a, const std::string& b) {
             return field_data(p.s().time_covariance(a, b, level));
           })
      .def_prop_ro("collision",
                   [](const PyRefined& p) { return lattiflow::to_string(p.s().config().collision); })
      .def_prop_ro("trt_lambda", [](const PyRefined& p) { return p.s().config().trt_lambda; })
      .def_prop_ro("smagorinsky", [](const PyRefined& p) { return p.s().config().smagorinsky; })
      .def_prop_ro("hrr_sigma", [](const PyRefined& p) { return p.s().config().hrr_sigma; })
      .def_prop_ro("num_cells", [](const PyRefined& p) { return p.s().num_cells(); })
      .def_prop_ro("num_fluid_cells", [](const PyRefined& p) { return p.s().num_fluid_cells(); })
      .def_prop_ro("memory_bytes", [](const PyRefined& p) { return p.s().memory_bytes(); })
      .def_prop_ro("time_step", [](const PyRefined& p) { return p.s().time_step(); })
      .def("check_checkpoint", [](const PyRefined& p) { p.s().check_checkpoint(); })
      .def("save_checkpoint", [](const PyRefined& p, const std::string& path) { p.s().save_checkpoint(path); })
      .def("load_checkpoint", [](PyRefined& p, const std::string& path) { p.s().load_checkpoint(path); })
      .def_prop_ro("last_mlups", [](const PyRefined& p) { return p.s().last_mlups(); })
      .def_prop_ro("last_run_seconds", [](const PyRefined& p) { return p.s().last_run_seconds(); })
      .def("blocks",
           [](const PyRefined& p) {
             std::vector<std::tuple<int, std::array<double, 3>, double>> out;
             for (const auto& b : p.s().blocks()) out.emplace_back(b.level, b.lo, b.size);
             return out;
           })
      .def("add_boundary",
           [](PyRefined& p, const std::string& kind, std::array<double, 3> velocity,
              double density, const std::vector<std::string>& scalar_bc,
              const std::vector<double>& scalar, double slip_length, double amplitude,
              const std::vector<double>& transfer, std::array<double, 3> stress,
              double contact_angle) {
             return int(p.s().add_boundary(make_boundary(kind, velocity, density, scalar_bc,
                                                         scalar, slip_length, amplitude, transfer,
                                                         stress, contact_angle)));
           })
      .def("set_boundary_profile",
           [](PyRefined& p, int id, nb::callable cb) {
             if (id < 1 || id > 127) throw std::invalid_argument("boundary id must be 1..127");
             const int dim = p.s().dim();
             // The callback receives (x, y, z) arrays (level-0 units) and returns
             // dim arrays (or a (dim, n) array) of velocity components.
             p.s().set_boundary_profile(
                 lattiflow::CellId(id), [cb, dim](std::size_t n, const double* x, const double* y,
                                                  const double* z, double* u) {
                   nb::gil_scoped_acquire locked;  // as in refined_velocity()
                   nb::object r = cb(to_numpy(std::vector<double>(x, x + n)),
                                     to_numpy(std::vector<double>(y, y + n)),
                                     to_numpy(std::vector<double>(z, z + n)));
                   auto a = nb::cast<FlatIn<double>>(r);
                   if (a.shape(0) != std::size_t(dim) * n)
                     throw std::invalid_argument("the profile returned " + std::to_string(a.shape(0)) +
                                                 " values for " + std::to_string(n) +
                                                 " points; expected dim * n");
                   for (std::size_t k = 0; k < n; ++k)
                     for (int c = 0; c < 3; ++c) u[3 * k + c] = c < dim ? a.data()[c * n + k] : 0.0;
                 });
           })
      // bodies (interpolated walls or IBM), level-0 units
      .def("add_geometry_mesh",
           [](PyRefined& p, const FlatIn<double>& vertices, const FlatIn<int>& triangles,
              double scale, std::array<double, 3> offset, const std::string& method,
              std::array<double, 3> velocity, std::array<double, 3> omega,
              std::array<double, 6> spring, std::array<bool, 3> dof, bool fluid_inside) {
             return int(p.s().add_geometry(
                 make_mesh(vertices, triangles),
                 make_geometry_options(scale, offset, method, velocity, omega, spring, dof, fluid_inside)));
           })
      .def("add_geometry_polygon",
           [](PyRefined& p, const FlatIn<double>& points, double scale,
              std::array<double, 3> offset, const std::string& method,
              std::array<double, 3> velocity, std::array<double, 3> omega,
              std::array<double, 6> spring, std::array<bool, 3> dof, bool fluid_inside) {
             if (points.shape(0) % 2) throw std::invalid_argument("polygon needs (x, y) pairs");
             lattiflow::Polygon poly;
             for (std::size_t k = 0; k < points.shape(0); k += 2)
               poly.points.push_back({points.data()[k], points.data()[k + 1]});
             return int(p.s().add_geometry(
                 poly, make_geometry_options(scale, offset, method, velocity, omega, spring, dof, fluid_inside)));
           })
      .def("mark_opening",
           [](PyRefined& p, int id, std::array<double, 3> centre, std::array<double, 3> normal, double radius) {
             if (id < 1 || id > 255) throw std::invalid_argument("mark_opening: id must be 1..255");
             p.s().mark_opening(lattiflow::CellId(id), {centre, normal, radius});
           })
      .def("set_body_motion",
           [](PyRefined& p, int id, std::array<double, 3> velocity, std::array<double, 3> omega) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             p.s().set_body_motion(lattiflow::CellId(id), velocity, omega);
           })
      .def("add_particles",
           [](PyRefined& p, const FlatIn<double>& start, double diameter, double density) {
             return p.s().add_particles(to_vector(start), diameter, density);
           })
      .def("particle_limits", [](const PyRefined& p, int id) { return p.s().particle_limits(id); })
      .def("particle_positions", [](const PyRefined& p, int id) { return to_numpy(p.s().particle_positions(id)); })
      .def("body_position",
           [](const PyRefined& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             return p.s().body_position(lattiflow::CellId(id));
           })
      .def("body_displacement",
           [](const PyRefined& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             return p.s().body_displacement(lattiflow::CellId(id));
           })
      .def("body_velocity",
           [](const PyRefined& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             return p.s().body_velocity(lattiflow::CellId(id));
           })
      .def("body_history",  // flat: 18 values per level-0 step, as for Solver
           [](PyRefined& p, int id, bool clear) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             std::vector<double> v;
             for (const auto& r : p.s().body_history(lattiflow::CellId(id), clear)) {
               v.insert(v.end(), r.displacement.begin(), r.displacement.end());
               v.insert(v.end(), r.velocity.begin(), r.velocity.end());
               v.insert(v.end(), r.force.begin(), r.force.end());
               v.insert(v.end(), r.angle.begin(), r.angle.end());
               v.insert(v.end(), r.angular_velocity.begin(), r.angular_velocity.end());
               v.insert(v.end(), r.torque.begin(), r.torque.end());
             }
             return to_numpy(std::move(v));
           })
      .def("body_level",
           [](const PyRefined& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("body id must be 1..255");
             return p.s().body_level(lattiflow::CellId(id));
           })
      .def("boundary_force",
           [](const PyRefined& p, int id, std::array<double, 3> centre) {
             if (id < 1 || id > 255)  // a boundary, a body or a porous zone
               throw std::invalid_argument("boundary id must be 1..255");
             return p.s().boundary_force(lattiflow::CellId(id), centre);
           })
      .def("boundary_flow",
           [](const PyRefined& p, int id) {
             if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
             return p.s().boundary_flow(lattiflow::CellId(id));
           })
      .def("scalar_flux",
           [](PyRefined& p, int id, int i) {
             if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
             return p.s().scalar_flux(lattiflow::CellId(id), i);
           })
      .def("add_porous",
           [](PyRefined& p, double porosity, double permeability, double forchheimer) {
             return int(p.s().add_porous(make_porous(porosity, permeability, forchheimer)));
           })
      .def("move_porous",
           [](PyRefined& p, int id, std::array<int, 3> n, double spacing,
              std::array<double, 3> origin, std::array<double, 3> centre,
              const FlatIn<double>& values, std::array<double, 3> velocity,
              std::array<double, 3> omega, std::array<double, 6> spring, std::array<bool, 3> dof) {
             if (id < 128 || id > 255) throw std::invalid_argument("porous id must be 128..255");
             p.s().move_porous(lattiflow::CellId(id),
                               lattiflow::PorousCoverage{n, spacing, origin, centre, to_vector(values)},
                               make_geometry_options(1.0, {0, 0, 0}, "auto", velocity, omega, spring, dof));
           })
      .def("set_porous_coverage",
           [](PyRefined& p, int id, std::array<int, 3> n, double spacing,
              std::array<double, 3> origin, std::array<double, 3> centre,
              const FlatIn<double>& values) {
             if (id < 128 || id > 255) throw std::invalid_argument("porous id must be 128..255");
             p.s().set_porous_coverage(
                 lattiflow::CellId(id),
                 lattiflow::PorousCoverage{n, spacing, origin, centre, to_vector(values)});
           })
      .def("update_porous",
           [](PyRefined& p, int id, double porosity, double permeability, double forchheimer) {
             if (id < 128 || id > 255) throw std::invalid_argument("porous id must be 128..255");
             p.s().update_porous(lattiflow::CellId(id),
                                 make_porous(porosity, permeability, forchheimer));
           })
      .def("update_boundary",
           [](PyRefined& p, int id, const std::string& kind, std::array<double, 3> velocity,
              double density, const std::vector<std::string>& scalar_bc,
              const std::vector<double>& scalar, double slip_length, double amplitude,
              const std::vector<double>& transfer, std::array<double, 3> stress,
              double contact_angle, bool flux_by_area) {
             if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
             p.s().update_boundary(lattiflow::CellId(id),
                                   make_boundary(kind, velocity, density, scalar_bc, scalar,
                                                 slip_length, amplitude, transfer, stress,
                                                 contact_angle, flux_by_area));
           })
      .def(
          "build",
          [](PyRefined& p, nb::object geometry,
             const std::vector<std::tuple<std::array<double, 3>, std::array<double, 3>, int>>& boxes,
             const std::vector<std::pair<int, int>>& near, bool adaptive) {
            lattiflow::GeometryFn fn;
            if (!geometry.is_none()) {
              nb::callable cb = nb::cast<nb::callable>(geometry);
              // The callback receives (x, y, z) arrays and returns one id per point.
              fn = [cb](std::size_t n, const double* x, const double* y, const double* z,
                        lattiflow::CellId* ids) {
                nb::gil_scoped_acquire locked;  // as in refined_velocity()
                nb::object r = cb(to_numpy(std::vector<double>(x, x + n)),
                                  to_numpy(std::vector<double>(y, y + n)),
                                  to_numpy(std::vector<double>(z, z + n)));
                auto a = nb::cast<FlatIn<std::uint8_t>>(r);
                if (a.shape(0) != n)
                  throw std::invalid_argument("geometry returned " + std::to_string(a.shape(0)) +
                                              " ids for " + std::to_string(n) + " points");
                std::copy(a.data(), a.data() + n, ids);
              };
            }
            lattiflow::Refinement r;
            for (const auto& [lo, hi, level] : boxes) r.boxes.push_back({lo, hi, level});
            for (const auto& [id, level] : near) {
              if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
              r.near.push_back({lattiflow::CellId(id), level});
            }
            r.adaptive = adaptive;  // set_adaptive_refinement() comes next
            p.s().build(fn, r);
          },
          "geometry"_a.none(), "boxes"_a, "near"_a, "adaptive"_a = false)
      // for tests and measurements: new blocks during a run
      .def(
          "rebuild",
          [](PyRefined& p,
             const std::vector<std::tuple<std::array<double, 3>, std::array<double, 3>, int>>& boxes,
             bool always) {
            lattiflow::Refinement r;
            for (const auto& [lo, hi, level] : boxes) r.boxes.push_back({lo, hi, level});
            const auto t = p.s().rebuild(r, always);
            nb::dict d;
            d["changed"] = t.changed;
            d["grown"] = t.grown;
            d["kept"] = t.kept;
            d["made"] = t.made;
            d["leaves"] = t.leaves;
            d["tables"] = t.tables;
            d["arrays"] = t.arrays;
            d["transfer"] = t.transfer;
            return d;
          },
          "boxes"_a, "always"_a = false)
      .def("set_adaptive_refinement",
           [](PyRefined& p, double vorticity, double velocity, int every, int max_level,
              const std::vector<std::pair<int, double>>& scalars,
              const std::vector<std::tuple<std::array<double, 3>, std::array<double, 3>, int>>& keep,
              const std::vector<std::pair<int, int>>& near) {
             lattiflow::RefinedSolver::AdaptiveRefinement r{vorticity, velocity, every, max_level};
             r.scalars = scalars;
             for (const auto& [lo, hi, level] : keep) r.keep.push_back({lo, hi, level});
             for (const auto& [id, level] : near) {  // the level of each shape of add_geometry
               if (id < 1 || id > 255) throw std::invalid_argument("boundary id must be 1..255");
               r.near.push_back({lattiflow::CellId(id), level});
             }
             p.s().set_adaptive_refinement(r);
           },
           "vorticity"_a, "velocity"_a, "every"_a, "max_level"_a, "scalars"_a = nb::list(), "keep"_a = nb::list(),
           "near"_a = nb::list())
      .def("adaptive_start", [](PyRefined& p) { return p.s().adaptive_start(); })
      .def("adaptive_report",
           [](const PyRefined& p) {
             const auto r = p.s().adaptive_report();
             nb::dict d;
             d["checks"] = r.checks;
             d["changes"] = r.changes;
             d["find"] = r.find;
             d["leaves"] = r.leaves;
             d["tables"] = r.tables;
             d["arrays"] = r.arrays;
             d["transfer"] = r.transfer;
             d["light"] = r.light;
             return d;
           })
      // two fluids; phi and pressure: functions of (x, y, z) arrays, pressure or None for p = 0
      .def("add_phase_field",
           [](PyRefined& p, double rho_l, double rho_h, double nu_l, double nu_h, double sigma,
              double width, double mobility, const std::string& scheme) {
             p.s().add_phase_field({rho_l, rho_h, nu_l, nu_h, sigma, width, mobility, scheme_named(scheme)});
           })
      .def_prop_ro("has_phase_field", [](const PyRefined& p) { return p.s().has_phase_field(); })
      .def("set_phase", [](PyRefined& p, nb::object phi, nb::object pressure) {
             p.s().set_phase(refined_field(p.s(), phi), refined_field(p.s(), pressure));
           }, "phi"_a, "pressure"_a.none())
      .def("phase", [](const PyRefined& p, int level) { return to_numpy(p.s().phase(level)); })
      .def("pressure", [](const PyRefined& p, int level) { return to_numpy(p.s().pressure(level)); })
      .def("set_uniform",
           [](PyRefined& p, double rho, double ux, double uy, double uz) {
             p.s().set_uniform(rho, ux, uy, uz);
           })
      .def("set_fields",  // two functions of (x, y, z) arrays
           [](PyRefined& p, nb::callable rho, nb::callable u) {
             p.s().set_fields(refined_field(p.s(), rho),
                              refined_velocity(u, p.s().dim(), "the velocity"));
           })
      .def("populations", [](const PyRefined& p, int field) { return to_numpy(p.s().populations(field)); })
      .def("set_populations", [](PyRefined& p, const FlatIn<double>& v,
                                 int field) { p.s().set_populations(to_vector(v), field); })
      .def("interface_cells",
           [](const PyRefined& p, int level) {
             std::vector<int> out;
             for (const auto& c : p.s().interface_cells(level)) out.insert(out.end(), c.begin(), c.end());
             return to_numpy(std::move(out));
           })
      .def("interface_records",
           [](const PyRefined& p, int level) { return to_numpy(p.s().interface_records(level)); })
      .def("set_interface_records",
           [](PyRefined& p, const FlatIn<double>& v, int level) {
             p.s().set_interface_records(level, to_vector(v));
           })
      .def("set_tau", [](PyRefined& p, double tau) { p.s().set_tau(tau); })
      .def("set_scalar_diffusivity",
           [](PyRefined& p, int s, double d) { p.s().set_scalar_diffusivity(s, d); })
      .def("set_brinkman",
           [](PyRefined& p, nb::object alpha) { p.s().set_brinkman(refined_field(p.s(), alpha)); })
      .def("brinkman", [](const PyRefined& p, int level) { return to_numpy(p.s().brinkman(level)); })
      .def("set_body_force",
           [](PyRefined& p, double fx, double fy, double fz) { p.s().set_body_force(fx, fy, fz); })
      // None, a function returning dim * n values, or a flat (dim, nx, ny, nz) array
      .def("set_rotation_profile",
           [](PyRefined& p, nb::object f) {
             p.s().set_rotation_profile(f.is_none() ? lattiflow::VectorFn()
                                                    : refined_velocity(nb::cast<nb::callable>(f),
                                                                       3, "the rotation"));
           },
           "f"_a.none(),
           "Coriolis parameter per level-0 time step as a function of the cell centres (x, y, z) "
           "that returns the three components; None removes it. 3D only.")
      .def("set_body_force_field",
           [](PyRefined& p, nb::object field) {
             if (nb::isinstance<nb::callable>(field))
               p.s().set_body_force_field(refined_velocity(nb::cast<nb::callable>(field), p.s().dim(),
                                                           "the body force function"));
             else if (field.is_none())
               p.s().set_body_force_field(lattiflow::VectorFn());
             else
               p.s().set_body_force_field(to_vector(nb::cast<FlatIn<double>>(field)));
           },
           "field"_a.none())
      // one (op, value) per component, or none
      .def("set_body_force_formula",
           [](PyRefined& p, const std::vector<std::vector<int>>& op, const std::vector<std::vector<double>>& value) {
             std::vector<lattiflow::Formula> force;
             for (std::size_t k = 0; k < op.size(); ++k) force.push_back({op[k], value.at(k)});
             p.s().set_body_force_formula(force);
           })
      .def("set_buoyancy_field",  // a function or None
           [](PyRefined& p, int s, nb::object field, double reference) {
             p.s().set_buoyancy_field(s, field.is_none() ? lattiflow::VectorFn()
                                                         : refined_velocity(nb::cast<nb::callable>(field), p.s().dim(),
                                                                            "the buoyancy function"),
                                      reference);
           },
           "s"_a, "field"_a.none(), "reference"_a)
      .def("set_scalar_source_formula",
           [](PyRefined& p, int s, const std::vector<int>& op, const std::vector<double>& value) {
             p.s().set_scalar_source_formula(s, {op, value});
           })
      .def("set_reaction",
           [](PyRefined& p, int s, const std::vector<int>& op, const std::vector<double>& value) {
             p.s().set_reaction(s, {op, value});
           })
      .def("reaction_speed", [](const PyRefined& p) { return p.s().reaction_speed(); })
      .def("set_viscosity",
           [](PyRefined& p, const std::vector<int>& op, const std::vector<double>& value, double lowest,
              double highest) { p.s().set_viscosity({op, value}, lowest, highest); })
      .def("viscosity_field", [](const PyRefined& p, int level) { return to_numpy(p.s().viscosity_field(level)); })
      .def("viscosity_limited", [](const PyRefined& p) { return p.s().viscosity_limited(); })
      .def(
          "run", [](PyRefined& p, int steps) { p.s().run(steps); }, "steps"_a,
          nb::call_guard<nb::gil_scoped_release>())
      .def("density", [](const PyRefined& p, int level) { return to_numpy(p.s().density(level)); })
      .def("velocity",
           [](const PyRefined& p, int level) { return to_numpy(p.s().velocity(level)); })
      .def("level_map",
           [](const PyRefined& p, int level) { return to_numpy(p.s().level_map(level)); })
      .def("total_mass", [](const PyRefined& p) { return p.s().total_mass(); })
      // scalars and buoyancy
      .def("add_scalar", [](PyRefined& p, double d) { return p.s().add_scalar(d); })
      .def("add_scalar",
           [](PyRefined& p, double d, const std::string& scheme, double turbulent_prandtl, int finer) {
             return p.s().add_scalar(d, scheme_named(scheme), turbulent_prandtl, finer);
           }, "diffusivity"_a, "scheme"_a, "turbulent_prandtl"_a = 0.0, "finer"_a = 1)
      .def("scalar_finer", [](const PyRefined& p, int s) { return p.s().scalar_finer(s); })
      .def("finer_scalar", [](const PyRefined& p, int level, int s) { return to_numpy(p.s().finer_scalar(level, s)); })
      .def("set_scalar_bounds",
           [](PyRefined& p, int s, double lower, double upper) { p.s().set_scalar_bounds(s, lower, upper); })
      .def_prop_ro("num_scalars", [](const PyRefined& p) { return p.s().num_scalars(); })
      .def("scalar_diffusivity",
           [](const PyRefined& p, int s) { return p.s().scalar_diffusivity(s); })
      .def("set_scalar_uniform",
           [](PyRefined& p, double v, int s) { p.s().set_scalar_uniform(v, s); })
      .def("set_scalar",
           [](PyRefined& p, nb::callable cb, int s) {
             // The callback receives (x, y, z) arrays and returns one value per point.
             p.s().set_scalar(
                 [&cb](std::size_t n, const double* x, const double* y, const double* z,
                       double* values) {
                   nb::object r = cb(to_numpy(std::vector<double>(x, x + n)),
                                     to_numpy(std::vector<double>(y, y + n)),
                                     to_numpy(std::vector<double>(z, z + n)));
                   auto a = nb::cast<FlatIn<double>>(r);
                   if (a.shape(0) != n)
                     throw std::invalid_argument("scalar function returned " +
                                                 std::to_string(a.shape(0)) + " values for " +
                                                 std::to_string(n) + " points");
                   std::copy(a.data(), a.data() + n, values);
                 },
                 s);
           })
      .def("scalar",
           [](const PyRefined& p, int level, int s) { return to_numpy(p.s().scalar(level, s)); })
      .def("add_ice",
           [](PyRefined& p, int temperature, nb::callable cb, double latent_heat, double melting_point,
              double conductivity, double heat_capacity, int salt, double melting_slope) {
             p.s().add_ice(
                 {temperature, latent_heat, melting_point, conductivity, heat_capacity, salt, melting_slope},
                 refined_field(p.s(), cb));  // kept for the blocks of adaptive refinement
           })
      .def("add_flat_ice",
           [](PyRefined& p, int wall, int temperature, double latent_heat, double melting_point, double conductivity,
              double heat_capacity, int salt, double melting_slope) {
             if (wall < 1 || wall > 255) throw std::invalid_argument("boundary id must be 1..255");
             p.s().add_ice({temperature, latent_heat, melting_point, conductivity, heat_capacity, salt, melting_slope},
                           lattiflow::CellId(wall));
           })
      .def("melting_rate", [](PyRefined& p, int wall, int level) {
             if (wall < 1 || wall > 255) throw std::invalid_argument("boundary id must be 1..255");
             return to_numpy(p.s().melting_rate(lattiflow::CellId(wall), level));
           })
      .def("ice_needles", [](const PyRefined& p) { return p.s().ice_needles(); })
      .def("liquid_fraction", [](const PyRefined& p, int level) { return to_numpy(p.s().liquid_fraction(level)); })
      .def("total_scalar", [](const PyRefined& p, int s) { return p.s().total_scalar(s); })
      // A field of set_scalar_source / set_sponge is None, a function of
      // (x, y, z) arrays, or a flat array on the level-0 grid (refined_field).
      .def("set_scalar_source",
           [](PyRefined& p, int s, double rate, std::array<double, 3> velocity, nb::object field) {
             p.s().set_scalar_source(
                 s, lattiflow::RefinedScalarSource{rate, velocity, refined_field(p.s(), field)});
           },
           "s"_a, "rate"_a, "velocity"_a, "field"_a.none())
      .def("set_scalar_source_rate", [](PyRefined& p, int s, double rate) { p.s().set_scalar_source_rate(s, rate); })
      // velocity_field: None, a function returning dim * n values, or a flat
      // (dim, nx, ny, nz) array. scalar_fields: one entry (as `field`) per scalar.
      .def("set_sponge",
           [](PyRefined& p, nb::object rate, std::array<double, 3> velocity,
              nb::object velocity_field, const std::vector<double>& scalars, nb::list scalar_fields,
              std::array<double, 3> directions, std::array<double, 3> rotation) {
             lattiflow::RefinedSponge sp;
             sp.rate = refined_field(p.s(), rate);
             sp.directions = directions;
             sp.rotation = rotation;
             sp.velocity = velocity;
             const int dim = p.s().dim();
             if (velocity_field.is_none()) {
             } else if (nb::isinstance<nb::callable>(velocity_field)) {
               sp.velocity_field = refined_velocity(nb::cast<nb::callable>(velocity_field), dim,
                                                    "the target velocity");
             } else {
               const lattiflow::Config& c = p.s().config();
               sp.velocity_field = lattiflow::level0_vector_field(
                   to_vector(nb::cast<FlatIn<double>>(velocity_field)), {c.nx, c.ny, c.nz}, dim);
             }
             sp.scalars = scalars;
             for (nb::handle f : scalar_fields)
               sp.scalar_fields.push_back(refined_field(p.s(), nb::borrow(f)));
             p.s().set_sponge(sp);
           },
           "rate"_a.none(), "velocity"_a, "velocity_field"_a.none(), "scalars"_a,
           "scalar_fields"_a, "directions"_a, "rotation"_a)
      .def("set_gravity",
           [](PyRefined& p, double gx, double gy, double gz) { p.s().set_gravity(gx, gy, gz); })
      .def("set_buoyancy",
           [](PyRefined& p, int s, double expansion, double reference) {
             p.s().set_buoyancy(s, expansion, reference);
           })
      .def(
          "write_vtk",
          [](const PyRefined& p, const std::string& path, const std::vector<std::string>& fields,
             bool single, std::array<double, 3> spacing, std::array<double, 3> origin,
             double time, const VtkUnits& units) {
            const lattiflow::VtkOptions o = make_vtk_options(fields, single, spacing, origin, units);
            return lattiflow::write_vtk(p.s(), path, o, time);
          },
          "path"_a, "fields"_a, "single"_a, "spacing"_a, "origin"_a, "time"_a, "units"_a = VtkUnits());

  nb::class_<lattiflow::VtkSeries>(m, "VtkSeries")
      .def(
          "__init__",
          [](lattiflow::VtkSeries* self, const std::string& prefix,
             const std::vector<std::string>& fields, bool single, std::array<double, 3> spacing,
             std::array<double, 3> origin, double dt, const VtkUnits& units) {
            new (self) lattiflow::VtkSeries(prefix, make_vtk_options(fields, single, spacing, origin, units),
                                            dt);
          },
          "prefix"_a, "fields"_a, "single"_a, "spacing"_a, "origin"_a, "dt"_a, "units"_a = VtkUnits())
      .def("write", [](lattiflow::VtkSeries& s, const PySolver& p) { return s.write(p.s()); })
      .def("write", [](lattiflow::VtkSeries& s, const PyRefined& p) { return s.write(p.s()); })
      .def_prop_ro("pvd_path", &lattiflow::VtkSeries::pvd_path)
      .def("__len__", &lattiflow::VtkSeries::size);
}
