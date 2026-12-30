// LattiFlow library: Kokkos lifetime, string helpers and the solver factory.
// The solver kernels are compiled in units generated from
// src/uniform_instance.cpp.in and src/refined_instance.cpp.in.
#include "lattiflow/lattiflow.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Kokkos_Core.hpp>

#include "uniform_factory.hpp"

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
#define LATTIFLOW_HAS_GPU 1
#else
#define LATTIFLOW_HAS_GPU 0
#endif

namespace lattiflow {

#ifdef LATTIFLOW_ENABLE_MPI
namespace detail {
std::unique_ptr<Solver> make_mpi_solver(const Config& cfg);  // src/mpi.cpp
}
#endif

namespace {

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

}  // namespace

Lattice parse_lattice(const std::string& name) {
  const std::string n = lower(name);
  if (n == "d2q9") return Lattice::D2Q9;
  if (n == "d3q19") return Lattice::D3Q19;
  if (n == "d3q27") return Lattice::D3Q27;
  if (n == "d2q5" || n == "d3q7")
    throw std::invalid_argument("lattiflow: " + name +
                                " is a scalar-transport lattice; it cannot solve the flow. "
                                "Use D2Q9, D3Q19 or D3Q27 (scalars use it through add_scalar()).");
  throw std::invalid_argument("lattiflow: unknown lattice '" + name +
                              "' (use D2Q9, D3Q19 or D3Q27)");
}

Precision parse_precision(const std::string& name) {
  const std::string n = lower(name);
  if (n == "double" || n == "fp64" || n == "f64" || n == "64") return Precision::Double;
  if (n == "single" || n == "float" || n == "fp32" || n == "f32" || n == "32")
    return Precision::Single;
  throw std::invalid_argument("lattiflow: unknown precision '" + name + "' (use double or single)");
}

std::string to_string(Precision precision) {
  return precision == Precision::Single ? "single" : "double";
}

Collision parse_collision(const std::string& name) {
  const std::string n = lower(name);
  if (n == "bgk" || n == "srt") return Collision::BGK;
  if (n == "trt") return Collision::TRT;
  if (n == "mrt") return Collision::MRT;
  if (n == "hrr") return Collision::HRR;
  throw std::invalid_argument("lattiflow: unknown collision '" + name +
                              "' (use bgk, trt, mrt or hrr)");
}

std::string to_string(Collision collision) {
  switch (collision) {
    case Collision::BGK: return "bgk";
    case Collision::TRT: return "trt";
    case Collision::MRT: return "mrt";
    case Collision::HRR: return "hrr";
  }
  return "?";
}

Equilibrium parse_equilibrium(const std::string& name) {
  const std::string n = lower(name);
  if (n == "standard") return Equilibrium::Standard;
  if (n == "corrected") return Equilibrium::Corrected;
  throw std::invalid_argument("lattiflow: unknown equilibrium '" + name +
                              "' (use standard or corrected)");
}

std::string to_string(Equilibrium equilibrium) {
  return equilibrium == Equilibrium::Corrected ? "corrected" : "standard";
}

ForceTerm parse_force_term(const std::string& name) {
  const std::string n = lower(name);
  if (n == "guo") return ForceTerm::Guo;
  if (n == "first_order") return ForceTerm::FirstOrder;
  throw std::invalid_argument("lattiflow: unknown forcing '" + name + "' (use guo or first_order)");
}

std::string to_string(ForceTerm forcing) {
  return forcing == ForceTerm::FirstOrder ? "first_order" : "guo";
}

Device parse_device(const std::string& name) {
  const std::string n = lower(name);
  if (n == "auto") return Device::Auto;
  if (n == "cpu" || n == "host") return Device::CPU;
  if (n == "gpu" || n == "cuda" || n == "hip" || n == "sycl") return Device::GPU;
  throw std::invalid_argument("lattiflow: unknown device '" + name + "' (use auto, cpu or gpu)");
}

std::string to_string(Lattice lattice) {
  switch (lattice) {
    case Lattice::D2Q9: return "D2Q9";
    case Lattice::D3Q19: return "D3Q19";
    case Lattice::D3Q27: return "D3Q27";
    case Lattice::Auto: return "auto";
  }
  return "?";
}

std::string to_string(Device device) {
  switch (device) {
    case Device::Auto: return "auto";
    case Device::CPU: return "cpu";
    case Device::GPU: return "gpu";
  }
  return "?";
}

void initialize(int argc, char** argv) {
  if (Kokkos::is_initialized()) return;
  if (Kokkos::is_finalized())
    throw std::runtime_error("lattiflow: cannot initialize again after finalize() in this process");
#if defined(KOKKOS_ENABLE_THREADS) && !defined(KOKKOS_ENABLE_OPENMP)
  // Kokkos with C++ threads (the Windows wheel) starts with one thread unless told otherwise;
  // OpenMP starts with every core. Ask for every core here, unless the caller or the
  // environment gives a number.
  bool given = std::getenv("KOKKOS_NUM_THREADS") != nullptr;
  std::vector<std::string> store;
  for (int i = 0; i < argc && argv != nullptr && argv[i] != nullptr; ++i) {
    store.emplace_back(argv[i]);
    if (store.back().rfind("--kokkos-num-threads", 0) == 0 ||
        store.back().rfind("--kokkos-threads", 0) == 0)
      given = true;
  }
  const unsigned cores = std::thread::hardware_concurrency();
  if (!given && cores > 1) {
    if (store.empty()) store.emplace_back("lattiflow");
    store.push_back("--kokkos-num-threads=" + std::to_string(cores));
    std::vector<char*> args;
    for (auto& s : store) args.push_back(s.data());
    args.push_back(nullptr);
    int n = int(store.size());
    Kokkos::initialize(n, args.data());
    return;
  }
#endif
  if (argc > 0 && argv != nullptr)
    Kokkos::initialize(argc, argv);
  else
    Kokkos::initialize();
}

void finalize() {
  if (Kokkos::is_initialized()) Kokkos::finalize();
}

bool is_initialized() { return Kokkos::is_initialized(); }

int num_threads() {
  return Kokkos::is_initialized() ? Kokkos::DefaultHostExecutionSpace().concurrency() : 0;
}

bool single_precision_available() {
#ifdef LATTIFLOW_SINGLE_PRECISION
  return true;
#else
  return false;
#endif
}

void detail::throw_no_single_precision() {
  throw std::runtime_error(
      "lattiflow: this build of LattiFlow has double precision only; use precision=\"double\", or "
      "rebuild with -DLATTIFLOW_SINGLE_PRECISION=ON for single precision");
}

void detail::throw_no_lattice(Lattice lattice) {
  std::string built;
#ifdef LATTIFLOW_D2Q9
  built += " D2Q9";
#endif
#ifdef LATTIFLOW_D3Q19
  built += " D3Q19";
#endif
#ifdef LATTIFLOW_D3Q27
  built += " D3Q27";
#endif
  throw std::runtime_error("lattiflow: this build of LattiFlow does not have the lattice " +
                           to_string(lattice) + " (it has" + built +
                           "); rebuild with it in -DLATTIFLOW_LATTICES, e.g. \"D2Q9;D3Q19;D3Q27\"");
}

bool gpu_available() { return LATTIFLOW_HAS_GPU != 0; }

std::vector<double> sponge_ramp(std::array<int, 3> shape, std::array<double, 6> widths,
                                double rate) {
  for (int a = 0; a < 3; ++a)
    if (shape[a] < 1) throw std::invalid_argument("lattiflow::sponge_ramp: shape must be >= 1");
  for (double w : widths)
    if (!(w >= 0.0)) throw std::invalid_argument("lattiflow::sponge_ramp: widths must be >= 0");
  std::vector<double> out(std::size_t(shape[0]) * shape[1] * shape[2], 0.0);
  std::size_t k = 0;
  for (int x = 0; x < shape[0]; ++x)
    for (int y = 0; y < shape[1]; ++y)
      for (int z = 0; z < shape[2]; ++z, ++k) {
        const int c[3] = {x, y, z};
        double s = 0.0;  // largest 1 - d / width over the faces
        for (int a = 0; a < 3; ++a) {
          if (widths[2 * a] > 0.0) s = std::max(s, 1.0 - (c[a] + 0.5) / widths[2 * a]);
          if (widths[2 * a + 1] > 0.0)
            s = std::max(s, 1.0 - (shape[a] - c[a] - 0.5) / widths[2 * a + 1]);
        }
        out[k] = rate * s * s;
      }
  return out;
}

std::unique_ptr<Solver> make_solver(const Config& cfg) {
  if (cfg.lattice == Lattice::Auto) {  // follow the grid dimension
    Config c = cfg;
    c.lattice = cfg.nz > 1 ? Lattice::D3Q19 : Lattice::D2Q9;
    return make_solver(c);
  }
  if (!Kokkos::is_initialized())
    throw std::runtime_error("lattiflow: call lattiflow::initialize() (or use lattiflow::ScopeGuard) first");
  const bool corrected = cfg.equilibrium == Equilibrium::Corrected;
  if (corrected && cfg.lattice != Lattice::D3Q19)
    throw std::invalid_argument("lattiflow: the corrected equilibrium (Config::equilibrium) is for "
                                "D3Q19 only, not " + to_string(cfg.lattice) +
                                "; use the standard equilibrium");
  if (corrected && cfg.mpi_comm != nullptr)
    throw std::invalid_argument("lattiflow: the corrected equilibrium (Config::equilibrium) is not "
                                "supported with MPI (Config::mpi_comm); use the standard equilibrium");
  if (cfg.forcing != ForceTerm::Guo && cfg.mpi_comm != nullptr)
    throw std::invalid_argument("lattiflow: the first-order force term (Config::forcing) is not "
                                "supported with MPI (Config::mpi_comm); use the force term guo");
  if (cfg.forcing != ForceTerm::Guo && cfg.collision == Collision::HRR)
    throw std::invalid_argument("lattiflow: the first-order force term (Config::forcing) gains nothing "
                                "with the HRR collision; use the collision TRT or MRT");
  if (cfg.mpi_comm != nullptr) {
#ifdef LATTIFLOW_ENABLE_MPI
    return detail::make_mpi_solver(cfg);
#else
    throw std::invalid_argument("lattiflow: Config::mpi_comm is set but LattiFlow was built "
                                "without MPI; rebuild with -DLATTIFLOW_ENABLE_MPI=ON");
#endif
  }
  const Device device =
      cfg.device == Device::Auto ? (gpu_available() ? Device::GPU : Device::CPU) : cfg.device;
  switch (cfg.lattice) {
#ifdef LATTIFLOW_D2Q9
    case Lattice::D2Q9: return detail::make_uniform<detail::D2Q9>(cfg, device);
#endif
#ifdef LATTIFLOW_D3Q19
    case Lattice::D3Q19:
      if (corrected) return detail::make_uniform<detail::D3Q19C>(cfg, device);
      return detail::make_uniform<detail::D3Q19>(cfg, device);
#endif
#ifdef LATTIFLOW_D3Q27
    case Lattice::D3Q27: return detail::make_uniform<detail::D3Q27>(cfg, device);
#endif
    default: detail::throw_no_lattice(cfg.lattice);
  }
}

}  // namespace lattiflow
