// Factory for the block-refined solver: dispatches on the lattice. The Kokkos
// kernels are instantiated in units generated from src/refined_instance.cpp.in.
#include "lattiflow/refined.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LATTIFLOW_ENABLE_MPI
#include <mpi.h>
#endif

#include "refined_factory.hpp"

namespace lattiflow {

ScalarFn level0_field(std::vector<double> values, std::array<int, 3> n) {
  if (n[0] < 1 || n[1] < 1 || n[2] < 1 || values.size() != std::size_t(n[0]) * n[1] * n[2])
    throw std::invalid_argument("lattiflow::level0_field: got " + std::to_string(values.size()) +
                                " values for the shape (" + std::to_string(n[0]) + ", " +
                                std::to_string(n[1]) + ", " + std::to_string(n[2]) + ")");
  return [v = std::move(values), n](std::size_t count, const double* x, const double* y,
                                    const double* z, double* out) {
    for (std::size_t k = 0; k < count; ++k) {
      const double r[3] = {x[k], y[k], z[k]};
      int i0[3] = {0, 0, 0}, i1[3] = {0, 0, 0};
      double w[3] = {0.0, 0.0, 0.0};
      for (int d = 0; d < 3; ++d) {
        const double t = r[d] - 0.5;
        i0[d] = std::clamp(int(std::floor(t)), 0, n[d] - 1);
        i1[d] = std::min(i0[d] + 1, n[d] - 1);
        w[d] = std::clamp(t - i0[d], 0.0, 1.0);
      }
      double sum = 0.0;
      for (int c = 0; c < 8; ++c) {
        const int i[3] = {c & 1 ? i1[0] : i0[0], c & 2 ? i1[1] : i0[1], c & 4 ? i1[2] : i0[2]};
        const double wc = (c & 1 ? w[0] : 1.0 - w[0]) * (c & 2 ? w[1] : 1.0 - w[1]) *
                          (c & 4 ? w[2] : 1.0 - w[2]);
        if (wc != 0.0) sum += wc * v[(std::size_t(i[0]) * n[1] + i[1]) * n[2] + i[2]];
      }
      out[k] = sum;
    }
  };
}

VectorFn level0_vector_field(const std::vector<double>& values, std::array<int, 3> n, int dim) {
  const std::size_t cells = std::size_t(n[0]) * n[1] * n[2];
  if (dim < 1 || dim > 3 || values.size() != cells * dim)
    throw std::invalid_argument("lattiflow::level0_vector_field: got " +
                                std::to_string(values.size()) + " values, expected dim*nx*ny*nz = " +
                                std::to_string(cells * dim));
  std::array<ScalarFn, 3> comp;
  for (int a = 0; a < dim; ++a)
    comp[a] = level0_field(
        std::vector<double>(values.begin() + a * cells, values.begin() + (a + 1) * cells), n);
  return [comp, dim](std::size_t count, const double* x, const double* y, const double* z,
                     double* u) {
    std::vector<double> v(count);
    for (int a = 0; a < 3; ++a) {
      if (a < dim) comp[a](count, x, y, z, v.data());
      for (std::size_t k = 0; k < count; ++k) u[3 * k + a] = a < dim ? v[k] : 0.0;
    }
  };
}

ScalarFn level0_cells(std::vector<double> values, std::array<int, 3> n) {
  if (n[0] < 1 || n[1] < 1 || n[2] < 1 || values.size() != std::size_t(n[0]) * n[1] * n[2])
    throw std::invalid_argument("lattiflow::level0_cells: got " + std::to_string(values.size()) +
                                " values for the shape (" + std::to_string(n[0]) + ", " +
                                std::to_string(n[1]) + ", " + std::to_string(n[2]) + ")");
  return [v = std::move(values), n](std::size_t count, const double* x, const double* y,
                                    const double* z, double* out) {
    for (std::size_t k = 0; k < count; ++k) {
      const double r[3] = {x[k], y[k], z[k]};
      int i[3];
      for (int d = 0; d < 3; ++d) i[d] = std::clamp(int(std::floor(r[d])), 0, n[d] - 1);
      out[k] = v[(std::size_t(i[0]) * n[1] + i[1]) * n[2] + i[2]];
    }
  };
}

void RefinedSolver::set_fields(const std::vector<double>& rho, const std::vector<double>& u) {
  const Config& c = config();
  const std::array<int, 3> n{c.nx, c.ny, c.nz};
  const std::size_t cells = std::size_t(c.nx) * c.ny * c.nz;
  const int nd = dim();
  if (rho.size() != cells)
    throw std::invalid_argument("lattiflow::set_fields: rho has " + std::to_string(rho.size()) +
                                " values, expected nx*ny*nz = " + std::to_string(cells));
  if (u.size() != cells * nd)
    throw std::invalid_argument("lattiflow::set_fields: u has " + std::to_string(u.size()) +
                                " values, expected dim*nx*ny*nz = " + std::to_string(cells * nd));
  std::vector<ScalarFn> comp;
  for (int a = 0; a < nd; ++a)
    comp.push_back(
        level0_cells(std::vector<double>(u.begin() + a * cells, u.begin() + (a + 1) * cells), n));
  set_fields(level0_cells(rho, n), [&](std::size_t count, const double* x, const double* y,
                                       const double* z, double* out) {
    std::vector<double> v(count);
    for (int a = 0; a < nd; ++a) {
      comp[a](count, x, y, z, v.data());
      for (std::size_t k = 0; k < count; ++k) out[3 * k + a] = v[k];
    }
  });
}

void RefinedSolver::set_body_force_field(const std::vector<double>& f) {
  const Config& c = config();
  set_body_force_field(f.empty() ? VectorFn() : level0_vector_field(f, {c.nx, c.ny, c.nz}, dim()));
}

void RefinedSolver::set_brinkman(const std::vector<double>& alpha) {
  const Config& c = config();
  if (alpha.size() != std::size_t(c.nx) * c.ny * c.nz)
    throw std::invalid_argument("lattiflow::set_brinkman: got " + std::to_string(alpha.size()) +
                                " values, expected nx*ny*nz");
  set_brinkman(level0_field(alpha, {c.nx, c.ny, c.nz}));
}

void RefinedSolver::set_scalar_source(int s, const ScalarSource& source) {
  const Config& c = config();
  RefinedScalarSource r;
  r.rate = source.rate;
  r.velocity = source.velocity;
  if (!source.field.empty()) r.field = level0_field(source.field, {c.nx, c.ny, c.nz});
  set_scalar_source(s, r);
}

void RefinedSolver::set_sponge(const Sponge& sponge) {
  const Config& c = config();
  const std::array<int, 3> n{c.nx, c.ny, c.nz};
  RefinedSponge r;
  r.velocity = sponge.velocity;
  r.scalars = sponge.scalars;
  r.directions = sponge.directions;
  r.rotation = sponge.rotation;
  if (!sponge.rate.empty()) r.rate = level0_field(sponge.rate, n);
  if (!sponge.velocity_field.empty())
    r.velocity_field = level0_vector_field(sponge.velocity_field, n, dim());
  for (const auto& f : sponge.scalar_fields)
    r.scalar_fields.push_back(f.empty() ? ScalarFn() : level0_field(f, n));
  set_sponge(r);
}

std::unique_ptr<RefinedSolver> make_refined_solver(const Config& cfg, int block_size) {
  if (cfg.lattice == Lattice::Auto) {  // follow the grid dimension
    Config c = cfg;
    c.lattice = cfg.nz > 1 ? Lattice::D3Q19 : Lattice::D2Q9;
    return make_refined_solver(c, block_size);
  }
  if (!is_initialized())
    throw std::runtime_error("lattiflow: call lattiflow::initialize() (or use lattiflow::ScopeGuard) first");
  if (cfg.equilibrium != Equilibrium::Standard)
    throw std::invalid_argument("lattiflow::make_refined_solver: the refined solver does not support "
                                "the corrected equilibrium (Config::equilibrium); use the standard "
                                "equilibrium, or the regular Solver");
  if (cfg.forcing != ForceTerm::Guo && cfg.collision == Collision::HRR)
    throw std::invalid_argument("lattiflow::make_refined_solver: the first-order force term "
                                "(Config::forcing) gains nothing with the HRR collision; use the "
                                "collision TRT or MRT");
  if (cfg.mpi_comm != nullptr) {  // not decomposed yet: refuse rather than run the whole grid per rank
#ifdef LATTIFLOW_ENABLE_MPI
    int initialized = 0, size = 1;
    MPI_Initialized(&initialized);
    if (initialized) MPI_Comm_size(*static_cast<const MPI_Comm*>(cfg.mpi_comm), &size);
    if (size > 1)
      throw std::invalid_argument("lattiflow::make_refined_solver: the refined solver does not "
                                  "support MPI yet, but Config::mpi_comm has " +
                                  std::to_string(size) + " ranks; leave mpi_comm unset (one "
                                  "device) or pass a one-rank communicator");
#else
    throw std::invalid_argument("lattiflow: Config::mpi_comm is set but LattiFlow was built "
                                "without MPI; rebuild with -DLATTIFLOW_ENABLE_MPI=ON");
#endif
  }
  const Device device =
      cfg.device == Device::Auto ? (gpu_available() ? Device::GPU : Device::CPU) : cfg.device;
  switch (cfg.lattice) {
#ifdef LATTIFLOW_D2Q9
    case Lattice::D2Q9: return detail::make_refined<detail::D2Q9>(cfg, device, block_size);
#endif
#ifdef LATTIFLOW_D3Q19
    case Lattice::D3Q19:
#ifdef LATTIFLOW_REFINED_3D
      return detail::make_refined<detail::D3Q19>(cfg, device, block_size);
#endif
#endif
#ifdef LATTIFLOW_D3Q27
    case Lattice::D3Q27:
#ifdef LATTIFLOW_REFINED_3D
      return detail::make_refined<detail::D3Q27>(cfg, device, block_size);
#endif
#endif
#if !defined(LATTIFLOW_REFINED_3D) && (defined(LATTIFLOW_D3Q19) || defined(LATTIFLOW_D3Q27))
      throw std::runtime_error(
          "lattiflow: this build of LattiFlow was configured with -DLATTIFLOW_REFINED_3D=OFF; "
          "rebuild with it ON to use 3D refined grids");
#endif
    default: detail::throw_no_lattice(cfg.lattice);
  }
}

std::vector<int> refined_block_sizes() {
  std::vector<int> sizes{16};
#ifdef LATTIFLOW_BLOCK_32
  sizes.push_back(32);
#endif
#ifdef LATTIFLOW_BLOCK_64
  sizes.push_back(64);
#endif
  return sizes;
}

bool refined_3d_available() {
#ifdef LATTIFLOW_REFINED_3D
  return true;
#else
  return false;
#endif
}

}  // namespace lattiflow
