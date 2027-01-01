// MPI domain decomposition of the regular Solver (docs/algorithms/mpi.md).
// Compiled only with -DLATTIFLOW_ENABLE_MPI=ON.
//
// The grid is cut into slabs along x (the slowest index of the user's C-order
// arrays, so a rank's part of every global array is one contiguous block).
// Each rank runs an ordinary single-device solver on its slab plus one ghost
// plane on each side, nx_local = n + 2. After every time step the ghost planes
// get the post-collision populations of the neighbouring ranks' edge planes;
// the pull streaming of the next step then reads them like any other cell.
// The ghost planes are updated by the kernel too (with wrong values that the
// exchange overwrites), so the single-device kernels are used unchanged and
// every interior cell does exactly the arithmetic it does on one device.
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/output/checkpoint.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/uniform/halo.hpp"
#include "lattiflow/lattiflow.hpp"

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
#define LATTIFLOW_HAS_GPU 1
#else
#define LATTIFLOW_HAS_GPU 0
#endif

namespace lattiflow::detail {

namespace {

[[noreturn]] void unsupported(const char* what) {
  throw std::runtime_error(std::string("lattiflow::") + what +
                           ": not available with MPI (Config::mpi_comm). The MPI solver "
                           "takes geometry from set_geometry() only; use one device for "
                           "bodies, IBM, forces on walls and zero-copy views.");
}

// Features not yet ported to the MPI solver (two-phase flow, post-processing).
[[noreturn]] void not_ported(const char* what) {
  throw std::runtime_error(std::string("lattiflow::") + what +
                           ": not available with MPI (Config::mpi_comm) yet; use one device.");
}

void check_size(std::size_t got, std::size_t want, const char* what) {
  if (got != want)
    throw std::invalid_argument(std::string("lattiflow::") + what + ": got " +
                                std::to_string(got) + " values, expected " +
                                std::to_string(want));
}

template <class Exec, class Real>
class MpiSolver final : public Solver {
  using Mem = typename Exec::memory_space;
  // Populations f(x, y, z, i) of the local solver, seen through its DeviceArray.
  using Pops = Kokkos::View<Real****, Kokkos::LayoutStride, Mem,
                            Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

 public:
  MpiSolver(const Config& cfg, MPI_Comm comm, std::unique_ptr<Solver> local)
      : s_(std::move(local)) {
    MPI_Comm_dup(comm, &comm_);
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);
    cfg_ = s_->config();
    cfg_.nx = cfg.nx;
    cfg_.mpi_comm = cfg.mpi_comm;
    nx_ = cfg.nx;
    ny_ = cfg_.ny;
    nz_ = cfg_.nz;
    for (int r = 0; r < size_; ++r) {
      starts_.push_back(slab_start(nx_, size_, r));
      counts_.push_back(slab_size(nx_, size_, r));
    }
    x0_ = starts_[rank_];
    nl_ = counts_[rank_];
    lo_ = (rank_ + size_ - 1) % size_;  // periodic in x: rank 0's lower neighbour is the last
    hi_ = (rank_ + 1) % size_;
    ids_.assign(std::size_t(num_cells()), kFluid);
    local_ids_ = scatter(ids_, plane(), 1);
    fluid_cells_ = num_cells();
    halo_ = HaloBuffers<Exec, Real>(2 * plane() * std::size_t(q()));  // the flow has the largest q
  }

  ~MpiSolver() override {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) MPI_Comm_free(&comm_);
  }

  // ---- description -------------------------------------------------------
  const Config& config() const override { return cfg_; }
  int dim() const override { return s_->dim(); }
  int q() const override { return s_->q(); }
  std::array<int, 3> shape() const override { return {nx_, ny_, nz_}; }
  long long num_cells() const override { return 1LL * nx_ * ny_ * nz_; }
  std::string backend() const override { return s_->backend(); }
  double viscosity() const override { return s_->viscosity(); }
  std::size_t memory_bytes() const override { return s_->memory_bytes(); }  // this rank

  // ---- initial state -----------------------------------------------------
  void set_uniform(double rho, double ux, double uy, double uz) override {
    s_->set_uniform(rho, ux, uy, uz);
  }
  void set_fields(const std::vector<double>& rho, const std::vector<double>& u) override {
    check_size(rho.size(), std::size_t(num_cells()), "set_fields (rho)");
    check_size(u.size(), std::size_t(num_cells()) * dim(), "set_fields (u)");
    s_->set_fields(scatter(rho, plane(), 1), scatter(u, plane(), dim()));
  }

  // ---- geometry, boundaries and forcing -----------------------------------
  // Outflow ghost populations live in the boundary cells and are not exchanged.
  CellId add_boundary(const Boundary& b) override {
    if (b.type == BoundaryType::Outflow) not_ported("add_boundary(Outflow)");
    return s_->add_boundary(b);
  }
  void update_boundary(CellId id, const Boundary& b) override {
    if (b.type == BoundaryType::Outflow) not_ported("update_boundary(Outflow)");
    s_->update_boundary(id, b);
  }
  void set_boundary_profile(CellId id, const std::vector<double>& u) override {
    check_size(u.size(), std::size_t(num_cells()) * dim(), "set_boundary_profile");
    s_->set_boundary_profile(id, scatter(u, plane(), dim()));  // ghost planes included
  }
  CellId add_porous(const PorousZone& z) override { return s_->add_porous(z); }
  void update_porous(CellId id, const PorousZone& z) override { s_->update_porous(id, z); }
  CellId add_geometry(const Mesh&, const GeometryOptions&) override { unsupported("add_geometry"); }
  CellId add_geometry(const Polygon&, const GeometryOptions&) override {
    unsupported("add_geometry");
  }
  std::array<double, 6> boundary_force(CellId, std::array<double, 3>) const override {
    unsupported("boundary_force");
  }
  double boundary_flow(CellId) const override {
    unsupported("boundary_flow");
  }
  double scalar_flux(CellId, int) override {
    unsupported("scalar_flux");
  }
  void set_body_motion(CellId, std::array<double, 3>, std::array<double, 3>) override {
    unsupported("set_body_motion");
  }
  std::array<double, 3> body_position(CellId) const override { unsupported("body_position"); }
  std::array<double, 3> body_displacement(CellId) const override {
    unsupported("body_displacement");
  }
  std::array<double, 3> body_velocity(CellId) const override { unsupported("body_velocity"); }
  std::vector<BodyRecord> body_history(CellId, bool) override { unsupported("body_history"); }
  void set_geometry(const std::vector<CellId>& ids) override {
    check_size(ids.size(), std::size_t(num_cells()), "set_geometry");
    std::vector<CellId> local = scatter(ids, plane(), 1);
    // The local solver checks that the ids are registered, but sees only its
    // slab: agree on the outcome, so a bad id throws on every rank (no hang),
    // and ranks whose slab was fine go back to their previous geometry.
    std::string error;
    try {
      s_->set_geometry(local);
    } catch (const std::exception& e) {
      error = e.what();
    }
    int ok = error.empty() ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm_);
    if (!ok) {
      if (error.empty()) s_->set_geometry(local_ids_);
      throw std::invalid_argument(error.empty() ? "lattiflow::set_geometry: an id on another rank "
                                                  "was not registered with add_boundary() / "
                                                  "add_porous()"
                                                : error);
    }
    ids_ = ids;
    local_ids_ = std::move(local);
    fluid_cells_ = std::count_if(ids_.begin(), ids_.end(), [](CellId id) { return !is_boundary(id); });
  }
  std::vector<CellId> geometry() const override { return ids_; }
  long long num_fluid_cells() const override { return fluid_cells_; }
  void set_body_force(double fx, double fy, double fz) override { s_->set_body_force(fx, fy, fz); }
  void set_body_force_field(const std::vector<double>& f) override {
    for (double v : f)  // checked on the global array: the same outcome on every rank
      if (!std::isfinite(v))
        throw std::invalid_argument("lattiflow::set_body_force_field: the force must be finite");
    if (!f.empty()) check_size(f.size(), std::size_t(num_cells()) * dim(), "set_body_force_field");
    s_->set_body_force_field(f.empty() ? f : scatter(f, plane(), dim()));
  }

  // ---- scalars ---------------------------------------------------------------
  int add_scalar(double diffusivity) override { return s_->add_scalar(diffusivity); }
  int num_scalars() const override { return s_->num_scalars(); }
  double scalar_diffusivity(int s) const override { return s_->scalar_diffusivity(s); }
  void set_scalar_uniform(double value, int s) override { s_->set_scalar_uniform(value, s); }
  void set_scalar(const std::vector<double>& values, int s) override {
    check_size(values.size(), std::size_t(num_cells()), "set_scalar");
    s_->set_scalar(scatter(values, plane(), 1), s);
  }
  std::vector<double> scalar(int s) const override { return gather(s_->scalar(s), plane(), 1); }
  double total_scalar(int s) const override {
    // with a source term the value is not the sum of the populations (scalar.hpp)
    if (s >= 0 && s < kMaxScalars && (source_[s] || relaxed_[s])) return sum_interior(s_->scalar(s));
    return sum_interior(s_->populations(s));
  }
  // Source terms and sponge: the per-cell fields go to the slab with its ghost
  // planes; then the ghost planes of the shifted scalar populations are refreshed.
  void set_scalar_source(int s, const ScalarSource& src) override {
    ScalarSource local = src;
    if (!src.field.empty()) {
      check_size(src.field.size(), std::size_t(num_cells()), "set_scalar_source");
      local.field = scatter(src.field, plane(), 1);
    }
    s_->set_scalar_source(s, local);
    exchange(s);
    source_[s] = src.rate != 0.0 || src.velocity != std::array<double, 3>{} ||
                 std::any_of(src.field.begin(), src.field.end(), [](double v) { return v != 0.0; });
  }
  void set_sponge(const Sponge& sp) override {
    Sponge local = sp;
    bool any = false;
    for (double r : sp.rate) {  // checked on the global array: the same outcome on every rank
      if (!(r >= 0.0 && r < 2.0))
        throw std::invalid_argument("lattiflow::set_sponge: the rate must be >= 0 and below 2 "
                                    "per time step (got " + std::to_string(r) + ")");
      any = any || r > 0.0;
    }
    if (!sp.rate.empty()) {
      check_size(sp.rate.size(), std::size_t(num_cells()), "set_sponge (rate)");
      local.rate = scatter(sp.rate, plane(), 1);
    }
    if (!sp.velocity_field.empty()) {
      check_size(sp.velocity_field.size(), std::size_t(num_cells()) * dim(),
                 "set_sponge (velocity_field)");
      local.velocity_field = scatter(sp.velocity_field, plane(), dim());
    }
    for (std::size_t s = 0; s < sp.scalar_fields.size(); ++s)
      if (!sp.scalar_fields[s].empty()) {
        check_size(sp.scalar_fields[s].size(), std::size_t(num_cells()), "set_sponge (scalar_fields)");
        local.scalar_fields[s] = scatter(sp.scalar_fields[s], plane(), 1);
      }
    s_->set_sponge(local);
    for (int s = 0; s < s_->num_scalars(); ++s) {
      exchange(s);
      const std::size_t k = std::size_t(s);
      relaxed_[s] = any && ((k < sp.scalar_fields.size() && !sp.scalar_fields[k].empty()) ||
                            (k < sp.scalars.size() && !std::isnan(sp.scalars[k])));
    }
  }
  void set_gravity(double gx, double gy, double gz) override { s_->set_gravity(gx, gy, gz); }
  void set_buoyancy(int s, double expansion, double reference) override {
    s_->set_buoyancy(s, expansion, reference);
  }
  std::array<double, 3> gravity() const override { return s_->gravity(); }
  std::array<double, 2> buoyancy(int s) const override { return s_->buoyancy(s); }

  // ---- not yet ported: two-phase flow and post-processing -------------------
  void add_phase_field(const PhaseField&) override { not_ported("add_phase_field"); }
  bool has_phase_field() const override { return false; }
  void set_phase(const std::vector<double>&, const std::vector<double>&) override {
    not_ported("set_phase");
  }
  std::vector<double> phase() const override { not_ported("phase"); }
  std::vector<double> pressure() const override {  // single phase: rho c_s^2
    std::vector<double> p = density();
    for (double& v : p) v /= 3.0;
    return p;
  }
  FieldData derived(const std::string&, const FieldRef&, const PostOptions&) const override {
    not_ported("derived");
  }
  DeviceArray device_derived(const std::string&, const FieldRef&, const PostOptions&) override {
    not_ported("device_derived");
  }
  std::vector<double> reduce(const std::string&, const FieldRef&,
                             const ReduceOptions&) const override {
    not_ported("reduce");
  }
  Nusselt nusselt(int, int, double, double) const override { not_ported("nusselt"); }
  void start_averaging(const std::vector<std::string>&, int, bool) override {
    not_ported("start_averaging");
  }
  void stop_averaging() override { not_ported("stop_averaging"); }
  void reset_averaging() override { not_ported("reset_averaging"); }
  long long averaging_samples() const override { return 0; }
  FieldData time_covariance(const std::string&, const std::string&) const override {
    not_ported("time_covariance");
  }

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    MPI_Barrier(comm_);
    const SteadyTimer timer;
    for (int k = 0; k < steps; ++k) {
      s_->run(1);
      exchange(-1);
      for (int s = 0; s < s_->num_scalars(); ++s) exchange(s);
    }
    double seconds = timer.seconds();
    MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, comm_);
    last_seconds_ = seconds;
    last_mlups_ = (steps > 0 && seconds > 0) ? double(fluid_cells_) * steps / seconds / 1.0e6 : 0.0;
  }
  long long time_step() const override { return s_->time_step(); }

  // ---- results -----------------------------------------------------------
  std::vector<double> density() const override { return gather(s_->density(), plane(), 1); }
  std::vector<double> velocity() const override {
    return gather(s_->velocity(), plane(), dim());
  }
  double total_mass() const override { return sum_interior(s_->populations(-1)); }

  // ---- full state ----------------------------------------------------------
  std::vector<double> populations(int which) const override {
    return gather(s_->populations(which), plane() * field_q(which), 1);
  }
  void set_populations(const std::vector<double>& values, int which) override {
    const std::size_t block = plane() * field_q(which);
    check_size(values.size(), std::size_t(nx_) * block, "set_populations");
    s_->set_populations(scatter(values, block, 1), which);
  }
  void set_tau(double tau) override { s_->set_tau(tau); }
  void set_scalar_diffusivity(int s, double d) override { s_->set_scalar_diffusivity(s, d); }

  // ---- checkpoint: `path` holds the header (global grid, number of ranks), ----
  // path + ".rank<r>" the state of rank r's slab with its ghost planes.
  // Every rank first writes its complete file as <file>.tmp. Only when all have
  // succeeded are the files renamed (the index last), so a failed write leaves
  // the earlier checkpoint whole. A failed rename can leave files of two saves;
  // the new files not yet renamed then stay as <file>.tmp.
  void save_checkpoint(const std::string& path) const override {
    const std::string mine = rank_file(path);
    const auto on_all_ranks = [&](const auto& action) {
      std::string error;
      try {
        action();
      } catch (const std::exception& e) {
        error = e.what();
      }
      agree(error, "save_checkpoint");
    };
    try {
      on_all_ranks([&] {
        s_->save_checkpoint(mine + ".tmp");
        if (rank_ == 0) {
          CheckpointWriter w(path + ".tmp");
          checkpoint_header(w, "regular", lattice_name(dim(), q()), nx_, ny_, nz_, precision(), size_);
          w.close();
        }
      });
    } catch (...) {
      std::error_code ignored;  // the writers' own temporary files end in .tmp.tmp
      for (const char* end : {".tmp", ".tmp.tmp"}) {
        std::filesystem::remove(mine + end, ignored);
        if (rank_ == 0) std::filesystem::remove(path + end, ignored);
      }
      throw;
    }
    on_all_ranks([&] { std::filesystem::rename(mine + ".tmp", mine); });
    on_all_ranks([&] {
      if (rank_ == 0) std::filesystem::rename(path + ".tmp", path);
    });
  }
  void load_checkpoint(const std::string& path) override {
    std::string error;
    try {
      CheckpointReader r(path);
      check_header(r, "regular", lattice_name(dim(), q()), nx_, ny_, nz_, precision(), size_);
      s_->load_checkpoint(rank_file(path));
    } catch (const std::exception& e) {
      error = e.what();
    }
    agree(error, "load_checkpoint");
  }

  // ---- zero-copy views: the local slab has ghost planes, so not offered ------
  DeviceArray device_populations(int) override { unsupported("device_populations"); }
  DeviceArray device_density() override { unsupported("device_density"); }
  DeviceArray device_velocity() override { unsupported("device_velocity"); }
  DeviceArray device_scalar(int) override { unsupported("device_scalar"); }

  // ---- point probes ---------------------------------------------------------
  // The rank that owns a cell probes it; the others add zeros.
  std::vector<double> probe(const std::vector<std::array<int, 3>>& cells) const override {
    const std::size_t nv = std::size_t(1 + dim() + num_scalars());
    std::vector<std::array<int, 3>> mine;
    std::vector<std::size_t> where;
    for (std::size_t c = 0; c < cells.size(); ++c) {
      const auto& p = cells[c];
      if (p[0] < 0 || p[0] >= nx_ || p[1] < 0 || p[1] >= ny_ || p[2] < 0 || p[2] >= nz_)
        throw std::invalid_argument("lattiflow::probe: cell (" + std::to_string(p[0]) + ", " +
                                    std::to_string(p[1]) + ", " + std::to_string(p[2]) +
                                    ") is outside the grid");
      if (p[0] >= x0_ && p[0] < x0_ + nl_) {
        mine.push_back({p[0] - x0_ + 1, p[1], p[2]});
        where.push_back(c);
      }
    }
    std::vector<double> out(cells.size() * nv, 0.0);
    if (!mine.empty()) {
      const std::vector<double> v = s_->probe(mine);
      for (std::size_t k = 0; k < mine.size(); ++k)
        std::copy_n(v.begin() + k * nv, nv, out.begin() + where[k] * nv);
    }
    MPI_Allreduce(MPI_IN_PLACE, out.data(), int(out.size()), MPI_DOUBLE, MPI_SUM, comm_);
    return out;
  }
  std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                 int every) override {
    if (steps < 0) throw std::invalid_argument("lattiflow::run_probes: steps must be >= 0");
    if (every < 1) throw std::invalid_argument("lattiflow::run_probes: every must be >= 1");
    const int samples = steps / every;
    std::vector<double> out;
    double seconds = 0;
    for (int k = 0; k < samples; ++k) {
      run(every);
      seconds += last_seconds_;
      const std::vector<double> v = probe(cells);
      out.insert(out.end(), v.begin(), v.end());
    }
    run(steps - samples * every);
    seconds += last_seconds_;
    last_seconds_ = seconds;
    last_mlups_ = (steps > 0 && seconds > 0) ? double(fluid_cells_) * steps / seconds / 1.0e6 : 0.0;
    return out;
  }

  // ---- performance and MPI -------------------------------------------------
  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }
  int mpi_rank() const override { return rank_; }
  bool mpi_all_ok(bool ok) const override {
    int all = ok ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all, 1, MPI_INT, MPI_MIN, comm_);
    return all == 1;
  }
  int mpi_size() const override { return size_; }

 private:
  std::size_t plane() const { return std::size_t(ny_) * nz_; }  // cells per x plane
  std::size_t field_q(int which) const {
    return which < 0 ? std::size_t(q()) : (dim() == 2 ? 5 : 7);
  }

  std::string rank_file(const std::string& path) const {
    return path + ".rank" + std::to_string(rank_);
  }
  std::string precision() const {
    return precision_name(cfg_.precision == Precision::Single ? 4 : 8);
  }

  // An error on one rank is an error on every rank (none waits for the others).
  void agree(const std::string& error, const char* what) const {
    int ok = error.empty() ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm_);
    if (!ok)
      throw std::runtime_error(error.empty() ? std::string("lattiflow::") + what +
                                                   ": failed on another rank (see its message)"
                                             : error);
  }

  // Global C-order array (comps components of nx planes, `block` values per
  // plane) -> this rank's planes x0 - 1 .. x0 + nl, wrapped periodically.
  template <class T>
  std::vector<T> scatter(const std::vector<T>& global, std::size_t block, int comps) const {
    const int nl = nl_ + 2;
    std::vector<T> local(std::size_t(comps) * nl * block);
    for (int c = 0; c < comps; ++c)
      for (int x = 0; x < nl; ++x) {
        const int xg = (x0_ - 1 + x + nx_) % nx_;
        std::copy_n(global.begin() + (std::size_t(c) * nx_ + xg) * block, block,
                    local.begin() + (std::size_t(c) * nl + x) * block);
      }
    return local;
  }

  // This rank's interior planes of a local array -> the global array, on every rank.
  template <class T>
  std::vector<T> gather(const std::vector<T>& local, std::size_t block, int comps) const {
    std::vector<T> global(std::size_t(comps) * nx_ * block);
    MPI_Datatype planes;
    MPI_Type_contiguous(int(block * sizeof(T)), MPI_BYTE, &planes);
    MPI_Type_commit(&planes);
    for (int c = 0; c < comps; ++c)
      MPI_Allgatherv(local.data() + (std::size_t(c) * (nl_ + 2) + 1) * block, nl_, planes,
                     global.data() + std::size_t(c) * nx_ * block, counts_.data(), starts_.data(),
                     planes, comm_);
    MPI_Type_free(&planes);
    return global;
  }

  // Sum of the populations over this rank's interior non-boundary cells,
  // summed over the ranks (total_mass() / total_scalar()).
  double sum_interior(const std::vector<double>& pops) const {
    const std::size_t cells = std::size_t(nl_ + 2) * plane(), q = pops.size() / cells;
    double sum = 0;
    for (std::size_t c = plane(); c < cells - plane(); ++c)
      if (!is_boundary(local_ids_[c]))
        for (std::size_t i = 0; i < q; ++i) sum += pops[c * q + i];
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, comm_);
    return sum;
  }

  // Ghost planes of population field `which` (-1 flow, s >= 0 scalar s) from
  // the neighbours: plane nl goes up to the next rank's ghost 0, plane 1 down
  // to the previous rank's ghost nl + 1.
  void exchange(int which) {
    const DeviceArray a = s_->device_populations(which);
    const Pops f(static_cast<Real*>(a.data),
                 Kokkos::LayoutStride(a.shape[0], a.strides[0], a.shape[1], a.strides[1],
                                      a.shape[2], a.strides[2], a.shape[3], a.strides[3]));
    exchange_x_halo<Exec>(f, nl_, halo_, comm_, lo_, hi_);
  }

  std::unique_ptr<Solver> s_;  // the single-device solver of this rank's slab + ghosts
  Config cfg_;                 // global
  MPI_Comm comm_ = MPI_COMM_NULL;
  int rank_ = 0, size_ = 1, lo_ = 0, hi_ = 0;
  int nx_ = 0, ny_ = 0, nz_ = 0, x0_ = 0, nl_ = 0;  // global grid, this rank's slab
  std::vector<int> starts_, counts_;                // slabs of all ranks
  std::vector<CellId> ids_, local_ids_;             // global geometry, local slab + ghosts
  long long fluid_cells_ = 0;
  bool source_[kMaxScalars] = {}, relaxed_[kMaxScalars] = {};  // source term / sponge on scalar s
  HaloBuffers<Exec, Real> halo_;
  double last_seconds_ = 0, last_mlups_ = 0;
};

template <class Exec, class Real>
std::unique_ptr<Solver> wrap(const Config& cfg, MPI_Comm comm, std::unique_ptr<Solver> local) {
  return std::make_unique<MpiSolver<Exec, Real>>(cfg, comm, std::move(local));
}

}  // namespace

std::unique_ptr<Solver> make_mpi_solver(const Config& cfg) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized)
    throw std::runtime_error("lattiflow: Config::mpi_comm is set but MPI is not initialized; "
                             "call MPI_Init() before make_solver()");
  const MPI_Comm comm = *static_cast<const MPI_Comm*>(cfg.mpi_comm);
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  Config local = cfg;
  local.mpi_comm = nullptr;
  if (size == 1) return make_solver(local);  // one rank: the plain solver
  // The HRR strain stencil reaches two cells next to walls; the slabs have one ghost plane.
  if (cfg.collision == Collision::HRR) not_ported("the HRR collision");
  if (cfg.nx < size)
    throw std::invalid_argument("lattiflow: nx = " + std::to_string(cfg.nx) +
                                " is smaller than the number of MPI ranks (" +
                                std::to_string(size) + "); every rank needs at least one x plane");
  local.nx = slab_size(cfg.nx, size, rank) + 2;  // + one ghost plane on each side
  std::unique_ptr<Solver> s = make_solver(local);
  const bool single = s->config().precision == Precision::Single;
  if (s->config().device == Device::GPU) {
#if LATTIFLOW_HAS_GPU
    using Gpu = Kokkos::DefaultExecutionSpace;
    return single ? wrap<Gpu, float>(cfg, comm, std::move(s))
                  : wrap<Gpu, double>(cfg, comm, std::move(s));
#endif
  }
  using Cpu = Kokkos::DefaultHostExecutionSpace;
  return single ? wrap<Cpu, float>(cfg, comm, std::move(s)) : wrap<Cpu, double>(cfg, comm, std::move(s));
}

}  // namespace lattiflow::detail
