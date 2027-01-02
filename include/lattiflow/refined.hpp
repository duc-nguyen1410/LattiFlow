// Block-structured refined lattice Boltzmann solver.
//
// The domain is a level-0 grid of nx x ny (x nz) cells, split into cubic
// blocks of B^dim cells (B = 16 by default, or 32 / 64: larger blocks have
// less halo overhead per cell but refine in coarser pieces, and the level-0
// grid must be a multiple of B). A block can be refined into 2^dim blocks of the next
// level (half the cell size); neighbouring blocks differ by at most one level
// (2:1 balance, enforced automatically). Each level advances with its own time
// step (local time stepping: a level-L cell is updated 2^L times per level-0
// step) and relaxation time tau_L = 2^L (tau_0 - 1/2) + 1/2, so the viscosity
// is the same everywhere in physical units. Velocities and densities are in
// the same lattice units on every level. Config::collision, trt_lambda,
// smagorinsky and hrr_sigma work as for Solver, on every level (TRT / MRT:
// Lambda is at most s (1/10 + 20 s), s = tau_L - 1/2, with the tau of the level,
// for stability at tau close to 1/2; LES: the filter width is the level's cell size).
//
// build() chooses the blocks. They stay during a run, unless set_adaptive_refinement() lets them
// follow the flow.
//
//   auto sim = lattiflow::make_refined_solver(cfg);           // cfg.nx, ny multiples of 16
//   auto wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
//   lattiflow::Refinement r;
//   r.boxes.push_back({{40, 40, 0}, {80, 80, 0}, 1});      // level-0 units
//   r.near.push_back({wall, 1});                           // refine around walls
//   sim->build(geometry, r);
//   sim->run(1000);                                        // level-0 steps
//   auto u = sim->velocity(1);                             // resampled at level 1
//
// Blocks exchange data through a one-cell halo. A neighbour on the same level
// is read in place; a halo cell facing another level is rebuilt from that
// level's moments (density, momentum, stress, rescaled non-equilibrium part),
// interpolated in space and, for the second fine sub-step, in time.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "lattiflow/lattiflow.hpp"

namespace lattiflow {

// Refine every block overlapping the box [lo, hi) (level-0 units) to `level`.
struct RefineBox {
  std::array<double, 3> lo{0.0, 0.0, 0.0};
  std::array<double, 3> hi{0.0, 0.0, 0.0};
  int level = 1;
};
// Refine every block that contains cells with boundary id `id` to `level`
// (an immersed body's id: every block within 4 cells of that level, plus half
// a level-0 cell, of the box around the body). `id` may also be that of a
// porous zone (add_porous): a zone is refined like a body.
struct RefineNear {
  CellId id = 1;
  int level = 1;
};
struct Refinement {
  std::vector<RefineBox> boxes;
  std::vector<RefineNear> near;
  // set_adaptive_refinement() and adaptive_start() come next: they make the blocks around the
  // immersed bodies, so build() does not ask yet that a body lies on one level.
  bool adaptive = false;
};

// Geometry: write the cell id (kFluid or a registered boundary id) of the n
// cells whose centres are (x[k], y[k], z[k]), in level-0 units: level-0 cell
// (i, j) spans [i, i+1) x [j, j+1). Called for every level, so curved shapes
// are resolved at the local cell size. z is 0 in 2D.
using GeometryFn = std::function<void(std::size_t n, const double* x, const double* y,
                                      const double* z, CellId* ids)>;
// Initial scalar field: write values[k] at the cell centres, as for GeometryFn.
using ScalarFn = std::function<void(std::size_t n, const double* x, const double* y,
                                    const double* z, double* values)>;
// A vector per cell centre: write u[3k], u[3k + 1], u[3k + 2] (inlet profiles).
using VectorFn = std::function<void(std::size_t n, const double* x, const double* y,
                                    const double* z, double* u)>;

// A field given per level-0 cell (shape[0] x shape[1] x shape[2] values, C
// order, as the arrays of Solver) as a function of position: the value of a
// cell at its centre, linear between the centres, constant beyond the
// outermost centres. level0_vector_field: dim components, component-major
// (dim, nx, ny, nz) like Solver::velocity().
ScalarFn level0_field(std::vector<double> values, std::array<int, 3> shape);
VectorFn level0_vector_field(const std::vector<double>& values, std::array<int, 3> shape, int dim);
// The same without interpolation: the value of the level-0 cell that holds the point.
ScalarFn level0_cells(std::vector<double> values, std::array<int, 3> shape);

// Source term of a scalar on a refined grid, as ScalarSource: rate and
// velocity are per level-0 time step. field: the per-cell part as a function
// of position (level-0 units, evaluated at the cell centres of every level),
// or empty.
struct RefinedScalarSource {
  double rate = 0.0;
  std::array<double, 3> velocity{0.0, 0.0, 0.0};
  ScalarFn field;
};

// Sponge layer on a refined grid, as Sponge, with functions of position in
// place of the per-cell arrays. rate: per level-0 time step, 0 <= rate < 2
// (empty = no sponge). velocity_field replaces `velocity`, scalar_fields[s]
// replaces scalars[s]; a scalar is relaxed if it has a field or a value that
// is not NaN.
struct RefinedSponge {
  ScalarFn rate;
  std::array<double, 3> velocity{0.0, 0.0, 0.0};
  VectorFn velocity_field;
  std::vector<double> scalars;
  std::vector<ScalarFn> scalar_fields;
  std::array<double, 3> directions{1.0, 1.0, 1.0};  // as in Sponge
  std::array<double, 3> rotation{0.0, 0.0, 0.0};    // as in Sponge
};

// One level on the bounding box of its blocks, in that level's cells: lower
// corner and size, and per cell (C order, x slowest like the other fields)
// whether this level owns it (1) or the cell belongs to another level (0).
struct LevelBox {
  std::array<int, 3> lo{0, 0, 0};
  std::array<int, 3> n{0, 0, 0};
  std::vector<std::uint8_t> owned;
};

struct BlockInfo {
  int level;                   // refinement level (0 = coarsest)
  std::array<double, 3> lo;    // lower corner, level-0 units
  double size;                 // edge length, level-0 units (block_size / 2^level)
};

class RefinedSolver {
 public:
  static constexpr int kDefaultBlockSize = 16;
  virtual ~RefinedSolver() = default;

  // ---- description -------------------------------------------------------
  virtual const Config& config() const = 0;  // nx, ny, nz, tau: level 0
  virtual int dim() const = 0;
  virtual int block_size() const = 0;  // cells per block edge
  virtual std::string backend() const = 0;
  virtual int num_levels() const = 0;  // after build()
  virtual double tau(int level) const = 0;
  virtual std::vector<BlockInfo> blocks() const = 0;  // one per level for all left out around a vessel
  virtual long long num_cells() const = 0;        // cells of all levels
  virtual long long num_fluid_cells() const = 0;  // fluid cells of all levels
  virtual std::size_t memory_bytes() const = 0;

  // ---- setup ---------------------------------------------------------------
  // Boundary behaviours as for Solver; register them before build().
  virtual CellId add_boundary(const Boundary& boundary) = 0;
  virtual void update_boundary(CellId id, const Boundary& boundary) = 0;
  // Per-cell inlet velocity of the Velocity boundary `id`, as
  // Solver::set_boundary_profile: the function writes u[3k + a] (a = x, y, z)
  // at the cell centres (x[k], y[k], z[k]), level-0 units, and is evaluated
  // on every level (halo cells included). Before or after build().
  virtual void set_boundary_profile(CellId id, const VectorFn& u) = 0;
  // Porous zones as for Solver::add_porous (permeability in level-0 units).
  // A zone must not touch a refinement interface (build() reports it).
  virtual CellId add_porous(const PorousZone& zone) = 0;
  virtual void update_porous(CellId id, const PorousZone& zone) = 0;
  // A porous zone that no cell holds becomes a porous shape that moves, as Solver::move_porous
  // (values in level-0 units): a body on one level under the rules of an immersed body, with the
  // same calls (set_body_motion, body_position, ..., boundary_force).
  virtual void move_porous(CellId id, const PorousCoverage& cover, const GeometryOptions& options) {
    (void)id, (void)cover, (void)options;
    throw std::logic_error("lattiflow::RefinedSolver::move_porous: not available on this solver");
  }
  // Another coverage grid for a shape of move_porous() before its first step: the width of its
  // edge is one cell of the level that it lies on (body_level()), which build() decides.
  virtual void set_porous_coverage(CellId id, const PorousCoverage& cover) {
    (void)id, (void)cover;
    throw std::logic_error("lattiflow::RefinedSolver::set_porous_coverage: not available on this solver");
  }
  // Create the blocks, evaluate the geometry and start at rest (rho = 1).
  // geometry may be empty (all fluid).
  virtual void build(const GeometryFn& geometry, const Refinement& refinement) = 0;
  virtual void set_uniform(double rho, double ux, double uy, double uz = 0.0) = 0;
  // Solver::set_fields: equilibrium of per-cell fields, given as functions of
  // position evaluated at the cell centres of every level. Restarts the run
  // (time step 0). The second form takes the arrays of Solver on the level-0
  // grid: every cell of every level gets the value of the level-0 cell that
  // holds its centre (no interpolation, level0_cells).
  virtual void set_fields(const ScalarFn& rho, const VectorFn& u) = 0;
  void set_fields(const std::vector<double>& rho, const std::vector<double>& u);
  // Body force per unit volume in level-0 lattice units (scaled per level).
  virtual void set_body_force(double fx, double fy, double fz = 0.0) = 0;
  // Solver::set_body_force_field on every level, after build(): a steady force
  // per cell in level-0 lattice units (scaled per level), evaluated at the
  // cell centres of every level; an empty function removes it. The second form
  // takes the array of Solver on the level-0 grid, interpolated linearly in
  // finer cells like the arrays of set_sponge(). Not part of a checkpoint.
  virtual void set_body_force_field(const VectorFn& f) = 0;
  void set_body_force_field(const std::vector<double>& f);
  // Solver::set_body_force_formula, after build(): the formulas read the cell centre in level-0 cells
  // (0.5, 1.5, ... on level 0) and the time in level-0 steps, and give the force per level-0 step. Every
  // level evaluates them before each of its own steps, at its own time. New blocks of a grid that
  // changes get the force of their place and flow.
  virtual void set_body_force_formula(const std::vector<Formula>& force) = 0;

  // ---- full state ----------------------------------------------------------
  // Solver::populations() / set_populations() on the uniform grid of the finest
  // level, shape (NX, NY, NZ, q): each cell shows the populations of the cell
  // that owns it, as stored (post-collision, not rescaled between levels).
  // Setting gives every cell the mean over the grid cells it covers, so the
  // values read back are the values set. With one level this restores a state.
  // With more, the records of the level interfaces are not in the array: they
  // are derived from it, and the run continues close to, not exactly as, the
  // one it was read from (use save_checkpoint() for that, or set the records too).
  virtual std::vector<double> populations(int field = -1) const = 0;
  virtual void set_populations(const std::vector<double>& values, int field = -1) = 0;
  // The records of the level interfaces (docs/algorithms/level_coupling.md), the
  // part of the state between two steps that populations() does not hold: the
  // moments of the last step's pre-collision populations in the cells next to
  // another level. interface_cells(): the fluid cells of `level` that have one,
  // as (x, y, z) on the grid of that level. interface_records(): their values,
  // shape (cells, kMoments + scalars * (1 + dim)). Set them after every
  // set_populations(), which derives them anew.
  virtual std::vector<std::array<int, 3>> interface_cells(int level) const = 0;
  virtual std::vector<double> interface_records(int level) const = 0;
  virtual void set_interface_records(int level, const std::vector<double>& values) = 0;
  // Change the relaxation time / a scalar's diffusivity between runs: level-0
  // values, as in Config and add_scalar(); every level follows.
  virtual void set_tau(double tau) = 0;
  virtual void set_scalar_diffusivity(int s, double diffusivity) = 0;

  // ---- time stepping -----------------------------------------------------
  virtual void run(int steps) = 0;  // level-0 time steps
  virtual long long time_step() const = 0;

  // ---- checkpoint and restart (docs/algorithms/checkpoint.md) -------------
  // As Solver::save_checkpoint() / load_checkpoint(): everything that changes
  // in time (time step, populations of every level, the values the level
  // coupling keeps between steps, scalars, the force of the last step,
  // immersed bodies) in one binary file. To restart, build the solver as
  // before, up to and including build(), then call load_checkpoint() in
  // place of the initial condition. The file must fit the solver (lattice,
  // grid size, precision, block size, levels, blocks), or load_checkpoint()
  // throws std::runtime_error that names what differs.
  // check_checkpoint(): the error of save_checkpoint() for a setup whose state a
  // file cannot hold (a moving porous shape, ...), without writing one.
  virtual void check_checkpoint() const {}
  virtual void save_checkpoint(const std::string& path) const = 0;
  virtual void load_checkpoint(const std::string& path) = 0;

  // ---- results -------------------------------------------------------------
  // Fields resampled on the uniform grid of `level` (shape nx 2^level x
  // ny 2^level (x nz 2^level), C order like Solver): finer data is averaged
  // (over the fluid cells where there are any), coarser data repeated. Boundary cells report their boundary's values.
  virtual std::vector<double> density(int level) const = 0;
  virtual std::vector<double> velocity(int level) const = 0;  // (dim, ...)
  // Refinement level of the block covering each cell of that grid.
  virtual std::vector<int> level_map(int level) const = 0;
  // Raw data of one level on its bounding box (for output such as VTK):
  // field kDensity, kVelocity (dim components, component-major), kCellId, or
  // kScalar + s. Cells the level does not own hold 0.
  static constexpr int kCellId = -1, kDensity = 0, kVelocity = 1, kScalar = 2;
  virtual LevelBox level_box(int level) const = 0;
  virtual std::vector<double> level_values(int level, int field) const = 0;
  // Fluid mass in level-0 cell volumes.
  virtual double total_mass() const = 0;

  // ---- scalars and buoyancy (as in Solver) --------------------------------
  // Advection-diffusion on D2Q5 / D3Q7 carried by the flow on every level
  // (the diffusivity is in level-0 lattice units and is scaled per level like
  // the viscosity). Boundaries act through Boundary::scalar_bc / scalar_value.
  // May be called before or after build(); initial value 0.
  virtual int add_scalar(double diffusivity) = 0;
  // The same with a choice of scheme (ScalarScheme in lattiflow.hpp). A finite-volume
  // scalar is advanced once every few flow steps of a level and keeps a
  // constant to round-off across the levels, the schemes with limited face values the
  // bounds of the scalar too; it needs a diffusivity
  // <= 1 / (4 dim 2^L), L the finest level, and has no populations. run()
  // refuses it with immersed (IBM) bodies and porous zones
  // (docs/algorithms/weno_scalar.md, "Refined grids").
  // turbulent_prandtl: eddy diffusivity, as Solver::add_scalar; the filter width of the eddy
  // viscosity is the cell size of each level.
  // finer: 2 or 4, cells of its own for the scalar, as Solver::add_scalar.
  virtual int add_scalar(double diffusivity, ScalarScheme scheme, double turbulent_prandtl = 0.0, int finer = 1) = 0;
  virtual int scalar_finer(int s) const = 0;
  // The values of such a scalar on the uniform grid of its cells at `level`: finer times as many along each axis.
  virtual std::vector<double> finer_scalar(int level, int s) const = 0;
  // Limits for its values, as Solver::set_scalar_bounds.
  virtual void set_scalar_bounds(int s, double lower, double upper) = 0;
  virtual int num_scalars() const = 0;
  virtual double scalar_diffusivity(int s = 0) const = 0;
  virtual void set_scalar_uniform(double value, int s = 0) = 0;  // after build()
  virtual void set_scalar(const ScalarFn& values, int s = 0) = 0;  // after build()
  // Ice that melts and freezes, as Solver::add_ice, after build(). share: of ice at the
  // cell centres. Its surface must stay on the finest level: run() throws where it does not.
  virtual void add_ice(const Ice& ice, const ScalarFn& share) = 0;
  virtual std::vector<double> liquid_fraction(int level) const = 0;
  virtual double ice_needles() const { return 0.0; }  // as Solver::ice_needles
  // Flat ice at the boundary `wall`, as Solver::add_ice with a wall, after build().
  virtual void add_ice(const Ice& ice, CellId wall) = 0;
  // As Solver::melting_rate, in the cells of the uniform grid of `level`, the finest or finer.
  virtual std::vector<double> melting_rate(CellId wall, int level) = 0;
  // Scalar s resampled on the uniform grid of `level`, like density().
  virtual std::vector<double> scalar(int level, int s = 0) const = 0;
  virtual double total_scalar(int s = 0) const = 0;  // level-0 cell volumes (finite volumes: of rho C)
  // Boussinesq force F = -g sum_s beta_s (C_s - C0_s), as Solver::set_buoyancy.
  virtual void set_gravity(double gx, double gy, double gz = 0.0) = 0;
  virtual void set_buoyancy(int s, double expansion, double reference = 0.0) = 0;
  // Solver::set_buoyancy_field, after build(): b (3 values per point) as a function of position; an
  // empty function removes it.
  virtual void set_buoyancy_field(int s, const VectorFn& b, double reference = 0.0) = 0;

  // ---- scalar source terms and sponge layers (as in Solver) ----------------
  // Solver::set_scalar_source and Solver::set_sponge on every level, after
  // build(). Rates are per level-0 time step; level L, whose time step is
  // 2^-L of that, uses rate 2^-L per step of its own, like the body force.
  // A layer or a source region may cross a level interface. The functions are
  // evaluated at the cell centres of every level. Not part of a checkpoint:
  // set them again before load_checkpoint(). A sponge cannot be combined with
  // immersed (IBM) bodies yet: run() throws.
  virtual void set_scalar_source(int s, const RefinedScalarSource& source) = 0;
  virtual void set_scalar_source_rate(int s, double rate) = 0;  // as Solver::set_scalar_source_rate
  virtual void set_sponge(const RefinedSponge& sponge) = 0;
  // Solver::set_rotation_profile on every level, after build(): a Coriolis parameter that
  // differs from plane to plane of the z axis, F = -rho Omega(z) x u, with or without a sponge
  // of the same rate in every direction. f gives the three components per level-0 time step
  // (a level-L step uses 2^-L of them) and is evaluated at the cell centres of every level; an
  // empty function removes it. 3D only. Not with immersed (IBM) bodies, porous zones or two
  // fluids: run() throws. Not part of a checkpoint.
  virtual void set_rotation_profile(const VectorFn& f) = 0;
  // The same with the arrays of Solver, given on the level-0 grid (nx, ny, nz):
  // a level-0 cell gets its value; a finer cell the value interpolated
  // linearly between the level-0 cell centres (constant beyond the outermost
  // centres).
  void set_scalar_source(int s, const ScalarSource& source);
  // Solver::set_scalar_source_formula, after build(); position and time as in set_body_force_formula().
  virtual void set_scalar_source_formula(int s, const Formula& source) = 0;
  // Solver::set_reaction, after build(); position as in set_body_force_formula().
  virtual void set_reaction(int s, const Formula& reaction) = 0;
  virtual double reaction_speed() const = 0;  // Solver::reaction_speed, per time step of level 0
  // Solver::set_viscosity, after build(): the viscosity and the limits in units of level 0, position as in
  // set_body_force_formula(). viscosity_field: on the uniform grid of `level`.
  virtual void set_viscosity(const Formula& nu, double lowest, double highest) = 0;
  virtual std::vector<double> viscosity_field(int level) const = 0;
  virtual long long viscosity_limited() const = 0;
  void set_sponge(const Sponge& sponge);

  // Solver::set_brinkman: the drag -alpha rho u, alpha >= 0 per level-0 time
  // step (level L uses 2^-L alpha per step of its own), as a function of
  // position or as an array on the level-0 grid (finer cells interpolate it
  // linearly, as set_sponge). It may cross a level interface and works with
  // every collision model and with scalars; not with a sponge, porous zones or
  // immersed (IBM) bodies. Not part of a checkpoint. All zeros: removed.
  virtual void set_brinkman(const ScalarFn& alpha) = 0;
  void set_brinkman(const std::vector<double>& alpha);
  virtual std::vector<double> brinkman(int level) const = 0;  // zeros if never set

  // ---- two fluids (phase field, docs/algorithms/refined_phase.md) ----------
  // Solver::add_phase_field() with the width W in cells of the finest level (3 to 5) and the other
  // parameters in level-0 lattice units. The interface must lie inside the finest level, some cells
  // away from its edge: every block of a coarser level holds one fluid, so phi is 0 or 1 there.
  // run() keeps the volume of each fluid: every 8 steps it gives what went through the edge of the
  // finest level back at the interface. A second call sets new parameters and keeps the state.
  // run() refuses what Solver refuses with two fluids.
  virtual void add_phase_field(const PhaseField& p) = 0;
  virtual bool has_phase_field() const = 0;
  // Start at rest with phi (0 light, 1 heavy) and the pressure given at the cell centres of every
  // level (an empty function: 0), after build(). std::invalid_argument if a block of a coarser
  // level holds both fluids (phi more than 0.01 away from 0 or 1).
  virtual void set_phase(const ScalarFn& phi, const ScalarFn& pressure = {}) = 0;
  // phi and the pressure (without a phase field rho / 3), resampled like density().
  virtual std::vector<double> phase(int level) const = 0;
  virtual std::vector<double> pressure(int level) const = 0;

  // ---- zero-copy views, one level at a time (for CuPy / PyTorch) ----------
  // device_populations(level, field): the stored populations of every block
  // of `level`, flow (field -1) or scalar `field`, halo cells included:
  // shape (nblocks, B+2, B+2[, B+2], q), padded cell (x, y, z) = interior
  // cell (x-1, y-1, z-1), blocks in the order of blocks() for that level.
  // Valid until the next run() / set_*() call (the buffers swap); read only
  // (halo cells are refilled from other levels every step).
  virtual DeviceArray device_populations(int level, int field = -1) = 0;
  // density / velocity / scalar of the interior cells of every block of
  // `level`, computed on the device into a buffer the solver owns (one per
  // quantity and level), float64: shapes (nblocks, B, B[, B]) and
  // (dim, nblocks, B, B[, B]), strided. Equal to density() etc. at the cells
  // that level owns. Each call recomputes the buffer.
  virtual DeviceArray device_density(int level) = 0;
  virtual DeviceArray device_velocity(int level) = 0;
  virtual DeviceArray device_scalar(int level, int s = 0) = 0;

  // ---- point probes ---------------------------------------------------------
  // cells: (x, y, z) indices on the uniform grid of `level` (z = 0 in 2D).
  // Each value comes from the cell of the finest level that contains the
  // cell's centre, the one that owns it: equal to density(level) etc. where
  // `level` is that level or finer (always with the finest level). Per cell
  //   rho, u_0 .. u_{dim-1}, C_0 .. C_{num_scalars-1}.
  virtual std::vector<double> probe(const std::vector<std::array<int, 3>>& cells,
                                    int level) const = 0;
  // run(steps), recording probe(cells, level) after every `every` steps on the
  // device: (steps / every) x n x (1 + dim + num_scalars) values.
  virtual std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                         int level, int every = 1) = 0;

  // ---- bodies ---------------------------------------------------------------
  // Add a body (2D: polygon, 3D: triangle mesh; placement in level-0 units),
  // as Solver::add_geometry. Auto: Interpolated for a body at rest, IBM for a
  // moving one. Staircase is refused: a staircase body goes in the geometry
  // of build().
  // Interpolated: the cells of every level inside the body become a new wall
  // id, over what the geometry gives there, with the fractions q of the links
  // measured on the shape in cells of their level. Add the body before
  // build() (std::invalid_argument afterwards). It must lie inside one level,
  // its surface at least 2 cells of that level away from the others; build()
  // throws std::runtime_error with the place otherwise. Refine around it with
  // Refinement::near {id, level} or a RefineBox.
  // IBM: the cells stay fluid and the surface acts through markers. The
  // body runs on the finest level that holds its centre, with markers at
  // that level's resolution, and is forced and moved at every step of that
  // level. Every cell within 3 cells (of that level) of the body's box must
  // be on that level: add the body before build() and refine around it with
  // Refinement::near {id, level} (or a RefineBox covering the path of a
  // moving body); otherwise add_geometry() / run() throw. With
  // set_adaptive_refinement() neither is needed: build() with
  // Refinement::adaptive, and adaptive_start() makes the blocks of the body's
  // level around it, which then go with the body. No cell is marked
  // with its id. options.spring mounts an IBM body on springs, as on Solver:
  // mass, stiffness and initial velocity in level-0 units; the equation of
  // motion is advanced with the step of the body's level.
  // Returns the body's id.
  virtual CellId add_geometry(const Mesh& mesh, const GeometryOptions& options = {}) = 0;
  virtual CellId add_geometry(const Polygon& polygon, const GeometryOptions& options = {}) = 0;
  // As Solver::mark_opening (level-0 units), before build(), which marks the cells of every level.
  virtual void mark_opening(CellId id, const Opening& opening) = 0;
  // Everything below is in level-0 lattice units: positions in level-0
  // cells, velocities in lattice units (the same number on every level),
  // angular velocity per level-0 step, force and torque per level-0 step
  // (2D: per unit length of one level-0 cell).
  // Force (fx, fy, fz) and torque (tx, ty, tz) about `centre` on body `id`:
  // minus the marker forces plus the inertia of the enclosed fluid, as
  // Solver::boundary_force, averaged over the 2^L steps of the body's level
  // in the last level-0 step.
  // `id` may also be a boundary id of the build() geometry (a channel wall,
  // a staircase body) or a body with an interpolated wall: the force and
  // torque by momentum exchange over the links between fluid cells and cells
  // of that id, as Solver::boundary_force, summed over every level (each link
  // on the level of its fluid cell) from the populations at the end of the last level-0 step. Not correct on slip
  // walls, as for Solver. The id of a porous zone (add_porous()): the drag that
  // the medium takes from the fluid and the pressure on its solid part at the end of the last level-0 step, as
  // Solver::boundary_force, summed over the cells of the zone on every level
  // with their volume. Any other id: std::invalid_argument.
  virtual std::array<double, 6> boundary_force(CellId id,
                                               std::array<double, 3> centre = {0.0, 0.0, 0.0}) const = 0;
  // As Solver::boundary_flow, summed over every level: mass per level-0 step in level-0 units.
  virtual double boundary_flow(CellId id) const = 0;
  // As Solver::scalar_flux, summed over every level: per level-0 step, value times level-0 cells.
  virtual double scalar_flux(CellId id, int s) = 0;
  virtual void set_body_motion(CellId id, std::array<double, 3> velocity,
                               std::array<double, 3> angular_velocity = {0.0, 0.0, 0.0}) = 0;
  virtual std::array<double, 3> body_position(CellId id) const = 0;
  // Solver::add_particles, after build(), in level-0 cells. A tracer on level L moves in 2^L parts per
  // level-0 step. The blocks may change (set_adaptive_refinement).
  virtual int add_particles(const std::vector<double>& start, double diameter = 0.0, double density = 0.0) = 0;
  virtual std::array<double, 2> particle_limits(int id) const = 0;
  virtual std::vector<double> particle_positions(int id) const = 0;
  virtual std::array<double, 3> body_displacement(CellId id) const = 0;
  virtual std::array<double, 3> body_velocity(CellId id) const = 0;
  // As Solver::body_history(): one record per level-0 step of a spring-mounted
  // body, in level-0 units: displacement and velocity at the end of the step,
  // force averaged over the 2^L steps of the body's level in it (the value of
  // boundary_force() after that step).
  virtual std::vector<BodyRecord> body_history(CellId id, bool clear = false) = 0;
  // Level the body runs on (-1 before build()).
  virtual int body_level(CellId id) const = 0;

  // ---- post-processing (as in Solver; docs/algorithms/refined_output.md) ----
  // Solver::derived(), reduce() and nusselt() on the uniform grid of `level`
  // (nx 2^level x ny 2^level (x nz 2^level) cells), with the same quantities,
  // operations and kernels, in level-0 lattice units. The fields they act on
  // are resampled on that grid first:
  //   - where the grid is finer than `level`, a cell is the mean of the fluid
  //     cells it covers (a boundary cell if it covers no fluid cell);
  //   - where it is coarser, a cell takes the value of the coarse cell plus
  //     its slope times the offset of the centres (central differences of the
  //     coarse values; one-sided next to a boundary cell), which keeps the
  //     mean of the coarse cell; boundary cells are repeated.
  // So a derivative is second order in the local cell size inside each level.
  // In the cells next to a level interface the two sides of the difference have
  // different errors: it is first order there, with the small coefficient
  // H/32 times the second derivative (H: cell size of the coarser side).
  // dx (PostOptions, ReduceOptions) is the size of a level-0 cell; the box
  // lo / hi and `index` of ReduceOptions count cells of the level's grid, and
  // a field given as an array has the shape of that grid (host memory).
  // max / min act on these resampled values. Not available: strain_rate /
  // dissipation with method "moments".
  virtual FieldData derived(const std::string& quantity, int level, const FieldRef& field = {},
                            const PostOptions& options = {}) const = 0;
  virtual std::vector<double> reduce(const std::string& op, int level, const FieldRef& field,
                                     const ReduceOptions& options = {}) const = 0;
  // Nusselt::height in level-0 cells.
  virtual Nusselt nusselt(int level, int s = 0, int axis = -1,
                          double delta = std::numeric_limits<double>::quiet_NaN(),
                          double height = -1.0) const = 0;
  virtual std::array<double, 3> gravity() const = 0;
  virtual std::array<double, 2> buoyancy(int s) const = 0;  // expansion, reference

  // ---- time averages (as in Solver) ------------------------------------------
  // Running sums on every level, on the device, after every `every` level-0
  // steps of run() / run_probes(). fields: "velocity", "density", "pressure",
  // "scalar:<s>" (a derived quantity cannot be averaged here: take it of an
  // average, e.g. derived("vorticity", level, "avg:velocity")). Read with
  // derived("time_average" / "time_rms", level, name), "reynolds_stress" and
  // time_covariance(). Not part of a checkpoint (unlike Solver's).
  virtual void start_averaging(const std::vector<std::string>& fields, int every = 1,
                               bool products = true) = 0;
  virtual void stop_averaging() = 0;
  virtual void reset_averaging() = 0;
  virtual long long averaging_samples() const = 0;
  virtual FieldData time_covariance(const std::string& a, const std::string& b,
                                    int level) const = 0;

  // ---- performance of the last run() call --------------------------------
  virtual double last_run_seconds() const = 0;
  // Million cell updates per second; a level-L cell counts 2^L updates per step.
  virtual double last_mlups() const = 0;

  // ---- blocks that change during a run (docs/algorithms/refined_follow.md) -----------------
  // New blocks between two run() calls: those that build() would create for `refinement`,
  // with the state of the flow moved to them. For velocity and pressure, also under a uniform
  // body force (set_body_force) or one per cell (set_body_force_field), with a sponge layer
  // (set_sponge) or a Brinkman field (set_brinkman), and for scalars of every scheme (add_scalar)
  // with buoyancy and source terms, and with porous zones, whose blocks must stay (hold them with
  // Refinement::near or a box; std::runtime_error names a zone whose blocks would change); with walls,
  // inlets, outlets and bodies at rest (std::logic_error names what else is in the way), at
  // least one step after the start and after the last rebuild. The blocks at a body stay, and
  // those at a wall that does not lie on the faces of level-0 cells (std::runtime_error).
  // Nothing happens if the blocks are the same, unless `always` is set (tests, timings).
  struct RebuildReport {
    bool changed = false;    // the blocks are others than before
    bool grown = false;      // more memory was needed
    int kept = 0, made = 0;  // blocks that were there before, blocks made from others
    // Seconds on the host for the new blocks, their tables, the arrays; then for all on the device.
    double leaves = 0, tables = 0, arrays = 0, transfer = 0;
  };
  virtual RebuildReport rebuild(const Refinement& refinement, bool always = false) = 0;

  // Adaptive refinement, the levels follow the flow: after every `every` level-0 steps of run(),
  // level m is put where the velocity changes by more than `vorticity` * `velocity` across a cell
  // of level m - 1 (the size of the curl of u times the cell size), up to max_level, and where a scalar
  // s of `scalars` {s, limit} changes by more than its limit across such a cell. The blocks
  // that are there at the first call stay or become finer; those that overlap a box of `keep` (its
  // level is not used) stay as they are. For what rebuild() can do, and with immersed bodies, also
  // moving ones. Give `keep` the cells at an outlet PressureExtrapolated, Outflow or
  // ZeroGradient: a change of the level there sends sound through the whole flow.
  // `near` holds the shapes, each with its level {id, level}: the blocks around a shape are on
  // exactly that level all the time and no finer ones come there (level -1: max_level, or the
  // finer level that the blocks at the shape have at the first call).
  //   a shape at rest, cells with the id of a wall or of a porous zone: give build() the same
  //   Refinement::near, so that its blocks are there; a wrong level is a std::invalid_argument.
  //   an immersed body (without an entry: as with level -1): adaptive_start() makes the blocks
  //   around it and puts it on its level; later they go with the body and become coarse again
  //   behind it. If the body would leave them before the next look, the look comes earlier.
  // With two fluids (add_phase_field, before set_adaptive_refinement()) the finest level, max_level,
  // lies around the interface instead: 12 of its cells beyond those with 0.01 < phi < 0.99, and the
  // way of the flow until the next look. set_phase() makes the first blocks; leave vorticity and
  // velocity at 0.
  struct AdaptiveRefinement {
    double vorticity = 0.0, velocity = 0.0;
    int every = 0;
    int max_level = 1;
    std::vector<RefineBox> keep = {};
    std::vector<RefineNear> near = {};
    std::vector<std::pair<int, double>> scalars = {};
  };
  virtual void set_adaptive_refinement(const AdaptiveRefinement& rule) = 0;
  // Before the first step: blocks for the flow set at the start and around the immersed bodies,
  // which are put on their levels. True if they changed; then the values of the flow must be set
  // again (they are at rest now), and the call repeated.
  virtual bool adaptive_start() = 0;
  // How often the blocks were checked and changed, and the seconds for finding the places and, as
  // in RebuildReport, for the change.
  struct AdaptiveReport {
    long long checks = 0, changes = 0;
    double find = 0, leaves = 0, tables = 0, arrays = 0, transfer = 0;
    double light = 0;  // two fluids: light fluid given back at the interface so far (level-0 cells)
  };
  virtual AdaptiveReport adaptive_report() const = 0;
};

// Create a refined solver with blocks of block_size^dim cells (16, 32 or 64)
// for D2Q9, D3Q19 or D3Q27. nx, ny (and nz in 3D) must be multiples of
// block_size. 32 and 64 need a build that has them (refined_block_sizes()).
std::unique_ptr<RefinedSolver> make_refined_solver(
    const Config& config, int block_size = RefinedSolver::kDefaultBlockSize);

// The block sizes in this build, ascending (CMake option LATTIFLOW_BLOCK_SIZES, default 16):
// make_refined_solver() throws std::runtime_error for 32 or 64 if it is not one of them.
std::vector<int> refined_block_sizes();

// False if this build was configured with -DLATTIFLOW_REFINED_3D=OFF: then
// make_refined_solver() throws std::runtime_error for D3Q19 and D3Q27.
bool refined_3d_available();

}  // namespace lattiflow
