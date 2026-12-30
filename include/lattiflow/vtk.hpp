// VTK output for ParaView / VisIt.
//
// Writes the solver state as VTK XML ImageData (.vti, binary) and keeps a
// ParaView collection file (.pvd) for time series:
//
//   lattiflow::VtkSeries out("results/cavity");          // results/cavity.pvd
//   for (int i = 0; i < 100; ++i) {
//     sim->run(500);
//     out.write(*sim);                               // results/cavity_000500.vti, ...
//   }
//
// Open the .pvd in ParaView to get the whole series with its time axis.
// Lattice nodes are VTK points (point data), so ParaView interpolates
// smoothly between them. Fields: density, velocity (always 3 components, z = 0
// in 2D), pressure (optional, c_s^2 (rho - 1); with two fluids the values of
// Solver::pressure()), cell_id (geometry ids),
// scalars added with Solver::add_scalar ("scalar" if there is one, else
// "scalar0", "scalar1", ...).
//
// A RefinedSolver is written as a multiblock file (.vtm) plus one ImageData
// file per level (in a directory next to it, named like the .vtm). Each level
// file covers the bounding box of that level's blocks with *cell* data; cells
// that belong to another level are marked vtkGhostType = 32 (hidden), so
// ParaView shows every region at its own resolution. Extra cell array:
// "level". Spacing on level L is spacing / 2^L.
#pragma once

#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"

namespace lattiflow {

// How an array of the file follows from a field in lattice units: factor * field + offset.
struct VtkUnit {
  std::string field;  // for a name of `extra` that is a label: the Solver::derived name of its field
  double factor = 1.0, offset = 0.0;
};

struct VtkOptions {
  bool density = true;
  bool velocity = true;
  bool pressure = false;  // c_s^2 (rho - 1) = (rho - 1) / 3, two fluids: pressure(); lattice units
  bool cell_id = true;    // geometry ids (0 = fluid)
  bool scalar = true;     // every scalar the solver carries (none: nothing written)
  bool single_precision = true;  // Float32 output (half the size of Float64)
  // Physical placement of the grid: point (x, y, z) sits at origin + spacing * (x, y, z).
  std::array<double, 3> spacing{1.0, 1.0, 1.0};
  std::array<double, 3> origin{0.0, 0.0, 0.0};
  // Derived fields written as well, by Solver::derived name: "vorticity",
  // "q_criterion", "liutex", "avg:velocity", "reynolds_stress", ... (":" is
  // written as "_"). With a RefinedSolver the file of every level holds them.
  std::vector<std::string> extra;
  // Array name -> its unit. An array that is not listed stays in lattice units.
  std::map<std::string, VtkUnit> units;
};

// Write one snapshot to `path` (".vti" is appended if missing). Missing parent
// directories are created. `time` is stored as the dataset's TimeValue
// (defaults to the solver's time step). Returns the path written.
std::string write_vtk(const Solver& solver, const std::string& path,
                      const VtkOptions& options = {}, double time = -1.0);
// Refined solver: `path` gets ".vtm"; the level files go to path-without-.vtm/.
std::string write_vtk(const RefinedSolver& solver, const std::string& path,
                      const VtkOptions& options = {}, double time = -1.0);

// A time series: prefix_<step>.vti (or .vtm) files plus prefix.pvd listing them.
class VtkSeries {
 public:
  // dt: physical time per lattice step, used for the time axis in ParaView.
  explicit VtkSeries(std::string prefix, VtkOptions options = {}, double dt = 1.0);

  // Write the current state and update the .pvd file. Returns the file written.
  std::string write(const Solver& solver);
  std::string write(const RefinedSolver& solver);

  const std::string& pvd_path() const { return pvd_path_; }
  std::size_t size() const { return entries_.size(); }

 private:
  std::string add(const std::string& file, double time);  // record in the .pvd
  std::string prefix_, pvd_path_;
  VtkOptions options_;
  double dt_;
  std::vector<std::pair<double, std::string>> entries_;  // (time, file name)
};

}  // namespace lattiflow
