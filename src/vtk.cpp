// VTK XML ImageData writer (binary, appended raw data). See lattiflow/vtk.hpp.
#include "lattiflow/vtk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace lattiflow {

namespace {

static_assert(std::endian::native == std::endian::little,
              "the VTK writer assumes a little-endian machine");

namespace fs = std::filesystem;

struct Array {
  std::string name;
  std::string type;  // "Float32", "Float64", "UInt8"
  int components;
  std::vector<char> bytes;  // VTK order: x fastest, components interleaved
};

// Reorder a C-ordered (x, y, z) host field into VTK's x-fastest order.
template <class Out, class In>
std::vector<char> to_vtk_order(const std::vector<In>& src, int components, int nx, int ny, int nz,
                               std::size_t cells, auto&& value) {
  std::vector<char> bytes(cells * components * sizeof(Out));
  Out* out = reinterpret_cast<Out*>(bytes.data());
  std::size_t p = 0;
  for (int z = 0; z < nz; ++z)
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x) {
        const std::size_t s = (std::size_t(x) * ny + y) * nz + z;
        for (int c = 0; c < components; ++c) out[p++] = static_cast<Out>(value(src, s, c));
      }
  return bytes;
}

// A derived field by name (derived(), shape (comps..., nx, ny, nz)): 2D vectors are
// padded to 3 components and 2 x 2 tensors to 3 x 3, as ParaView expects.
template <class Real>
Array derived_array(const std::string& name, const FieldData& d, int dim) {
  const std::size_t r = d.shape.size() - 3;
  const int nx = int(d.shape[r]), ny = int(d.shape[r + 1]), nz = int(d.shape[r + 2]);
  const std::size_t n = std::size_t(nx) * ny * nz;
  std::int64_t comps = 1;
  for (std::size_t k = 0; k < r; ++k) comps *= d.shape[k];
  const bool vec = d.shape.size() == 4 && comps == dim && dim == 2;
  const bool ten = d.shape.size() == 5 && comps == dim * dim && dim == 2;
  const int out = vec ? 3 : (ten ? 9 : int(comps));
  std::string label = name;
  std::replace(label.begin(), label.end(), ':', '_');
  return {label, sizeof(Real) == 4 ? "Float32" : "Float64", out,
          to_vtk_order<Real>(d.values, out, nx, ny, nz, n,
                             [n, vec, ten](const auto& v, std::size_t s, int c) {
                               int k = c;
                               if (vec && c > 1) return 0.0;
                               if (ten) {
                                 if (c / 3 > 1 || c % 3 > 1) return 0.0;
                                 k = (c / 3) * 2 + c % 3;
                               }
                               return v[std::size_t(k) * n + s];
                             })};
}

// The field that `name` of VtkOptions::extra stands for.
const std::string& source(const VtkOptions& opt, const std::string& name) {
  const auto u = opt.units.find(name);
  return u == opt.units.end() || u->second.field.empty() ? name : u->second.field;
}

// Convert the arrays that have a unit.
template <class Real>
std::vector<Array> with_units(std::vector<Array> arrays, const VtkOptions& opt) {
  for (const auto& [name, unit] : opt.units) {
    std::string label = name;
    std::replace(label.begin(), label.end(), ':', '_');
    for (Array& a : arrays)
      if (a.name == label) {
        Real* v = reinterpret_cast<Real*>(a.bytes.data());
        for (std::size_t k = 0; k < a.bytes.size() / sizeof(Real); ++k)
          v[k] = Real(unit.factor * double(v[k]) + unit.offset);
      }
  }
  return arrays;
}

template <class Real>
std::vector<Array> collect(const Solver& solver, const VtkOptions& opt) {
  const auto [nx, ny, nz] = solver.shape();
  const std::size_t n = std::size_t(solver.num_cells());
  const int dim = solver.dim();
  const std::string type = sizeof(Real) == 4 ? "Float32" : "Float64";
  std::vector<Array> arrays;

  if (opt.density || opt.pressure) {
    const std::vector<double> rho = solver.density();
    if (opt.density)
      arrays.push_back({"density", type, 1,
                        to_vtk_order<Real>(rho, 1, nx, ny, nz, n,
                                           [](const auto& v, std::size_t s, int) { return v[s]; })});
    if (opt.pressure && solver.has_phase_field())  // two fluids: not a matter of rho
      arrays.push_back(
          derived_array<Real>("pressure", solver.derived("value", std::string("pressure")), dim));
    else if (opt.pressure)
      arrays.push_back({"pressure", type, 1,
                        to_vtk_order<Real>(rho, 1, nx, ny, nz, n,
                                           [](const auto& v, std::size_t s, int) {
                                             return (v[s] - 1.0) / 3.0;
                                           })});
  }
  if (opt.velocity) {
    const std::vector<double> u = solver.velocity();  // (dim, nx, ny, nz)
    arrays.push_back({"velocity", type, 3,
                      to_vtk_order<Real>(u, 3, nx, ny, nz, n,
                                         [n, dim](const auto& v, std::size_t s, int c) {
                                           return c < dim ? v[std::size_t(c) * n + s] : 0.0;
                                         })});
  }
  // One scalar: "scalar"; several: "scalar0", "scalar1", ...
  const int ns = opt.scalar ? solver.num_scalars() : 0;
  for (int k = 0; k < ns; ++k) {
    const std::vector<double> c = solver.scalar(k);
    arrays.push_back({ns == 1 ? std::string("scalar") : "scalar" + std::to_string(k), type, 1,
                      to_vtk_order<Real>(c, 1, nx, ny, nz, n,
                                         [](const auto& v, std::size_t s, int) { return v[s]; })});
  }
  if (opt.cell_id) {
    const std::vector<CellId> ids = solver.geometry();
    arrays.push_back({"cell_id", "UInt8", 1,
                      to_vtk_order<std::uint8_t>(
                          ids, 1, nx, ny, nz, n,
                          [](const auto& v, std::size_t s, int) { return v[s]; })});
  }
  for (const std::string& name : opt.extra)
    arrays.push_back(derived_array<Real>(name, solver.derived("value", source(opt, name)), dim));
  return with_units<Real>(std::move(arrays), opt);
}

std::string with_extension(std::string path, const std::string& ext) {
  if (fs::path(path).extension() != ext) path += ext;
  return path;
}

void ensure_parent(const std::string& path) {
  const fs::path parent = fs::path(path).parent_path();
  if (!parent.empty()) fs::create_directories(parent);
}

// Write to a temporary name and rename, so a reader (e.g. ParaView watching
// the series) never sees a half-written file.
void write_atomically(const std::string& path, const std::string& header,
                      const std::vector<Array>& arrays, const std::string& footer) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("lattiflow::write_vtk: cannot open '" + tmp + "' for writing");
    f << header;
    for (const Array& a : arrays) {
      const std::uint64_t size = a.bytes.size();
      f.write(reinterpret_cast<const char*>(&size), sizeof size);
      f.write(a.bytes.data(), std::streamsize(a.bytes.size()));
    }
    f << footer;
    f.close();  // the last flush can fail too
    if (!f) {
      std::error_code ignored;
      fs::remove(tmp, ignored);
      throw std::runtime_error("lattiflow::write_vtk: error while writing '" + path + "' (disk full?)");
    }
  }
  fs::rename(tmp, path);
}

// Write one ImageData file. `extent` is the point extent (x0 x1 y0 y1 z0 z1);
// the arrays are point data, or cell data if `cells`.
void write_image(const std::string& path, const std::vector<Array>& arrays,
                 const std::array<int, 6>& extent, const std::array<double, 3>& origin,
                 const std::array<double, 3>& spacing, double time, long long step, bool cells) {
  std::ostringstream h;
  h.imbue(std::locale::classic());
  h.precision(17);
  std::ostringstream ext;
  ext.imbue(std::locale::classic());
  for (int k = 0; k < 6; ++k) ext << (k ? " " : "") << extent[k];
  const char* kind = cells ? "CellData" : "PointData";
  h << "<?xml version=\"1.0\"?>\n"
    << "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" "
       "header_type=\"UInt64\">\n"
    << "  <ImageData WholeExtent=\"" << ext.str() << "\" Origin=\"" << origin[0] << ' '
    << origin[1] << ' ' << origin[2] << "\" Spacing=\"" << spacing[0] << ' ' << spacing[1] << ' '
    << spacing[2] << "\" Direction=\"1 0 0 0 1 0 0 0 1\">\n"
    << "    <FieldData>\n"
    << "      <DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" "
       "format=\"ascii\">"
    << time << "</DataArray>\n"
    << "      <DataArray type=\"Int64\" Name=\"time_step\" NumberOfTuples=\"1\" "
       "format=\"ascii\">"
    << step << "</DataArray>\n"
    << "    </FieldData>\n"
    << "    <Piece Extent=\"" << ext.str() << "\">\n"
    << "      <" << kind;
  for (const Array& a : arrays)
    if (a.name == "density") h << " Scalars=\"density\"";
  for (const Array& a : arrays)
    if (a.name == "velocity") h << " Vectors=\"velocity\"";
  h << ">\n";
  std::uint64_t offset = 0;
  for (const Array& a : arrays) {
    h << "        <DataArray type=\"" << a.type << "\" Name=\"" << a.name
      << "\" NumberOfComponents=\"" << a.components << "\" format=\"appended\" offset=\""
      << offset << "\"/>\n";
    offset += sizeof(std::uint64_t) + a.bytes.size();
  }
  h << "      </" << kind << ">\n"
    << (cells ? "      <PointData/>\n" : "      <CellData/>\n")
    << "    </Piece>\n"
    << "  </ImageData>\n"
    << "  <AppendedData encoding=\"raw\">\n_";
  write_atomically(path, h.str(), arrays, "\n  </AppendedData>\n</VTKFile>\n");
}

// The cells of `box` of a field on the uniform grid of its level; 0 in the cells
// that another level owns, as level_values().
FieldData cut(const FieldData& d, const LevelBox& box) {
  const std::size_t r = d.shape.size() - 3;
  const std::int64_t ny = d.shape[r + 1], nz = d.shape[r + 2], n = d.shape[r] * ny * nz;
  FieldData out;
  out.shape = d.shape;
  for (int a = 0; a < 3; ++a) out.shape[r + a] = box.n[a];
  for (std::int64_t first = 0; first < std::int64_t(d.values.size()); first += n) {
    std::size_t s = 0;
    for (int x = 0; x < box.n[0]; ++x)
      for (int y = 0; y < box.n[1]; ++y)
        for (int z = 0; z < box.n[2]; ++z, ++s)
          out.values.push_back(
              box.owned[s] ? d.values[std::size_t(
                                 first + ((box.lo[0] + x) * ny + box.lo[1] + y) * nz + box.lo[2] + z)]
                           : 0.0);
  }
  return out;
}

// Cell data of one level of a refined solver on its bounding box. Cells owned
// by another level carry vtkGhostType = 32 (HIDDENCELL), so ParaView shows
// each region at its own resolution.
template <class Real>
std::vector<Array> collect_level(const RefinedSolver& solver, int L, const LevelBox& box,
                                 const VtkOptions& opt) {
  const int nx = box.n[0], ny = box.n[1], nz = box.n[2];
  const std::size_t n = box.owned.size();
  const int dim = solver.dim();
  const std::string type = sizeof(Real) == 4 ? "Float32" : "Float64";
  const auto scalar_field = [&](const std::vector<double>& v) {
    return to_vtk_order<Real>(v, 1, nx, ny, nz, n,
                              [](const auto& a, std::size_t s, int) { return a[s]; });
  };
  std::vector<Array> arrays;
  if (opt.density || opt.pressure) {
    const std::vector<double> rho = solver.level_values(L, RefinedSolver::kDensity);
    if (opt.density) arrays.push_back({"density", type, 1, scalar_field(rho)});
    if (opt.pressure && solver.has_phase_field())
      arrays.push_back(derived_array<Real>(
          "pressure", cut(solver.derived("value", L, std::string("pressure")), box), dim));
    else if (opt.pressure)
      arrays.push_back({"pressure", type, 1,
                        to_vtk_order<Real>(rho, 1, nx, ny, nz, n,
                                           [&](const auto& v, std::size_t s, int) {
                                             return box.owned[s] ? (v[s] - 1.0) / 3.0 : 0.0;
                                           })});
  }
  if (opt.velocity) {
    const std::vector<double> u = solver.level_values(L, RefinedSolver::kVelocity);
    arrays.push_back({"velocity", type, 3,
                      to_vtk_order<Real>(u, 3, nx, ny, nz, n,
                                         [n, dim](const auto& v, std::size_t s, int c) {
                                           return c < dim ? v[std::size_t(c) * n + s] : 0.0;
                                         })});
  }
  const int ns = opt.scalar ? solver.num_scalars() : 0;
  for (int k = 0; k < ns; ++k)
    arrays.push_back({ns == 1 ? std::string("scalar") : "scalar" + std::to_string(k), type, 1,
                      scalar_field(solver.level_values(L, RefinedSolver::kScalar + k))});
  if (opt.cell_id)
    arrays.push_back({"cell_id", "UInt8", 1,
                      to_vtk_order<std::uint8_t>(
                          solver.level_values(L, RefinedSolver::kCellId), 1, nx, ny, nz, n,
                          [](const auto& v, std::size_t s, int) { return v[s]; })});
  for (const std::string& name : opt.extra)
    arrays.push_back(
        derived_array<Real>(name, cut(solver.derived("value", L, source(opt, name)), box), dim));
  arrays.push_back({"level", "UInt8", 1,
                    to_vtk_order<std::uint8_t>(box.owned, 1, nx, ny, nz, n,
                                               [L](const auto&, std::size_t, int) { return L; })});
  arrays.push_back({"vtkGhostType", "UInt8", 1,
                    to_vtk_order<std::uint8_t>(box.owned, 1, nx, ny, nz, n,
                                               [](const auto& v, std::size_t s, int) {
                                                 return v[s] ? 0 : 32;  // HIDDENCELL
                                               })});
  return with_units<Real>(std::move(arrays), opt);
}

// Rank 0 writes; an error there is an error on every rank, so that none waits for
// the others at the next exchange.
template <class Write>
void on_rank_0(const Solver& solver, const Write& write) {
  std::exception_ptr error;
  if (solver.mpi_rank() == 0) try {
      write();
    } catch (...) {
      error = std::current_exception();
    }
  const bool ok = solver.mpi_all_ok(!error);
  if (error) std::rethrow_exception(error);
  if (!ok)
    throw std::runtime_error("lattiflow::write_vtk: failed on rank 0 (see its message)");
}

}  // namespace

std::string write_vtk(const Solver& solver, const std::string& path_in, const VtkOptions& opt,
                      double time) {
  const std::string path = with_extension(path_in, ".vti");
  if (time < 0) time = double(solver.time_step());
  // With MPI every rank gathers the global fields (collective); rank 0 writes.
  const std::vector<Array> arrays =
      opt.single_precision ? collect<float>(solver, opt) : collect<double>(solver, opt);
  on_rank_0(solver, [&] {
    ensure_parent(path);
    const std::array<int, 3> n = solver.shape();
    write_image(path, arrays, {0, n[0] - 1, 0, n[1] - 1, 0, n[2] - 1}, opt.origin, opt.spacing,
                time, solver.time_step(), false);
  });
  return path;
}

std::string write_vtk(const RefinedSolver& solver, const std::string& path_in,
                      const VtkOptions& opt, double time) {
  const std::string path = with_extension(path_in, ".vtm");
  ensure_parent(path);
  if (time < 0) time = double(solver.time_step());
  // Level files next to the .vtm, in a directory named after it.
  const fs::path stem = fs::path(path).replace_extension();
  fs::create_directories(stem);
  std::ostringstream m;
  m.imbue(std::locale::classic());
  m << "<?xml version=\"1.0\"?>\n"
    << "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" byte_order=\"LittleEndian\" "
       "header_type=\"UInt64\">\n"
    << "  <vtkMultiBlockDataSet>\n";
  for (int L = 0; L < solver.num_levels(); ++L) {
    const LevelBox box = solver.level_box(L);
    if (box.owned.empty()) continue;  // no block of this level
    const std::vector<Array> arrays = opt.single_precision
                                          ? collect_level<float>(solver, L, box, opt)
                                          : collect_level<double>(solver, L, box, opt);
    const double h = std::ldexp(1.0, -L);
    const std::array<double, 3> spacing = {opt.spacing[0] * h, opt.spacing[1] * h,
                                           opt.spacing[2] * h};
    const std::array<int, 6> extent = {box.lo[0], box.lo[0] + box.n[0], box.lo[1],
                                       box.lo[1] + box.n[1], box.lo[2],
                                       solver.dim() == 3 ? box.lo[2] + box.n[2] : 0};
    const std::string name = "level_" + std::to_string(L) + ".vti";
    write_image((stem / name).string(), arrays, extent, opt.origin, spacing, time,
                solver.time_step(), true);
    m << "    <DataSet index=\"" << L << "\" name=\"level " << L << "\" file=\""
      << (stem.filename() / name).generic_string() << "\"/>\n";
  }
  m << "  </vtkMultiBlockDataSet>\n</VTKFile>\n";
  write_atomically(path, m.str(), {}, "");
  return path;
}

VtkSeries::VtkSeries(std::string prefix, VtkOptions options, double dt)
    : prefix_(std::move(prefix)), options_(options), dt_(dt) {
  if (fs::path(prefix_).extension() == ".pvd") prefix_ = fs::path(prefix_).replace_extension().string();
  pvd_path_ = prefix_ + ".pvd";
  if (!(dt_ > 0)) throw std::invalid_argument("lattiflow::VtkSeries: dt must be > 0");
}

std::string VtkSeries::write(const Solver& solver) {
  char step[32];
  std::snprintf(step, sizeof step, "_%06lld", solver.time_step());
  const double t = double(solver.time_step()) * dt_;
  const std::string file = write_vtk(solver, prefix_ + step + ".vti", options_, t);
  on_rank_0(solver, [&] { add(file, t); });  // MPI: rank 0 keeps the .pvd
  return file;
}

std::string VtkSeries::write(const RefinedSolver& solver) {
  char step[32];
  std::snprintf(step, sizeof step, "_%06lld", solver.time_step());
  const double t = double(solver.time_step()) * dt_;
  return add(write_vtk(solver, prefix_ + step + ".vtm", options_, t), t);
}

std::string VtkSeries::add(const std::string& file, double t) {
  // Same step written again (e.g. after a reset): replace the entry.
  const std::string name = fs::path(file).filename().string();
  std::erase_if(entries_, [&](const auto& e) { return e.second == name; });
  entries_.emplace_back(t, name);

  std::ostringstream p;
  p.imbue(std::locale::classic());
  p.precision(17);
  p << "<?xml version=\"1.0\"?>\n"
    << "<VTKFile type=\"Collection\" version=\"1.0\" byte_order=\"LittleEndian\">\n"
    << "  <Collection>\n";
  for (const auto& [time, entry] : entries_)
    p << "    <DataSet timestep=\"" << time << "\" group=\"\" part=\"0\" file=\"" << entry
      << "\"/>\n";
  p << "  </Collection>\n</VTKFile>\n";
  write_atomically(pvd_path_, p.str(), {}, "");
  return file;
}

}  // namespace lattiflow
