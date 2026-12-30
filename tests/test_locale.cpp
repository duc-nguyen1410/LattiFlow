// A program that sets a locale with a decimal comma and grouped digits (1.234,5) reads and writes
// the same files: VTK of both solvers and the .pvd list, ASCII STL.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <locale>
#include <memory>
#include <string>
#include <vector>

#include "lattiflow/geometry.hpp"
#include "lattiflow/lattiflow.hpp"
#include "lattiflow/refined.hpp"
#include "lattiflow/vtk.hpp"

namespace {

namespace fs = std::filesystem;

int failures = 0;
void check(bool ok, const char* what) {
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

struct Comma : std::numpunct<char> {
  char do_decimal_point() const override { return ','; }
  char do_thousands_sep() const override { return '.'; }
  std::string do_grouping() const override { return "\3"; }
};

std::string read(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// All files below `dir`, by name.
std::string contents(const fs::path& dir) {
  std::vector<fs::path> files;
  for (const auto& e : fs::recursive_directory_iterator(dir))
    if (e.is_regular_file()) files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::string all;
  for (const auto& p : files) all += fs::relative(p, dir).generic_string() + "\n" + read(p);
  return all;
}

template <class Solver>
void write(const Solver& s, const fs::path& dir) {
  lattiflow::VtkOptions o;
  o.spacing = {0.125, 0.125, 0.125};
  o.origin = {-1.5, 0.0, 0.0};
  lattiflow::VtkSeries series((dir / "run").string(), o, 0.0625);
  series.write(s);
}

}  // namespace

int main(int argc, char** argv) {
  lattiflow::ScopeGuard guard(argc, argv);
  const fs::path base = fs::temp_directory_path() / "lattiflow_test_locale";
  fs::remove_all(base);
  fs::create_directories(base / "point");
  fs::create_directories(base / "comma");

  lattiflow::Config c;
  c.lattice = lattiflow::Lattice::D2Q9;
  c.nx = 1280;  // more than 3 digits: grouped
  c.ny = 16;
  c.tau = 0.8;
  c.device = lattiflow::Device::CPU;
  auto uniform = lattiflow::make_solver(c);
  uniform->set_uniform(1.0, 0.02, 0.0, 0.0);
  uniform->run(1);
  auto refined = lattiflow::make_refined_solver(c);
  refined->build({}, {});
  refined->set_uniform(1.0, 0.02, 0.0, 0.0);
  refined->run(1);
  const fs::path stl = base / "a.stl";
  std::ofstream(stl) << "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0.5 0 0\nvertex 1.25 0 0\n"
                        "vertex 0 2.75 0\nendloop\nendfacet\nendsolid a\n";

  for (const char* name : {"point", "comma"}) {
    const std::locale before = name[0] == 'c' ? std::locale::global(std::locale(std::locale::classic(), new Comma))
                                              : std::locale();
    write(*uniform, base / name / "uniform");
    write(*refined, base / name / "refined");
    const lattiflow::Mesh m = lattiflow::load_stl(stl.string());
    std::locale::global(before);
    check(m.vertices.size() == 3 && m.vertices[0][0] == 0.5 && m.vertices[1][0] == 1.25 && m.vertices[2][1] == 2.75,
          "ASCII STL");
  }
  const std::string point = contents(base / "point");
  check(point.find("0.125") != std::string::npos && point.find("1280") != std::string::npos, "files written");
  check(point == contents(base / "comma"), "VTK files are the same with a decimal comma");
  fs::remove_all(base);
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
