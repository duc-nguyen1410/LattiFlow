// Post-processing of the refined solver on the uniform grid of one level
// (docs/algorithms/refined_output.md, "Derived fields and reductions"):
//
//   LevelPost .. Solver::derived(), reduce() and nusselt() on a uniform grid
//                whose fields the refined solver has resampled
//
// The quantities are those of the regular solver (GridPost in output/grid_post.hpp), so both
// solvers give the same numbers on the same grid. Only the source of the fields differs: here a
// function hands over "velocity", "density", "scalar:<s>" and the time averages as host arrays.
#pragma once

#include <Kokkos_Core.hpp>

#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/output/grid_post.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// The boundary table as wall_shear() reads it: the type of an id.
template <class TypeView>
struct BoundaryTypes {
  TypeView type_of;
  struct Entry {
    int type;
  };
  KOKKOS_FORCEINLINE_FUNCTION Entry operator()(CellId id) const { return {type_of(id)}; }
};

// A field on the grid in host memory: (c, nx, ny, nz) values in C order and
// the component shape ({} scalar, {dim} vector, {dim, dim} tensor).
struct HostField {
  std::vector<double> values;
  std::vector<std::int64_t> comp;
};

// What LevelPost needs to know about the solver.
struct LevelPostSetup : PostInfo {
  std::vector<CellId> ids;        // cell ids of the grid, C order
  std::vector<int> types;         // kMaxBoundaryIds values: the boundary type of each id
  std::vector<std::vector<char>> value_wall;  // per scalar and id: a wall with a fixed value
  // The field `name` on the grid: "velocity", "density", "scalar:<s>",
  // "avg:<name>", "rms:<name>", "cov:<a>:<b>". Returns false for other names;
  // throws what the solver has to say about a name it knows.
  std::function<bool(const std::string& name, HostField& out)> source;
};

template <class Exec>
class LevelPost : public GridPost<LevelPost<Exec>, Exec, Kokkos::LayoutRight> {
  using Base = GridPost<LevelPost<Exec>, Exec, Kokkos::LayoutRight>;

 public:
  using typename Base::DeviceT;
  using typename Base::FlagView;
  using typename Base::HostPost;
  using typename Base::Post;
  using typename Base::PostView;
  using TypeView = Kokkos::View<int*, DeviceT>;

  explicit LevelPost(LevelPostSetup setup) : s_(std::move(setup)) {
    const auto& n = s_.n;
    if (s_.ids.size() != std::size_t(n[0]) * n[1] * n[2] || int(s_.types.size()) != kMaxBoundaryIds)
      throw std::logic_error("lattiflow: LevelPost got a grid of the wrong size");
    flags_ = FlagView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::level_ids"), n[0],
                      n[1], n[2]);
    Kokkos::deep_copy(flags_, Kokkos::View<const CellId***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                  s_.ids.data(), n[0], n[1], n[2]));
    types_ = TypeView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::level_types"),
                      kMaxBoundaryIds);
    Kokkos::deep_copy(types_, Kokkos::View<const int*, Kokkos::HostSpace,
                                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                  s_.types.data(), kMaxBoundaryIds));
  }

  // ---- what GridPost asks for ------------------------------------------------
  const PostInfo& post_info() const { return s_; }
  const FlagView& post_flags() const { return flags_; }
  BoundaryTypes<TypeView> post_table() const { return {types_}; }
  const std::vector<CellId>& post_ids() const { return s_.ids; }
  const std::vector<char>& value_walls(int s) const { return s_.value_wall[s]; }

  Post post_source(const std::string& name) const {
    HostField f;
    if (!s_.source(name, f)) return {};
    const std::size_t cells = std::size_t(s_.n[0]) * s_.n[1] * s_.n[2];
    const int nc = int(f.values.size() / cells);
    const PostView out = this->buffer(name, nc);
    Kokkos::deep_copy(out, HostPost(f.values.data(), nc, s_.n[0], s_.n[1], s_.n[2]));
    return this->make_post(out, f.comp);
  }

  Post post_own(const std::string& q, const FieldRef& fr, const PostOptions& o) const {
    if (q == "time_average" || q == "time_rms" || q == "reynolds_stress") {
      const std::string name = q == "time_average" ? "avg:" + fr.name
                               : q == "time_rms"   ? "rms:" + fr.name
                                                   : std::string("cov:velocity:velocity");
      const Post p = post_source(name);
      if (!p.v.data()) throw std::invalid_argument("lattiflow::" + q + ": no field '" + fr.name + "'");
      return p;
    }
    if ((q == "strain_rate" || q == "dissipation") && o.method == "moments")
      throw std::invalid_argument("lattiflow::" + q + ": method 'moments' is not available on a "
                                  "refined grid yet; use method 'fd'");
    return {};
  }

 private:
  LevelPostSetup s_;
  FlagView flags_;
  TypeView types_;
};

}  // namespace lattiflow::detail
