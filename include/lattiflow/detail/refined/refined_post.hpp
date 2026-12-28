// Post-processing of the refined solver on the uniform grid of one level
// (docs/algorithms/refined_output.md, "Derived fields and reductions"):
//
//   LevelPost .. Solver::derived(), reduce() and nusselt() on a uniform grid
//                whose fields the refined solver has resampled
//
// The quantities and their kernels are those of the regular solver
// (derivatives.hpp, reductions.hpp; the dispatch follows KokkosSolver in
// solver_impl.hpp), so that both solvers give the same numbers on the same
// grid. Only the source of the fields differs: here a function hands over
// "velocity", "density", "scalar:<s>" and the time averages as host arrays on
// the grid. Everything is in level-0 lattice units: with 2^level cells per
// level-0 cell, a derivative is a difference times 2^level / dx.
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/output/derivatives.hpp"
#include "lattiflow/detail/output/reductions.hpp"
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
struct LevelPostSetup {
  int dim = 2;
  std::array<int, 3> n{1, 1, 1};  // cells of the grid
  double cells_per_unit = 1.0;    // 2^level: cells per level-0 cell and direction
  double viscosity = 0.0;         // level-0 lattice units, like everything below
  bool viscosity_per_cell = false;  // set_viscosity: that of the field "viscosity"
  std::array<double, 3> gravity{0.0, 0.0, 0.0};
  std::vector<double> diffusivity, expansion, reference;  // per scalar
  std::vector<CellId> ids;        // cell ids of the grid, C order
  std::vector<int> types;         // kMaxBoundaryIds values: the boundary type of each id
  std::vector<std::vector<char>> value_wall;  // per scalar and id: a wall with a fixed value
  // The field `name` on the grid: "velocity", "density", "scalar:<s>",
  // "avg:<name>", "rms:<name>", "cov:<a>:<b>". Returns false for other names;
  // throws what the solver has to say about a name it knows.
  std::function<bool(const std::string& name, HostField& out)> source;
};

template <class Exec>
class LevelPost {
 public:
  using Mem = typename Exec::memory_space;
  using DeviceT = Kokkos::Device<Exec, Mem>;
  using PostView = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;
  using FlagView = Kokkos::View<CellId***, Kokkos::LayoutRight, DeviceT>;
  using TypeView = Kokkos::View<int*, DeviceT>;
  using HostPost = Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  struct Post {
    PostView v;
    std::vector<std::int64_t> comp;
  };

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

  // ---- Solver::derived ------------------------------------------------------
  FieldData derived(const std::string& quantity, const FieldRef& fr, const PostOptions& o) const {
    return to_host(derived_post(quantity, fr, o));
  }

  // ---- Solver::reduce -------------------------------------------------------
  // dx: the size of a level-0 cell; lo, hi, index: cells of this grid.
  std::vector<double> reduce(const std::string& op, const FieldRef& fr,
                             const ReduceOptions& opt) const {
    const Post p = resolve(fr, opt.dx, "input");
    const PostView v = p.v;
    const int nc = int(v.extent(0));
    const int n[3] = {s_.n[0], s_.n[1], s_.n[2]};
    const int axis = opt.axis < 0 ? s_.dim - 1 : opt.axis;
    if (axis >= s_.dim) throw std::invalid_argument("lattiflow::reduce: axis out of range");
    Region<FlagView, PostView> reg;
    reg.flags = flags_;
    if (!opt.mask.empty()) reg.mask = resolve(opt.mask, opt.dx, "mask").v;
    for (int k = 0; k < 3; ++k) {
      reg.lo[k] = std::max(opt.lo[k], 0);
      reg.hi[k] = opt.hi[k] < 0 ? n[k] : std::min(opt.hi[k], n[k]);
    }
    const double h = opt.dx / s_.cells_per_unit;  // size of a cell of this grid
    const double dv = std::pow(h, s_.dim);
    const auto sum = [&](int c, Accum kind) { return region_sum<Exec>(v, c, reg, kind); };
    std::vector<double> out;
    if (op == "integrate" || op == "mean") {
      const double count = op == "mean" ? sum(0, Accum::Count) : 0.0;
      for (int c = 0; c < nc; ++c)
        out.push_back(op == "mean" ? sum(c, Accum::Sum) / count : sum(c, Accum::Sum) * dv);
    } else if (op == "volume") {
      out.push_back(sum(0, Accum::Count) * dv);
    } else if (op == "norm1") {
      out.push_back(sum(-1, Accum::SumAbs) * dv);
    } else if (op == "norm2") {
      out.push_back(std::sqrt(sum(-1, Accum::SumSq) * dv));
    } else if (op == "rms") {
      out.push_back(std::sqrt(sum(-1, Accum::SumSq) / sum(0, Accum::Count)));
    } else if (op == "norm_inf" || op == "max" || op == "min") {
      double val;
      long long at;
      region_extremum<Exec>(v, (nc == 1 && op != "norm_inf") ? 0 : -1, reg, op == "min" ? -1 : 1,
                            val, at);
      out.push_back(val);
      if (op != "norm_inf") {
        const long long nyz = 1LL * n[1] * n[2];
        out.push_back(at < 0 ? -1.0 : double(at / nyz));
        out.push_back(at < 0 ? -1.0 : double((at / n[2]) % n[1]));
        out.push_back(at < 0 ? -1.0 : double(at % n[2]));
      }
    } else if (op == "plane_average") {
      PostView sums("lattiflow::plane_sums", nc, n[axis], 1, 1);
      Kokkos::View<double*, DeviceT> counts("lattiflow::plane_counts", n[axis]);
      plane_sums<Exec>(v, reg, axis, Kokkos::subview(sums, Kokkos::ALL, Kokkos::ALL, 0, 0), counts);
      auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sums);
      auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counts);
      for (int c = 0; c < nc; ++c)
        for (int q = 0; q < n[axis]; ++q)
          out.push_back(hc(q) > 0 ? hs(c, q, 0, 0) / hc(q) : std::nan(""));
    } else if (op == "surface_integral") {
      if (opt.index < 0 || opt.index >= n[axis])
        throw std::out_of_range("lattiflow::reduce: surface_integral index outside the grid");
      reg.lo[axis] = std::max(reg.lo[axis], opt.index);
      reg.hi[axis] = std::min(reg.hi[axis], opt.index + 1);
      for (int c = 0; c < nc; ++c) out.push_back(sum(c, Accum::Sum) * dv / h);
    } else {
      throw std::invalid_argument("lattiflow::reduce: unknown operation '" + op +
                                  "' (integrate, mean, volume, norm1, norm2, norm_inf, rms, "
                                  "max, min, plane_average, surface_integral)");
    }
    return out;
  }

  // ---- Solver::nusselt ------------------------------------------------------
  // In level-0 units: a difference over one cell of this grid is a derivative
  // times 1 / cells_per_unit, and H planes are H / cells_per_unit long.
  Nusselt nusselt(int s, int axis, double delta, double height) const {
    if (s < 0 || s >= int(s_.diffusivity.size()))
      throw std::out_of_range("lattiflow::nusselt: scalar index " + std::to_string(s) +
                              " out of range (have " + std::to_string(s_.diffusivity.size()) + ")");
    if (axis < 0) axis = s_.dim - 1;
    if (axis >= s_.dim) throw std::invalid_argument("lattiflow::nusselt: axis out of range");
    const int n[3] = {s_.n[0], s_.n[1], s_.n[2]};
    const double cpu = s_.cells_per_unit;
    const PostView T = resolve(FieldRef("scalar:" + std::to_string(s)), 1.0, "input").v;
    // fluid planes lo .. hi along the axis, walls in the planes next to them
    Kokkos::View<double*, DeviceT> counts("lattiflow::nu_counts", n[axis]);
    PostView sums("lattiflow::nu_sums", 1, n[axis], 1, 1);
    Region<FlagView, PostView> all;
    all.flags = flags_;
    for (int k = 0; k < 3; ++k) all.hi[k] = n[k];
    plane_sums<Exec>(T, all, axis, Kokkos::subview(sums, Kokkos::ALL, Kokkos::ALL, 0, 0), counts);
    auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counts);
    int lo = -1, hi = -1;
    for (int q = 0; q < n[axis]; ++q)
      if (hc(q) > 0) {
        if (lo < 0) lo = q;
        hi = q;
      }
    if (lo < 0) throw std::runtime_error("lattiflow::nusselt: no fluid cells");
    require_value_walls(s_.ids, n, axis, lo, hi, s_.value_wall[s]);
    // wall value and one-sided wall gradient (quadratic through the wall
    // value at -1/2 and the fluid cells at 1/2, 3/2): dT/dn = (-8 Tw + 9 T0 - T1) / 3
    const auto wall = [&](int plane, int dir, double& tw, double& grad) {
      const FlagView flags = flags_;
      const int nn[3] = {n[0], n[1], n[2]};
      const int a = axis;
      double st = 0, sg = 0, cnt = 0;
      Kokkos::parallel_reduce(
          "lattiflow::nusselt_wall",
          Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {n[0], n[1], n[2]}),
          KOKKOS_LAMBDA(int x, int y, int z, double& t_acc, double& g_acc, double& c_acc) {
            const int p[3] = {x, y, z};
            if (p[a] != plane || is_boundary(flags(x, y, z))) return;
            int w[3] = {x, y, z}, f1[3] = {x, y, z};
            w[a] = wrap_n(p[a] - dir, nn[a]);
            f1[a] = wrap_n(p[a] + dir, nn[a]);
            if (!is_boundary(flags(w[0], w[1], w[2]))) return;
            const double Tw = T(0, w[0], w[1], w[2]), T0 = T(0, x, y, z);
            const double g = is_boundary(flags(f1[0], f1[1], f1[2]))
                                 ? 2.0 * (T0 - Tw)
                                 : (-8.0 * Tw + 9.0 * T0 - T(0, f1[0], f1[1], f1[2])) / 3.0;
            t_acc += Tw;
            g_acc += dir * g;  // d/dx_axis
            c_acc += 1.0;
          },
          st, sg, cnt);
      tw = cnt > 0 ? st / cnt : std::nan("");
      grad = cnt > 0 ? sg / cnt * cpu : std::nan("");
    };
    double tlo, glo, thi, ghi;
    wall(lo, +1, tlo, glo);
    wall(hi, -1, thi, ghi);
    Nusselt r;
    r.height = height > 0 ? height : double(hi - lo + 1) / cpu;
    r.delta = delta > 0 ? delta : tlo - thi;
    const double H = r.height, dT = r.delta, kappa = s_.diffusivity[s], nu = s_.viscosity;
    r.wall_low = -glo * H / dT;
    r.wall_high = -ghi * H / dT;
    r.wall = 0.5 * (r.wall_low + r.wall_high);
    // volume form: 1 + (<u_a T> - <u_a><T>) H / (kappa delta)
    const PostView u = resolve(FieldRef("velocity"), 1.0, "input").v;
    const PostView uT = buffer("q:nusselt_uT", 2);
    Kokkos::parallel_for(
        "lattiflow::nusselt_uT",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {n[0], n[1], n[2]}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          uT(0, x, y, z) = u(axis, x, y, z) * T(0, x, y, z);
          uT(1, x, y, z) = u(axis, x, y, z);
        });
    const double cnt = region_sum<Exec>(uT, 0, all, Accum::Count);
    const double m_uT = region_sum<Exec>(uT, 0, all, Accum::Sum) / cnt;
    const double m_u = region_sum<Exec>(uT, 1, all, Accum::Sum) / cnt;
    const double m_T = region_sum<Exec>(T, 0, all, Accum::Sum) / cnt;
    r.volume = 1.0 + (m_uT - m_u * m_T) * H / (kappa * dT);
    // dissipation forms
    const GridExt g = grid_ext(1.0);
    const PostView g2 = buffer("q:nusselt_g2", 1);
    gradient_quantity<Exec>(GradQuantity::GradSquared, u, flags_, g, nu, g2);
    const double eps_u = nu * region_sum<Exec>(g2, 0, all, Accum::Sum) / cnt;
    const PostView gT = buffer("q:nusselt_gradT", s_.dim);
    detail::gradient<Exec>(T, flags_, g, gT);
    const double eps_t = kappa * region_sum<Exec>(gT, -1, all, Accum::SumSq) / cnt;
    r.dissipation_t = eps_t * H * H / (kappa * dT * dT);
    const double gb = -s_.gravity[axis] * s_.expansion[s];
    r.prandtl = nu / kappa;
    r.rayleigh = gb * dT * H * H * H / (nu * kappa);
    r.dissipation_u = gb != 0.0 && !s_.viscosity_per_cell ? 1.0 + eps_u * std::pow(H, 4) * r.prandtl * r.prandtl /
                                            (nu * nu * nu * r.rayleigh)
                                : std::nan("");
    return r;
  }

  // ---- helpers (public: CUDA lambdas need a public enclosing function) -------
  FieldData to_host(const Post& p) const {
    FieldData out;
    out.values.resize(p.v.size());
    Kokkos::deep_copy(HostPost(out.values.data(), p.v.extent(0), s_.n[0], s_.n[1], s_.n[2]), p.v);
    out.shape = p.comp;
    out.shape.insert(out.shape.end(), {s_.n[0], s_.n[1], s_.n[2]});
    return out;
  }

  GridExt grid_ext(double dx) const {
    if (!(dx > 0.0)) throw std::invalid_argument("lattiflow: dx must be > 0");
    GridExt g;
    g.n[0] = s_.n[0];
    g.n[1] = s_.n[1];
    g.n[2] = s_.n[2];
    g.dim = s_.dim;
    g.inv_dx = s_.cells_per_unit / dx;
    return g;
  }

  // Work buffer `key` with c components.
  PostView buffer(const std::string& key, int c) const {
    PostView& b = buf_[key];
    if (!b.data() || int(b.extent(0)) != c)
      b = PostView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::post_" + key), c,
                   s_.n[0], s_.n[1], s_.n[2]);
    return b;
  }

  static Post make_post(const PostView& v, std::vector<std::int64_t> comp) {
    return {v, std::move(comp)};
  }

  // A host field of the solver in work buffer `key`.
  Post upload(const HostField& f, const std::string& key) const {
    const std::size_t cells = std::size_t(s_.n[0]) * s_.n[1] * s_.n[2];
    const int nc = int(f.values.size() / cells);
    const PostView out = buffer(key, nc);
    Kokkos::deep_copy(out, HostPost(const_cast<double*>(f.values.data()), nc, s_.n[0], s_.n[1],
                                    s_.n[2]));
    return make_post(out, f.comp);
  }

  // A user array (host memory) copied into work buffer `key`.
  Post from_array(const DeviceArray& a, const std::string& key) const {
    const int rank = int(a.shape.size());
    const int nx = s_.n[0], ny = s_.n[1], nz = s_.n[2];
    const bool ok = (rank == 3 || rank == 4) && int(a.strides.size()) == rank &&
                    a.shape[rank - 3] == nx && a.shape[rank - 2] == ny && a.shape[rank - 1] == nz &&
                    (a.bits == 32 || a.bits == 64);
    if (!ok)
      throw std::invalid_argument("lattiflow: a field array must be float32/float64 of shape (nx, ny, nz) "
                                  "or (c, nx, ny, nz) on the uniform grid of the level = (c, " +
                                  std::to_string(nx) + ", " + std::to_string(ny) + ", " +
                                  std::to_string(nz) + ")");
    if (a.gpu)
      throw std::invalid_argument("lattiflow: on a refined grid a field array must be in host "
                                  "memory; copy it to the host first");
    const int nc = rank == 4 ? int(a.shape[0]) : 1;
    if (nc < 1) throw std::invalid_argument("lattiflow: field array has no components");
    const PostView out = buffer(key, nc);
    const std::int64_t s0 = rank == 4 ? a.strides[0] : 0, s1 = a.strides[rank - 3],
                       s2 = a.strides[rank - 2], s3 = a.strides[rank - 1];
    const bool f32 = a.bits == 32;
    auto h = Kokkos::create_mirror_view(out);
    for (int c = 0; c < nc; ++c)
      for (int x = 0; x < nx; ++x)
        for (int y = 0; y < ny; ++y)
          for (int z = 0; z < nz; ++z) {
            const std::int64_t k = c * s0 + x * s1 + y * s2 + z * s3;
            h(c, x, y, z) = f32 ? double(static_cast<const float*>(a.data)[k])
                                : static_cast<const double*>(a.data)[k];
          }
    Kokkos::deep_copy(out, h);
    return make_post(out, rank == 4 ? std::vector<std::int64_t>{nc} : std::vector<std::int64_t>{});
  }

  int scalar_index(const std::string& name) const {
    if (name == "scalar") return 0;
    try {
      std::size_t used = 0;
      const int s = std::stoi(name.substr(7), &used);
      if (used == name.size() - 7) return s;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument("lattiflow: bad scalar name '" + name + "' (use scalar:<index>)");
  }

  // The field of the solver called `name`, or an empty view if it has none.
  Post from_solver(const std::string& name) const {
    HostField f;
    if (!s_.source(name, f)) return {};
    return upload(f, name);
  }

  // The field a FieldRef names (or holds), in a work buffer. key: buffer for an array.
  Post resolve(const FieldRef& fr, double dx, const std::string& key) const {
    if (fr.name.empty()) {
      if (!fr.array.data) throw std::invalid_argument("lattiflow: no field given");
      return from_array(fr.array, key);
    }
    const std::string& n = fr.name;
    if (n == "pressure") {
      const Post p = from_solver(n);  // two fluids
      if (p.v.data()) return p;
      const Post rho = from_solver("density");
      const PostView b = buffer(n, 1);
      const PostView r = rho.v;
      Kokkos::parallel_for(
          "lattiflow::pressure", Kokkos::RangePolicy<Exec>(0, std::int64_t(b.size())),
          KOKKOS_LAMBDA(std::int64_t k) { b.data()[k] = (r.data()[k] - 1.0) / 3.0; });
      return make_post(b, {});
    }
    if (n == "scalar" || n.rfind("scalar:", 0) == 0) {
      const Post p = from_solver("scalar:" + std::to_string(scalar_index(n)));
      if (p.v.data()) return p;
    }
    if (n.rfind("avg:", 0) == 0) return derived_post("time_average", FieldRef(n.substr(4)), {dx});
    if (n.rfind("rms:", 0) == 0) return derived_post("time_rms", FieldRef(n.substr(4)), {dx});
    const Post p = from_solver(n);
    if (p.v.data()) return p;
    return derived_post(n, {}, {dx});
  }

  // A pointwise kernel body(x, y, z) on every cell.
  template <class Body>
  void for_cells(const char* name, const Body& body) const {
    Kokkos::parallel_for(
        name, Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {s_.n[0], s_.n[1], s_.n[2]}),
        body);
  }

  // b(c, x, y, z) times the viscosity of the cell, if it differs from cell to cell.
  void times_viscosity(const PostView& b) const {
    if (!s_.viscosity_per_cell) return;
    const PostView nu = resolve(FieldRef("viscosity"), 1.0, "input").v;
    const int nc = int(b.extent(0));
    for_cells("lattiflow::times_viscosity", KOKKOS_LAMBDA(int x, int y, int z) {
      for (int c = 0; c < nc; ++c) b(c, x, y, z) *= nu(0, x, y, z);
    });
  }

  Post derived_post(const std::string& q, const FieldRef& fr, const PostOptions& o) const {
    const GridExt g = grid_ext(o.dx);
    const int d = s_.dim;
    const std::string key = "q:" + q;
    const FlagView flags = flags_;
    const double nu = s_.viscosity_per_cell ? 1.0 : s_.viscosity;  // else times_viscosity()
    const auto need_vector = [&](const Post& p) {
      if (p.v.extent(0) != std::size_t(d))
        throw std::invalid_argument("lattiflow::" + q + ": needs a vector field (" +
                                    std::to_string(d) + " components)");
    };
    if (q == "value") return resolve(fr, o.dx, "input");
    if (q == "grad" || q == "div" || q == "curl" || q == "laplacian") {
      if (fr.empty()) throw std::invalid_argument("lattiflow::" + q + ": no field given");
      const Post in = resolve(fr, o.dx, "input");
      const int nc = int(in.v.extent(0));
      if (q == "grad") {
        const PostView b = buffer(key, nc * d);
        detail::gradient<Exec>(in.v, flags_, g, b);
        std::vector<std::int64_t> c = in.comp;
        c.push_back(d);
        return make_post(b, c);
      }
      if (q == "laplacian") {
        const PostView b = buffer(key, nc);
        detail::laplacian<Exec>(in.v, flags_, g, b);
        return make_post(b, in.comp);
      }
      need_vector(in);
      if (q == "div") {
        const PostView b = buffer(key, 1);
        detail::divergence<Exec>(in.v, flags_, g, b);
        return make_post(b, {});
      }
      const PostView b = buffer(key, d == 2 ? 1 : 3);
      detail::curl<Exec>(in.v, flags_, g, b);
      return make_post(b, d == 2 ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{3});
    }
    if (q == "thermal_dissipation") {
      const std::string name = fr.name.empty() ? "scalar:0" : fr.name;
      const int s = scalar_index(name);
      if (s < 0 || s >= int(s_.diffusivity.size()))
        throw std::out_of_range("lattiflow::thermal_dissipation: scalar index " +
                                std::to_string(s) + " out of range (have " +
                                std::to_string(s_.diffusivity.size()) + ")");
      const double kappa = s_.diffusivity[s];
      const PostView T = resolve(FieldRef(name), o.dx, "input").v;
      const PostView b = buffer(key, 1);
      for_fluid_cells<Exec>("lattiflow::thermal_dissipation", b, flags_,
                            KOKKOS_LAMBDA(int x, int y, int z) {
                              double sum = 0.0;
                              for (int a = 0; a < g.dim; ++a) {
                                const double t = d1(T, 0, flags, g, x, y, z, a) * g.inv_dx;
                                sum += t * t;
                              }
                              b(0, x, y, z) = kappa * sum;
                            });
      return make_post(b, {});
    }
    if (q == "buoyancy_flux") {
      const PostView u = resolve(FieldRef("velocity"), o.dx, "input").v;
      const PostView b = buffer(key, 1);
      Kokkos::deep_copy(b, 0.0);
      for (int s = 0; s < int(s_.diffusivity.size()); ++s) {
        const double gx = s_.gravity[0], gy = s_.gravity[1], gz = s_.gravity[2];
        const double beta = s_.expansion[s], c0 = s_.reference[s];
        if (beta == 0.0) continue;
        const PostView C = resolve(FieldRef("scalar:" + std::to_string(s)), o.dx, "input").v;
        for_cells("lattiflow::buoyancy_flux", KOKKOS_LAMBDA(int x, int y, int z) {
          if (is_boundary(flags(x, y, z))) return;
          double gu = gx * u(0, x, y, z) + gy * u(1, x, y, z);
          if (d == 3) gu += gz * u(d - 1, x, y, z);
          b(0, x, y, z) += -beta * (C(0, x, y, z) - c0) * gu;
        });
      }
      return make_post(b, {});
    }
    if (q == "time_average" || q == "time_rms" || q == "reynolds_stress") {
      const std::string name = q == "time_average" ? "avg:" + fr.name
                               : q == "time_rms"   ? "rms:" + fr.name
                                                   : std::string("cov:velocity:velocity");
      const Post p = from_solver(name);
      if (!p.v.data()) throw std::invalid_argument("lattiflow::" + q + ": no field '" + fr.name + "'");
      return p;
    }
    if (q == "stream_function") {
      if (d != 2) throw std::invalid_argument("lattiflow::stream_function: 2D only");
      const Post u = fr.empty() ? resolve(FieldRef("velocity"), o.dx, "input") : resolve(fr, o.dx, "input");
      need_vector(u);
      const PostView b = buffer(key, 1);
      detail::stream_function<Exec>(u.v, o.dx / s_.cells_per_unit, buffer("q:psi_work", 2), b);
      return make_post(b, {});
    }
    if (q == "strain_rate" || q == "dissipation") {
      if (o.method != "fd" && o.method != "moments")
        throw std::invalid_argument("lattiflow::" + q + ": method must be 'fd' or 'moments'");
      if (o.method == "moments")
        throw std::invalid_argument("lattiflow::" + q + ": method 'moments' is not available on a "
                                    "refined grid yet; use method 'fd'");
    }
    // quantities of the velocity gradient
    const Post u = fr.empty() ? resolve(FieldRef("velocity"), o.dx, "input") : resolve(fr, o.dx, "input");
    if (q == "kinetic_energy_density") {
      need_vector(u);
      const PostView b = buffer(key, 1);
      const PostView uv = u.v;
      for_fluid_cells<Exec>("lattiflow::kinetic_energy_density", b, flags_,
                            KOKKOS_LAMBDA(int x, int y, int z) {
                              double sum = 0.0;
                              for (int c = 0; c < g.dim; ++c) sum += uv(c, x, y, z) * uv(c, x, y, z);
                              b(0, x, y, z) = 0.5 * sum;
                            });
      return make_post(b, {});
    }
    need_vector(u);
    if (q == "vorticity" || q == "enstrophy_density") {
      const PostView w = buffer("q:vorticity", d == 2 ? 1 : 3);
      detail::curl<Exec>(u.v, flags_, g, w);
      if (q == "vorticity")
        return make_post(w, d == 2 ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{3});
      const PostView b = buffer(key, 1);
      const int nw = int(w.extent(0));
      for_cells("lattiflow::enstrophy_density", KOKKOS_LAMBDA(int x, int y, int z) {
        double sum = 0.0;
        for (int c = 0; c < nw; ++c) sum += w(c, x, y, z) * w(c, x, y, z);
        b(0, x, y, z) = 0.5 * sum;
      });
      return make_post(b, {});
    }
    if (q == "wall_shear_stress") {
      const PostView rho = resolve(FieldRef("density"), o.dx, "input").v;
      const PostView b = buffer(key, d);
      wall_shear<Exec>(u.v, rho, flags_, BoundaryTypes<TypeView>{types_}, g, nu, b);
      times_viscosity(b);
      return make_post(b, {d});
    }
    struct Entry {
      const char* name;
      GradQuantity kind;
    };
    static const Entry table[] = {{"strain_rate", GradQuantity::StrainRate},
                                  {"dissipation", GradQuantity::Dissipation},
                                  {"q_criterion", GradQuantity::Q},
                                  {"lambda2", GradQuantity::Lambda2},
                                  {"liutex", GradQuantity::Liutex},
                                  {"liutex_magnitude", GradQuantity::LiutexMag},
                                  {"omega_criterion", GradQuantity::OmegaParts},
                                  {"liutex_omega", GradQuantity::LiutexOmegaParts},
                                  {"delta_criterion", GradQuantity::Delta}};
    for (const Entry& e : table) {
      if (q != e.name) continue;
      if (e.kind == GradQuantity::Lambda2 && d != 3)
        throw std::invalid_argument("lattiflow::lambda2: 3D only (use q_criterion in 2D)");
      const int nc = grad_quantity_components(e.kind, d);
      const bool ratio = e.kind == GradQuantity::OmegaParts || e.kind == GradQuantity::LiutexOmegaParts;
      const PostView b = buffer(ratio ? key + ":parts" : key, nc);
      gradient_quantity<Exec>(e.kind, u.v, flags_, g, nu, b);
      if (e.kind == GradQuantity::Dissipation) times_viscosity(b);
      if (ratio) {
        const PostView r = buffer(key, 1);
        omega_ratio<Exec>(b, e.kind == GradQuantity::OmegaParts ? 1 : 0, flags_, r);
        return make_post(r, {});
      }
      if (e.kind == GradQuantity::StrainRate) return make_post(b, {d, d});
      if (e.kind == GradQuantity::Liutex && d == 3) return make_post(b, {3});
      return make_post(b, {});
    }
    throw std::invalid_argument(
        "lattiflow: unknown quantity '" + q +
        "' (value, grad, div, curl, laplacian, vorticity, strain_rate, dissipation, q_criterion, "
        "lambda2, liutex, liutex_magnitude, omega_criterion, liutex_omega, delta_criterion, "
        "kinetic_energy_density, enstrophy_density, wall_shear_stress, stream_function, "
        "thermal_dissipation, buoyancy_flux, time_average, time_rms, reynolds_stress, "
        "velocity, density, pressure, scalar:<s>, avg:<name>, rms:<name>)");
  }

 private:
  LevelPostSetup s_;
  FlagView flags_;
  TypeView types_;
  mutable std::map<std::string, PostView> buf_;  // work buffers by name
};

}  // namespace lattiflow::detail
