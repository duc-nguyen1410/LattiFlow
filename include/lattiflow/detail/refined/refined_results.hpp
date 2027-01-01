// RefinedKokkosSolver: outputs, probes, derived fields and time averages.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::device_populations(int level, int field) -> DeviceArray {
  const Level& l = levels_[built_level(level, "device_populations")];
  if (field >= 0) no_populations(field, "device_populations");
  const FView& v = field < 0 ? l.cur : l.sc[field].h;
  // v(padded cell, i, block) -> (block, x, y[, z], i), halo included
  DeviceArray a = array_at(v.data() + Shape::index(-1, -1, -1), int(sizeof(Real) * 8));
  a.shape = {std::int64_t(l.nblocks)};
  a.strides = {std::int64_t(v.stride(2))};
  for (int d = 0, s = 1; d < D; s *= d == 0 ? Shape::row : Shape::p, ++d) {
    a.shape.push_back(Shape::p);
    a.strides.push_back(s);
  }
  a.shape.push_back(std::int64_t(v.extent(1)));
  a.strides.push_back(std::int64_t(v.stride(1)));
  return a;
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::probe(const std::vector<std::array<int,
    3>>& cells,
    int level) const {
  no_two_fluids("probe");
  const auto where = locate(cells, level, "probe");
  ProbeView out("lattiflow::probes", 1, cells.size(), probe_values());
  record_probes(where, out, 0);
  return to_host(out);
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::run_probes(int steps,
    const std::vector<std::array<int, 3>>& cells,
    int level, int every) {
  require_built("run_probes");
  no_two_fluids("run_probes");
  if (steps < 0) throw std::invalid_argument("lattiflow::run_probes: steps must be >= 0");
  if (every < 1) throw std::invalid_argument("lattiflow::run_probes: every must be >= 1");
  auto where = locate(cells, level, "run_probes");
  const int samples = steps / every;
  ProbeView out("lattiflow::probe_series", samples, cells.size(), probe_values());
  const FlushDenormals flush(kOnCpu<Exec>);
  Kokkos::fence();
  updates_ = 0.0;
  const SteadyTimer timer;
  for (int k = 0; k < samples; ++k) {
    const long long blocks = follow_.report.changes;
    advance_sampled(every);
    if (follow_.report.changes != blocks) where = locate(cells, level, "run_probes");
    record_probes(where, out, k);
  }
  advance_sampled(steps - samples * every);
  Kokkos::fence();
  finish_run(steps, timer.seconds());
  return to_host(out);
}

template <class S, class Exec, class Real, int B>
std::vector<int> RefinedKokkosSolver<S, Exec, Real, B>::level_map(int level) const {
  require_built("level_map");
  const auto n = grid(level);
  std::vector<int> out(std::size_t(n[0]) * n[1] * n[2], -1);
  for (int L = 0; L < num_levels(); ++L)
    for_each_sample(L, level, [&](int, int, std::size_t o, double) { out[o] = L; });
  return out;
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::total_mass() const {
  require_built("total_mass");
  if (two_.on) {
    double cells = 0;
    for (int L = 0; L < num_levels(); ++L) cells += std::ldexp(double(levels_[L].fluid), -D * L);
    const double light = light_fluid();
    return two_.fluids.rho_light * light + two_.fluids.rho_heavy * (cells - light);
  }
  double total = 0;
  for (int L = 0; L < num_levels(); ++L) {
    const Level& l = levels_[L];
    const FView g = l.cur;
    const FlagView f = l.flags;
    double m = 0;
    Kokkos::parallel_reduce(
        "lattiflow::refined_mass", Policy(0, Shape::interior * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx, double& acc) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - b * Shape::interior, x, y, z);
          const int p = Shape::index(x, y, z);
          if (is_boundary(f(p, b))) return;
          double c = 0.0;
          for (int i = 0; i < S::Q; ++i) c += double(g(p, i, b));
          acc += c;
        },
        m);
    total += std::ldexp(m, -D * L);
  }
  return total;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::derived(const std::string& quantity, int M,
    const FieldRef& field,
    const PostOptions& o) const -> FieldData {
  if (quantity == "dissipation" || quantity == "wall_shear_stress") no_two_fluids(quantity);
  const LevelPost<Exec> p = level_post(M, "derived");
  return p.field_data(p.derived_post(quantity, field, o));
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::start_averaging(const std::vector<std::string>& fields,
    int every, bool products) {
  require_built("start_averaging");
  no_two_fluids("start_averaging");
  if (fields.empty()) throw std::invalid_argument("lattiflow::start_averaging: no fields");
  if (every < 1) throw std::invalid_argument("lattiflow::start_averaging: every must be >= 1");
  const bool same = !avg_.levels.empty() && fields == avg_.fields && every == avg_.every &&
                    products == avg_.products;
  if (!same) {
    Averaging a;
    a.fields = fields;
    a.every = every;
    a.products = products;
    for (const std::string& f : fields) {
      const int what = f == "pressure" ? 0 : field_index(f);
      if (what < 0)
        throw std::invalid_argument("lattiflow::start_averaging: cannot average '" + f +
                                    "' on a refined grid (velocity, density, pressure, "
                                    "scalar:<s>); take a derived field of the average instead");
      a.offset.push_back(a.nk);
      a.nk += what == 1 ? D : 1;
    }
    for (const Level& l : levels_) {
      const auto sums = [&](const char* label, int nk) {
        return AvgView(label, nk, l.nblocks, Shape::interior, 1);
      };
      a.levels.push_back({sums("lattiflow::avg_work", a.nk), sums("lattiflow::avg_shift", a.nk),
                          sums("lattiflow::avg_sum1", a.nk),
                          sums("lattiflow::avg_sum2", products ? a.nk * (a.nk + 1) / 2 : 0)});
    }
    avg_ = std::move(a);
  }
  avg_.on = true;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::reset_averaging() {
  for (const auto& l : avg_.levels) {
    Kokkos::deep_copy(l.sum1, 0.0);
    Kokkos::deep_copy(l.sum2, 0.0);
  }
  avg_.samples = 0;
  avg_.phase = 0;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::time_covariance(const std::string& a,
    const std::string& b, int M) const -> FieldData {
  require_built("time_covariance");
  HostField f = covariance(M, grid_ids(M), a, b);
  const auto n = grid(M);
  FieldData out;
  out.values = std::move(f.values);
  out.shape = f.comp;
  out.shape.insert(out.shape.end(), {n[0], n[1], n[2]});
  return out;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::array_at(void* data, int bits) const -> DeviceArray {
  DeviceArray a;
  a.data = data;
  a.bits = bits;
  a.gpu = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) a.device_id = Exec().cuda_device();
#endif
  return a;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::device_values(int level, int what,
    const char* name) -> DeviceArray {
  const int L = built_level(level, name);
  ValuesView& d = out_[{what, L}];
  if (!d.data()) d = ValuesView("lattiflow::refined_out", levels_[L].nblocks, Shape::interior, 3);
  values_on_device(L, what, d);
  Kokkos::fence();
  DeviceArray a = array_at(d.data(), 64);
  if (what == 1) {  // component axis first
    a.shape.push_back(D);
    a.strides.push_back(1);
  }
  a.shape.push_back(levels_[L].nblocks);
  a.strides.push_back(3 * Shape::interior);
  for (int k = 0, s = 3; k < D; ++k, s *= kB) {
    a.shape.push_back(kB);
    a.strides.push_back(s);
  }
  return a;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::locate(const std::vector<std::array<int, 3>>& cells,
    int level, const char* what) const -> std::vector<WhereView> {
  require_built(what);
  const auto n = grid(level);
  std::vector<std::vector<std::array<int, 3>>> found(num_levels());
  std::vector<std::map<std::array<int, 3>, int>> index(num_levels());
  for (int L = 0; L < num_levels(); ++L)
    levels_[L].for_each_place([&](const auto& c, int b) { index[L][c] = b; });
  for (std::size_t k = 0; k < cells.size(); ++k) {
    const auto& c = cells[k];
    for (int d = 0; d < 3; ++d)
      if (c[d] < 0 || c[d] >= n[d])
        throw std::out_of_range(std::string("lattiflow::") + what + ": cell (" +
                                std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " +
                                std::to_string(c[2]) + ") is outside the level-" +
                                std::to_string(level) + " grid");
    bool hit = false;
    for (int L = 0; L < num_levels() && !hit; ++L) {
      std::array<int, 3> g{0, 0, 0}, blk{0, 0, 0}, x{0, 0, 0};
      for (int d = 0; d < D; ++d) {  // the level-L cell holding the centre of cell c
        g[d] = L <= level ? c[d] >> (level - L) : (c[d] << (L - level)) + (1 << (L - level - 1));
        blk[d] = g[d] / kB;
        x[d] = g[d] - blk[d] * kB;
      }
      const auto it = index[L].find(blk);
      if (it == index[L].end()) continue;
      found[L].push_back({int(k), Shape::index(x[0], x[1], x[2]), it->second});
      hit = true;
    }
  }
  std::vector<WhereView> out(num_levels());
  for (int L = 0; L < num_levels(); ++L) {
    out[L] = WhereView("lattiflow::probe_cells", found[L].size());
    Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        h(found[L].empty() ? nullptr : found[L][0].data(), found[L].size());
    Kokkos::deep_copy(out[L], h);
  }
  return out;
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::to_host(const ProbeView& out) {
  std::vector<double> res(out.size());
  Kokkos::deep_copy(Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        res.data(), out.extent(0), out.extent(1), out.extent(2)),
                    out);
  return res;
}

template <class S, class Exec, class Real, int B>
template <class Fn>
void RefinedKokkosSolver<S, Exec, Real, B>::for_each_sample(int L, int M, Fn&& fn) const {
  const auto n = grid(M);
  levels_[L].for_each_place([&](const std::array<int, 3>& at, int b) {
    for (int r = 0; r < Shape::interior; ++r) {
      int x, y, z;
      Shape::coords(r, x, y, z);
      const std::array<int, 3> g = {at[0] * kB + x, at[1] * kB + y, at[2] * kB + z};
      if (L >= M) {
        const int s = L - M;
        const std::size_t o =
            (std::size_t(g[0] >> s) * n[1] + (g[1] >> s)) * n[2] + (D == 3 ? g[2] >> s : 0);
        fn(b, r, o, std::ldexp(1.0, -D * s));
      } else {
        const int s = M - L, m = 1 << s;
        for (int k = 0; k < (D == 3 ? m : 1); ++k)
          for (int j = 0; j < m; ++j)
            for (int i = 0; i < m; ++i) {
              const std::size_t o = (std::size_t((g[0] << s) + i) * n[1] + ((g[1] << s) + j)) *
                                        n[2] +
                                    (D == 3 ? (g[2] << s) + k : 0);
              fn(b, r, o, 1.0);
            }
      }
    }
  });
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::sample(int M, int what) const {
  require_built(what == 0 ? "density" : what == 1 ? "velocity" : "scalar");
  const auto n = grid(M);
  const std::size_t N = std::size_t(n[0]) * n[1] * n[2];
  const int nc = what == 1 ? D : 1;
  std::vector<double> out(N * nc, 0.0);
  const bool mean = has_boundaries_ && M < num_levels() - 1;  // some cells cover finer ones
  std::vector<HostValues> ids;
  std::vector<char> fluid(mean ? N : 0, 0);
  std::vector<double> part(mean ? N : 0, 0.0);
  for (int L = 0; mean && L < num_levels(); ++L) {
    ids.push_back(block_values(L, kCellId));
    for_each_sample(L, M, [&](int b, int r, std::size_t o, double) {
      if (!is_boundary(CellId(ids[L](b, r, 0)))) fluid[o] = 1;
    });
  }
  for (int L = 0; L < num_levels(); ++L) {
    const auto hd = block_values(L, what);
    for_each_sample(L, M, [&](int b, int r, std::size_t o, double wgt) {
      if (mean) {
        if (fluid[o] && is_boundary(CellId(ids[L](b, r, 0)))) return;
        part[o] += wgt;
      }
      for (int c = 0; c < nc; ++c) out[c * N + o] += wgt * hd(b, r, c);
    });
  }
  for (std::size_t o = 0; o < part.size(); ++o)
    if (part[o] > 0.0 && part[o] != 1.0)
      for (int c = 0; c < nc; ++c) out[c * N + o] /= part[o];
  return out;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::level_box(int L) const -> LevelBox {
  require_built("level_box");
  if (L < 0 || L >= num_levels())
    throw std::out_of_range("lattiflow::level_box: level " + std::to_string(L) + " out of range");
  const Level& l = levels_[L];
  LevelBox box;
  if (l.coords.empty()) return box;  // refined everywhere
  std::array<int, 3> hi{0, 0, 0};
  box.lo = {INT_MAX, INT_MAX, D == 3 ? INT_MAX : 0};
  l.for_each_place([&](const std::array<int, 3>& c, int) {
    for (int d = 0; d < D; ++d) {
      box.lo[d] = std::min(box.lo[d], c[d] * kB);
      hi[d] = std::max(hi[d], (c[d] + 1) * kB);
    }
  });
  for (int d = 0; d < 3; ++d) box.n[d] = d < D ? hi[d] - box.lo[d] : 1;
  box.owned.assign(std::size_t(box.n[0]) * box.n[1] * box.n[2], 0);
  for_each_box_cell(L, box, [&](int, int, std::size_t o) { box.owned[o] = 1; });
  return box;
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::level_values(int L, int field) const {
  if (field >= kScalar) {
    no_two_fluids("scalar");
    info(field - kScalar, "level_values");
  }
  const LevelBox box = level_box(L);
  const std::size_t N = box.owned.size();
  const int nc = field == kVelocity ? D : 1;
  std::vector<double> out(N * nc, 0.0);
  const auto hd = block_values(L, field);
  for_each_box_cell(L, box, [&](int b, int r, std::size_t o) {
    for (int c = 0; c < nc; ++c) out[c * N + o] = hd(b, r, c);
  });
  return out;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::block_values(int L, int what) const -> HostValues {
  const Level& l = levels_[L];
  ValuesView d("lattiflow::refined_sample", l.nblocks, Shape::interior, 3);
  values_on_device(L, what, d);
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::values_on_device(int L, int what,
    const ValuesView& d) const {
  if (what == kViscosity) return viscosity_values(L, d);
  if (what == kWater) return ice_values(L, -1, d);
  if (what <= kMelting) return melting_values(L, CellId(kMelting - what), d);
  if (two_.on && what >= 0) return phase_values(L, what, d);
  {
    const Level& l = levels_[L];
    const FView g = l.cur;
    const FlagView f = l.flags;
    const TableView t = table_;
    // The force of the last step (state_force_), buoyancy included.
    const ScalarsT sc = scalars_for(L, true, true);
    const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
    const int s = what - 2;
    const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
    const FView h = s >= 0 ? l.sc[s].h : FView();
    const auto ib = ibm_.field(L);
    const SrcT src = sources(L, true);  // the sponge of the last step
    const FView bc_u = l.bc_u;
    Kokkos::parallel_for(
        "lattiflow::refined_sample", Policy(0, Shape::interior * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior, r = idx - b * Shape::interior;
          int x, y, z;
          Shape::coords(r, x, y, z);
          double v[3] = {0, 0, 0};
          block_cell_values<S, SS>(g, h, f, t, sc, fx, fy, fz, nu, lv, what,
                                   Shape::index(x, y, z), b, v, ib, src);
          if (what == 1) profile_velocity(t, f, bc_u, Shape::index(x, y, z), b, v);
          for (int a = 0; a < 3; ++a) d(b, r, a) = v[a];
        });
    if (is_ice(s) || is_ice_salt(s)) ice_values(L, s, d);
  }
}

template <class S, class Exec, class Real, int B>
int RefinedKokkosSolver<S, Exec, Real, B>::field_index(const std::string& name) const {
  if (name == "viscosity") return kViscosity;
  if (name == "density") return 0;
  if (name == "velocity") return 1;
  if (two_.on && (name == "phase" || name == "pressure")) return name == "phase" ? 2 : 3;
  if (name != "scalar" && name.rfind("scalar:", 0) != 0) return -1;
  char* end = nullptr;
  const std::string digits = name == "scalar" ? "0" : name.substr(7);
  const long s = std::strtol(digits.c_str(), &end, 10);
  if (digits.empty() || *end != '\0')
    throw std::invalid_argument("lattiflow: bad scalar name '" + name + "' (use scalar:<index>)");
  no_two_fluids("scalar");
  info(int(s), name.c_str());
  return 2 + int(s);
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::grid_ids(int M) const -> GridIds {
  GridIds ids;
  for (int L = 0; L < num_levels(); ++L) ids.block.push_back(block_values(L, kCellId));
  for (int k = 0; k <= M; ++k) {
    const auto n = grid(k);
    std::vector<int> id(std::size_t(n[0]) * n[1] * n[2], -1);
    for (int L = k; L < num_levels(); ++L)
      for_each_sample(L, k, [&](int b, int r, std::size_t o, double) {
        const CellId own = CellId(ids.block[L](b, r, 0));
        if (id[o] < 0 || (is_boundary(CellId(id[o])) && !is_boundary(own))) id[o] = own;
      });
    for_each_coarse(n, [&](std::size_t o, std::size_t parent, const int*) {
      if (id[o] < 0) id[o] = ids.grid[k - 1][parent];
    });
    ids.grid.emplace_back(id.begin(), id.end());
  }
  return ids;
}

template <class S, class Exec, class Real, int B>
template <class Fn>
void RefinedKokkosSolver<S, Exec, Real, B>::for_each_coarse(const std::array<int, 3>& n, Fn&& fn) {
  const std::size_t ny = n[1] / 2, nz = D == 3 ? n[2] / 2 : 1;
  std::size_t o = 0;
  for (int x = 0; x < n[0]; ++x)
    for (int y = 0; y < n[1]; ++y)
      for (int z = 0; z < n[2]; ++z, ++o) {
        const int c[3] = {x, y, z};
        fn(o, (std::size_t(x / 2) * ny + y / 2) * nz + (D == 3 ? z / 2 : 0), c);
      }
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::resample(int M, const GridIds& ids,
    const std::vector<HostValues>& v,
    int nc) const {
  std::vector<double> coarse, out;
  for (int k = 0; k <= M; ++k) {
    const auto n = grid(k);
    const std::size_t N = std::size_t(n[0]) * n[1] * n[2];
    out.assign(N * nc, 0.0);
    std::vector<double> part(N, 0.0);
    for (int L = k; L < num_levels(); ++L)
      for_each_sample(L, k, [&](int b, int r, std::size_t o, double wgt) {
        if (is_boundary(CellId(ids.block[L](b, r, 0))) && !is_boundary(ids.grid[k][o])) return;
        part[o] += wgt;
        for (int c = 0; c < nc; ++c) out[c * N + o] += wgt * v[L](b, r, c);
      });
    for (std::size_t o = 0; o < N; ++o)
      if (part[o] > 0.0 && part[o] != 1.0)
        for (int c = 0; c < nc; ++c) out[c * N + o] /= part[o];
    if (k > 0) {
      GridExt g;
      const auto nh = grid(k - 1);
      for (int a = 0; a < 3; ++a) g.n[a] = nh[a];
      const Kokkos::View<const double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          cv(coarse.data(), nc, nh[0], nh[1], nh[2]);
      const Kokkos::View<const CellId***, Kokkos::LayoutRight, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          flags(ids.grid[k - 1].data(), nh[0], nh[1], nh[2]);
      for_each_coarse(n, [&](std::size_t o, std::size_t parent, const int* x) {
        if (part[o] > 0.0) return;
        const int p[3] = {x[0] / 2, x[1] / 2, D == 3 ? x[2] / 2 : 0};
        const bool fluid = !is_boundary(ids.grid[k - 1][parent]);
        for (int c = 0; c < nc; ++c) {
          double value = cv(c, p[0], p[1], p[2]);
          for (int a = 0; fluid && a < D; ++a)
            value += (x[a] % 2 ? 0.25 : -0.25) * d1(cv, c, flags, g, p[0], p[1], p[2], a);
          out[c * N + o] = value;
        }
      });
    }
    coarse = out;
  }
  return out;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::level_post(int M,
    const char* what) const -> LevelPost<Exec> {
  require_built(what);
  const auto ids = std::make_shared<const GridIds>(grid_ids(M));
  LevelPostSetup p;
  p.dim = D;
  p.n = grid(M);
  p.cells_per_unit = std::ldexp(1.0, M);
  p.viscosity = (cfg_.tau - 0.5) / 3.0;
  p.viscosity_per_cell = has_viscosity();
  p.gravity = gravity_;
  for (const ScalarInfo& sc : scalars_) {
    p.diffusivity.push_back(sc.diffusivity);
    p.expansion.push_back(sc.expansion);
    p.reference.push_back(sc.reference);
  }
  for (int s = 0; s < int(scalars_.size()); ++s) {
    p.value_wall.emplace_back();
    for (int id = 0; id < kMaxBoundaryIds; ++id)
      p.value_wall.back().push_back(table_host_(id).scalar_type[s] == kScValue);
  }
  p.ids = ids->grid[M];
  for (int id = 0; id < kMaxBoundaryIds; ++id) p.types.push_back(int(table_host_(id).type));
  p.source = [this, M, ids](const std::string& name, HostField& out) {
    const bool avg = name.rfind("avg:", 0) == 0, rms = name.rfind("rms:", 0) == 0;
    if (name == "cov:velocity:velocity") {
      out = covariance(M, *ids, "velocity", "velocity");
      return true;
    }
    if (avg || rms) {
      out = average(M, *ids, name.substr(4), rms);
      return true;
    }
    const int what = field_index(name);
    if (what < 0 && what != kViscosity) return false;
    std::vector<HostValues> v;
    for (int L = 0; L < num_levels(); ++L) v.push_back(block_values(L, what));
    out.values = resample(M, *ids, v, what == 1 ? D : 1);
    if (what == 1) out.comp = {D};
    return true;
  };
  return LevelPost<Exec>(std::move(p));
}

template <class S, class Exec, class Real, int B>
int RefinedKokkosSolver<S, Exec, Real, B>::averaged_field(const std::string& name,
    const char* what) const {
  if (avg_.samples == 0)
    throw std::logic_error(std::string("lattiflow::") + what +
                           ": no samples yet (start_averaging, then run)");
  for (int k = 0; k < int(avg_.fields.size()); ++k)
    if (avg_.fields[k] == name) return k;
  throw std::invalid_argument(std::string("lattiflow::") + what + ": '" + name +
                              "' is not averaged (see start_averaging)");
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::accumulate_average() {
  for (int L = 0; L < num_levels(); ++L) {
    const auto& s = avg_.levels[L];
    const ValuesView d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::avg_sample"),
                       levels_[L].nblocks, Shape::interior, 3);
    const AvgView work = s.work;
    for (int k = 0; k < int(avg_.fields.size()); ++k) {
      const bool pressure = avg_.fields[k] == "pressure";
      const int what = pressure ? 0 : field_index(avg_.fields[k]);
      const int off = avg_.offset[k], nc = what == 1 ? D : 1;
      values_on_device(L, what, d);
      Kokkos::parallel_for(
          "lattiflow::avg_sample", Policy(0, Shape::interior * levels_[L].nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::interior, r = idx - b * Shape::interior;
            for (int c = 0; c < nc; ++c)
              work(off + c, b, r, 0) = pressure ? (d(b, r, c) - 1.0) / 3.0 : d(b, r, c);
          });
    }
    if (avg_.samples == 0) Kokkos::deep_copy(s.shift, s.work);
    accumulate_samples<Exec>(s.work, s.shift, s.sum1, s.sum2, avg_.products);
  }
  ++avg_.samples;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::advance_sampled(int steps) {
  if (follow_.rule.every > 0) {  // no averages with it
    advance_following(steps);
    return;
  }
  if (!avg_.on) {
    advance(steps);
    return;
  }
  while (steps > 0) {
    const int k = std::min(steps, avg_.every - avg_.phase);
    advance(k);
    steps -= k;
    avg_.phase += k;
    if (avg_.phase == avg_.every) {
      accumulate_average();
      avg_.phase = 0;
    }
  }
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::average(int M, const GridIds& ids,
    const std::string& name, bool rms) const -> HostField {
  const int k = averaged_field(name, rms ? "time_rms" : "time_average");
  if (rms) need_products("time_rms");
  const int off = avg_.offset[k], nk = avg_.nk, nc = name == "velocity" ? D : 1;
  const double inv = 1.0 / double(avg_.samples);
  std::vector<HostValues> v;
  for (int L = 0; L < num_levels(); ++L) {
    const AvgView s1 = avg_.levels[L].sum1, s2 = avg_.levels[L].sum2, sh = avg_.levels[L].shift;
    const ValuesView d("lattiflow::time_average", levels_[L].nblocks, Shape::interior, nc);
    Kokkos::parallel_for(
        "lattiflow::time_average", Policy(0, Shape::interior * levels_[L].nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior, r = idx - b * Shape::interior;
          for (int c = 0; c < nc; ++c) {
            const double m = s1(off + c, b, r, 0) * inv;
            if (rms) {
              const double var = s2(pair_index(off + c, off + c, nk), b, r, 0) * inv - m * m;
              d(b, r, c) = Kokkos::sqrt(var > 0.0 ? var : 0.0);
            } else {
              d(b, r, c) = sh(off + c, b, r, 0) + m;
            }
          }
        });
    v.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d));
  }
  HostField out;
  out.values = resample(M, ids, v, nc);
  if (rms)  // the slopes of resample() may take a value near zero below it
    for (double& x : out.values) x = std::max(x, 0.0);
  if (name == "velocity") out.comp = {D};
  return out;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::covariance(int M, const GridIds& ids,
    const std::string& a, const std::string& b) const -> HostField {
  const int ka = averaged_field(a, "time_covariance"), kb = averaged_field(b, "time_covariance");
  need_products("time_covariance");
  const int oa = avg_.offset[ka], ob = avg_.offset[kb], nk = avg_.nk;
  const int na = a == "velocity" ? D : 1, nb = b == "velocity" ? D : 1;
  const double inv = 1.0 / double(avg_.samples);
  std::vector<HostValues> v;
  for (int L = 0; L < num_levels(); ++L) {
    const AvgView s1 = avg_.levels[L].sum1, s2 = avg_.levels[L].sum2;
    const ValuesView d("lattiflow::time_covariance", levels_[L].nblocks, Shape::interior, na * nb);
    Kokkos::parallel_for(
        "lattiflow::time_covariance", Policy(0, Shape::interior * levels_[L].nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int blk = idx / Shape::interior, r = idx - blk * Shape::interior;
          for (int i = 0; i < na; ++i)
            for (int j = 0; j < nb; ++j)
              d(blk, r, i * nb + j) = s2(pair_index(oa + i, ob + j, nk), blk, r, 0) * inv -
                                      s1(oa + i, blk, r, 0) * inv * s1(ob + j, blk, r, 0) * inv;
        });
    v.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d));
  }
  HostField out;
  out.values = resample(M, ids, v, na * nb);
  if (a == "velocity") out.comp.push_back(D);
  if (b == "velocity") out.comp.push_back(D);
  return out;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::record_probes(const std::vector<WhereView>& where,
    const ProbeView& out,
    int sample) const {
  for (int L = 0; L < num_levels(); ++L) {
    if (where[L].extent(0) == 0) continue;
    const Level& l = levels_[L];
    const WhereView c = where[L];
    const auto o = Kokkos::subview(out, sample, Kokkos::ALL, Kokkos::ALL);
    const FView g = l.cur, none;
    const FlagView f = l.flags;
    const TableView t = table_;
    // The force of the last step (state_force_), buoyancy included.
    const ScalarsT sc = scalars_for(L, true, true);
    const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
    const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
    const int ns = int(l.sc.size());
    Kokkos::Array<FView, kMaxScalars> hs;
    for (int s = 0; s < ns; ++s) hs[s] = l.sc[s].h;
    const auto ib = ibm_.field(L);
    const SrcT src = sources(L, true);  // the sponge of the last step
    const FView bc_u = l.bc_u;
    Kokkos::parallel_for(
        "lattiflow::refined_probes", Kokkos::RangePolicy<Exec>(0, c.extent(0)),
        KOKKOS_LAMBDA(const int j) {
          const int k = c(j, 0), p = c(j, 1), b = c(j, 2);
          double v[3] = {0, 0, 0};
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, v);
          o(k, 0) = v[0];
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, src);
          profile_velocity(t, f, bc_u, p, b, v);
          for (int a = 0; a < D; ++a) o(k, 1 + a) = v[a];
          for (int s = 0; s < ns; ++s) {
            block_cell_values<S, SS>(g, hs[s], f, t, sc, fx, fy, fz, nu, lv, 2 + s, p, b, v,
                                     NoIbmField{}, src);
            o(k, 1 + D + s) = v[0];
          }
        });
  }
}

template <class S, class Exec, class Real, int B>
template <class Fn>
void RefinedKokkosSolver<S, Exec, Real, B>::for_each_box_cell(int L, const LevelBox& box,
    Fn&& fn) const {
  levels_[L].for_each_place([&](const std::array<int, 3>& at, int b) {
    for (int r = 0; r < Shape::interior; ++r) {
      int x, y, z;
      Shape::coords(r, x, y, z);
      const int g[3] = {at[0] * kB + x - box.lo[0], at[1] * kB + y - box.lo[1],
                        D == 3 ? at[2] * kB + z - box.lo[2] : 0};
      fn(b, r, (std::size_t(g[0]) * box.n[1] + g[1]) * box.n[2] + g[2]);
    }
  });
}

}  // namespace lattiflow::detail
