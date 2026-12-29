// KokkosSolver: outputs, probes, derived fields and time averages.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::density() const {
  std::vector<double> out(static_cast<std::size_t>(cells_));
  ScalarView d_rho("lattiflow::rho", cfg_.nx, cfg_.ny, cfg_.nz);
  if (phase_on_)
    phase_outputs(ScalarView(), d_rho, ScalarView(), VectorView());
  else
    with_output_forcing([&](const auto& F) {
      compute_moments<S, Exec>(f_, flags_, table_, F, d_rho, VectorView(), state_viscosity_);
    });
  Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d_rho);
  return out;
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::velocity() const {
  std::vector<double> out(static_cast<std::size_t>(cells_) * S::dim);
  VectorView d_u("lattiflow::u", S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
  if (phase_on_)
    phase_outputs(ScalarView(), ScalarView(), ScalarView(), d_u);
  else
    with_output_forcing([&](const auto& F) {
      compute_moments<S, Exec>(f_, flags_, table_, F, ScalarView(), d_u, state_viscosity_,
                                bc_u_);
    });
  adj_.fix_velocity(d_u, flags_, cfg_);
  Kokkos::deep_copy(HostVector(out.data(), S::dim, cfg_.nx, cfg_.ny, cfg_.nz), d_u);
  return out;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::total_mass() const {
  if (phase_on_) {  // sum of rho(phi) over fluid cells
    const std::vector<double> r = density();
    double m = 0.0;
    for (std::size_t c = 0; c < r.size(); ++c)
      if (ids_host_.empty() || !is_boundary(ids_host_[c])) m += r[c];
    return m;
  }
  return sum_populations<S, Exec>(f_, flags_);
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::device_density() -> DeviceArray {
  if (!out_rho_.data()) out_rho_ = ScalarView("lattiflow::rho_out", cfg_.nx, cfg_.ny, cfg_.nz);
  if (phase_on_)
    phase_outputs(ScalarView(), out_rho_, ScalarView(), VectorView());
  else
    with_output_forcing([&](const auto& F) {
      compute_moments<S, Exec>(f_, flags_, table_, F, out_rho_, VectorView(), state_viscosity_);
    });
  Kokkos::fence();
  return view_of(out_rho_, 64);
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::device_velocity() -> DeviceArray {
  if (!out_u_.data()) out_u_ = VectorView("lattiflow::u_out", S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
  if (phase_on_)
    phase_outputs(ScalarView(), ScalarView(), ScalarView(), out_u_);
  else
    with_output_forcing([&](const auto& F) {
      compute_moments<S, Exec>(f_, flags_, table_, F, ScalarView(), out_u_, state_viscosity_,
                                bc_u_);
    });
  adj_.fix_velocity(out_u_, flags_, cfg_);
  Kokkos::fence();
  return view_of(out_u_, 64);
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::device_scalar(int s) -> DeviceArray {
  const ScalarField& sc = field(s, "device_scalar");
  ScalarView& out = out_c_[s];
  if (!out.data()) out = ScalarView("lattiflow::scalar_out", cfg_.nx, cfg_.ny, cfg_.nz);
  compute_scalar<SS, Exec>(sc.h, flags_, table_, out, s, stored_value(s));
  temperature_in_ice(s, out);
  Kokkos::fence();
  return view_of(out, 64);
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::probe(const std::vector<std::array<int,
    3>>& cells) const {
  if (phase_on_) throw std::logic_error("lattiflow::probe: not available with a phase field");
  const CellsView d = cells_on_device(cells, "probe");
  ProbeView out("lattiflow::probes", 1, d.extent(0), probe_values());
  record_probes(d, out, 0);
  return brinkman_probes(cells, to_host(out));
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::run_probes(int steps,
    const std::vector<std::array<int, 3>>& cells,
    int every) {
  if (steps < 0) throw std::invalid_argument("lattiflow::run_probes: steps must be >= 0");
  if (every < 1) throw std::invalid_argument("lattiflow::run_probes: every must be >= 1");
  if (phase_on_) throw std::logic_error("lattiflow::run_probes: not available with a phase field");
  const CellsView d = cells_on_device(cells, "run_probes");
  const int samples = steps / every;
  ProbeView out("lattiflow::probe_series", samples, d.extent(0), probe_values());
  const FlushDenormals flush(kOnCpu<Exec>);
  Kokkos::fence();
  const SteadyTimer timer;
  for (int k = 0; k < samples; ++k) {
    advance_sampled(every);
    record_probes(d, out, k);
  }
  advance_sampled(steps - samples * every);
  Kokkos::fence();
  finish_run(steps, timer.seconds());
  return brinkman_probes(cells, to_host(out));
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::device_derived(const std::string& quantity, const FieldRef& fr,
    const PostOptions& options) -> DeviceArray {
  const Post p = derived_post(quantity, fr, options);
  RealPost& out = post_out_[quantity];
  if (!out.data() || out.extent(0) != p.v.extent(0))
    out = RealPost(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::post_out"),
                   p.v.extent(0), cfg_.nx, cfg_.ny, cfg_.nz);
  const PostView v = p.v;
  const RealPost o = out;
  Kokkos::parallel_for(
      "lattiflow::post_cast", Kokkos::RangePolicy<Exec>(0, std::int64_t(v.size())),
      KOKKOS_LAMBDA(const std::int64_t k) { o.data()[k] = Real(v.data()[k]); });
  Kokkos::fence();
  DeviceArray a = view_of(out, int(sizeof(Real) * 8));
  a.shape = full_shape(p);
  a.strides.assign(a.shape.size(), 1);
  for (int k = int(a.shape.size()) - 2; k >= 0; --k) a.strides[k] = a.strides[k + 1] * a.shape[k + 1];
  return a;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::nusselt(int s, int axis, double delta,
    double height) const -> Nusselt {
  const ScalarField& sc = field(s, "nusselt");
  no_phase("nusselt");
  no_diffusivity_field(s, "nusselt");
  check_nusselt(sc.prandtl);
  return this->nusselt_of(s, axis, delta, height);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::start_averaging(const std::vector<std::string>& fields,
    int every, bool products) {
  if (fields.empty()) throw std::invalid_argument("lattiflow::start_averaging: no fields");
  if (every < 1) throw std::invalid_argument("lattiflow::start_averaging: every must be >= 1");
  for (const auto& f : fields)
    if (f.rfind("avg:", 0) == 0 || f.rfind("rms:", 0) == 0)
      throw std::invalid_argument("lattiflow::start_averaging: cannot average '" + f + "'");
  const bool same = avg_.sum1.data() && fields == avg_.fields && every == avg_.every &&
                    products == avg_.products;
  if (!same) {
    Averaging a;
    a.fields = fields;
    a.every = every;
    a.products = products;
    for (const auto& f : fields) {
      const Post p = resolve(FieldRef(f), 1.0, "input");
      a.offset.push_back(a.nk);
      a.comps.push_back(p.comp);
      a.nk += int(p.v.extent(0));
    }
    a.work = PostView("lattiflow::avg_work", a.nk, cfg_.nx, cfg_.ny, cfg_.nz);
    a.shift = PostView("lattiflow::avg_shift", a.nk, cfg_.nx, cfg_.ny, cfg_.nz);
    a.sum1 = PostView("lattiflow::avg_sum1", a.nk, cfg_.nx, cfg_.ny, cfg_.nz);
    a.sum2 = PostView("lattiflow::avg_sum2", products ? a.nk * (a.nk + 1) / 2 : 0, cfg_.nx,
                      cfg_.ny, cfg_.nz);
    avg_ = std::move(a);
  }
  avg_.on = true;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::reset_averaging() {
  if (avg_.sum1.data()) {
    Kokkos::deep_copy(avg_.sum1, 0.0);
    Kokkos::deep_copy(avg_.sum2, 0.0);
  }
  avg_.samples = 0;
  avg_.phase = 0;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::post_info() const -> PostInfo {
  PostInfo p;
  p.dim = S::dim;
  p.n = {cfg_.nx, cfg_.ny, cfg_.nz};
  p.viscosity = viscosity();
  p.viscosity_per_cell = has_viscosity();
  p.gravity = gravity();
  for (const ScalarField& sc : scalars_) {
    p.diffusivity.push_back(sc.diffusivity);
    p.expansion.push_back(sc.expansion);
    p.reference.push_back(sc.reference);
  }
  return p;
}

template <class S, class Exec, class Real>
std::vector<char> KokkosSolver<S, Exec, Real>::value_walls(int s) const {
  std::vector<char> out;
  for (int id = 0; id < kMaxBoundaryIds; ++id)
    out.push_back(table_host_(id).scalar_type[s] == kScValue);
  return out;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::post_source(const std::string& n) const -> Post {
  const int d = S::dim;
  if (n == "velocity") {
    const PostView b = buffer(n, d);
    if (phase_on_)
      phase_outputs(ScalarView(), ScalarView(), ScalarView(), b);
    else
      with_output_forcing([&](const auto& F) {
        compute_moments<S, Exec>(f_, flags_, table_, F, ScalarView(), b, state_viscosity_,
                                 bc_u_);
      });
    adj_.fix_velocity(b, flags_, cfg_);
    return make_post(b, {d});
  }
  if (n == "phase" && phase_on_) {
    const PostView b = buffer(n, 1);
    phase_outputs(ScalarView(b.data(), cfg_.nx, cfg_.ny, cfg_.nz), ScalarView(), ScalarView(), VectorView());
    return make_post(b, {});
  }
  if (n == "density" || n == "pressure") {
    const PostView b = buffer(n, 1);
    if (phase_on_) {
      const ScalarView one(b.data(), cfg_.nx, cfg_.ny, cfg_.nz);
      phase_outputs(ScalarView(), n == "density" ? one : ScalarView(),
                    n == "pressure" ? one : ScalarView(), VectorView());
      return make_post(b, {});
    }
    with_output_forcing([&](const auto& F) {
      compute_moments<S, Exec>(f_, flags_, table_, F,
                               Kokkos::subview(b, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                               VectorView(), state_viscosity_);
    });
    if (n == "pressure")
      Kokkos::parallel_for(
          "lattiflow::pressure", Kokkos::RangePolicy<Exec>(0, std::int64_t(b.size())),
          KOKKOS_LAMBDA(std::int64_t k) { b.data()[k] = (b.data()[k] - 1.0) / 3.0; });
    return make_post(b, {});
  }
  if (n == "scalar" || n.rfind("scalar:", 0) == 0) {
    const int s = scalar_index(n);
    const ScalarField& sc = field(s, "post-processing");
    const PostView b = buffer("scalar:" + std::to_string(s), 1);
    compute_scalar<SS, Exec>(sc.h, flags_, table_,
                             Kokkos::subview(b, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), s,
                             stored_value(s));
    return make_post(b, {});
  }
  if (n == "viscosity" && has_viscosity()) {
    if (!nu_fixed_) update_viscosity();
    const CView rate = nu_rate_;
    const PostView b = buffer(n, 1);
    for_cells("lattiflow::viscosity", KOKKOS_LAMBDA(int x, int y, int z) {
      b(0, x, y, z) = (1.0 / double(rate(x, y, z)) - 0.5) / 3.0;
    });
    return make_post(b, {});
  }
  return {};
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::post_own(const std::string& q, const FieldRef& fr,
    const PostOptions& o) const -> Post {
  const int d = S::dim;
  const std::string key = "q:" + q;
  if (q == "thermal_dissipation") {
    const int s = scalar_index(fr.name.empty() ? "scalar:0" : fr.name);
    field(s, "thermal_dissipation");
    no_diffusivity_field(s, "thermal_dissipation");
  }
  if (q == "time_average" || q == "time_rms") {
    const int k = averaged_field(fr.name, q.c_str());
    const int off = avg_.offset[k], nc = int(avg_.comps[k].empty() ? 1 : product(avg_.comps[k]));
    if (q == "time_rms" && !avg_.products)
      throw std::logic_error("lattiflow::time_rms: start_averaging(..., products=true) first");
    const PostView b = buffer(key + ":" + fr.name, nc);
    const PostView s1 = avg_.sum1, s2 = avg_.sum2, sh = avg_.shift;
    const double inv = 1.0 / double(avg_.samples);
    const int nk = avg_.nk;
    const bool rms = q == "time_rms";
    for_cells("lattiflow::time_average", KOKKOS_LAMBDA(int x, int y, int z) {
      for (int c = 0; c < nc; ++c) {
        const double m = s1(off + c, x, y, z) * inv;
        if (!rms) {
          b(c, x, y, z) = sh(off + c, x, y, z) + m;
        } else {
          const double v = s2(pair_index(off + c, off + c, nk), x, y, z) * inv - m * m;
          b(c, x, y, z) = Kokkos::sqrt(v > 0.0 ? v : 0.0);
        }
      }
    });
    return make_post(b, avg_.comps[k]);
  }
  if (q == "reynolds_stress") return covariance("velocity", "velocity");
  if (q == "dissipation" || q == "wall_shear_stress" || o.method == "moments") no_phase(q);
  if ((q == "strain_rate" || q == "dissipation") && o.method == "moments") {
    if (!fr.empty())
      throw std::invalid_argument("lattiflow::" + q + ": method 'moments' is for the solver's own flow");
    if (has_viscosity())
      throw std::logic_error("lattiflow::" + q + ": method 'moments' does not support a viscosity per "
                             "cell (set_viscosity) yet; use method 'fd'");
    const PostView sr = buffer("q:strain_rate_moments", d * d);
    with_rotation(forcing(), rot_, [&](const auto& F) {
      strain_rate_moments<S, Exec>(f_, flags_, table_, F, link_row_, link_q_,
                                   1.0 / double(omega_), cfg_.smagorinsky * cfg_.smagorinsky, sr,
                                   cfg_.collision == Collision::MRT ? mrt_bulk_tau<S>() : 0.0,
                                   bc_u_, first_order());
    });
    if (q == "strain_rate") return make_post(sr, {d, d});
    const PostView b = buffer(key, 1);
    const double nu = viscosity();
    for_cells("lattiflow::dissipation_moments", KOKKOS_LAMBDA(int x, int y, int z) {
      double s = 0.0;
      for (int c = 0; c < d * d; ++c) s += sr(c, x, y, z) * sr(c, x, y, z);
      b(0, x, y, z) = 2.0 * nu * s;
    });
    return make_post(b, {});
  }
  return {};
}

template <class S, class Exec, class Real>
int KokkosSolver<S, Exec, Real>::averaged_field(const std::string& name, const char* what) const {
  if (avg_.samples == 0)
    throw std::logic_error(std::string("lattiflow::") + what + ": no samples yet (start_averaging, then run)");
  for (int k = 0; k < int(avg_.fields.size()); ++k)
    if (avg_.fields[k] == name) return k;
  throw std::invalid_argument(std::string("lattiflow::") + what + ": '" + name +
                              "' is not averaged (see start_averaging)");
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::covariance(const std::string& a, const std::string& b) const -> Post {
  const int ka = averaged_field(a, "time_covariance"), kb = averaged_field(b, "time_covariance");
  if (!avg_.products)
    throw std::logic_error("lattiflow::time_covariance: start_averaging(..., products=true) first");
  const int oa = avg_.offset[ka], ob = avg_.offset[kb];
  const int na = int(product(avg_.comps[ka])), nb = int(product(avg_.comps[kb]));
  const PostView out = buffer("q:covariance", na * nb);
  const PostView s1 = avg_.sum1, s2 = avg_.sum2;
  const double inv = 1.0 / double(avg_.samples);
  const int nk = avg_.nk;
  for_cells("lattiflow::time_covariance", KOKKOS_LAMBDA(int x, int y, int z) {
    for (int i = 0; i < na; ++i)
      for (int j = 0; j < nb; ++j)
        out(i * nb + j, x, y, z) = s2(pair_index(oa + i, ob + j, nk), x, y, z) * inv -
                                   s1(oa + i, x, y, z) * inv * s1(ob + j, x, y, z) * inv;
  });
  std::vector<std::int64_t> c = avg_.comps[ka];
  c.insert(c.end(), avg_.comps[kb].begin(), avg_.comps[kb].end());
  return make_post(out, c);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::accumulate_average() {
  for (int k = 0; k < int(avg_.fields.size()); ++k) {
    const Post p = resolve(FieldRef(avg_.fields[k]), 1.0, "input");
    const int off = avg_.offset[k];
    Kokkos::deep_copy(Kokkos::subview(avg_.work, std::make_pair(off, off + int(p.v.extent(0))),
                                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                      p.v);
  }
  if (avg_.samples == 0) Kokkos::deep_copy(avg_.shift, avg_.work);
  accumulate_samples<Exec>(avg_.work, avg_.shift, avg_.sum1, avg_.sum2, avg_.products);
  ++avg_.samples;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::advance_sampled(int steps) {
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

template <class S, class Exec, class Real>
template <class View>
auto KokkosSolver<S, Exec, Real>::view_of(const View& v, int bits) const -> DeviceArray {
  DeviceArray a;
  a.data = v.data();
  a.bits = bits;
  for (int k = 0; k < int(View::rank); ++k) {
    a.shape.push_back(std::int64_t(v.extent(k)));
    a.strides.push_back(std::int64_t(v.stride(k)));
  }
  a.gpu = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) a.device_id = Exec().cuda_device();
#endif
  return a;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::cells_on_device(const std::vector<std::array<int, 3>>& cells,
    const char* what) const -> CellsView {
  for (const auto& c : cells)
    if (c[0] < 0 || c[0] >= cfg_.nx || c[1] < 0 || c[1] >= cfg_.ny || c[2] < 0 ||
        c[2] >= cfg_.nz)
      throw std::out_of_range(std::string("lattiflow::") + what + ": cell (" +
                              std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " +
                              std::to_string(c[2]) + ") is outside the grid");
  CellsView d("lattiflow::probe_cells", cells.size());
  Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      h(cells.empty() ? nullptr : cells[0].data(), cells.size());
  Kokkos::deep_copy(d, h);
  return d;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::record_probes(const CellsView& cells, const ProbeView& out,
    int sample) const {
  Kokkos::Array<FView, kMaxScalars> h;
  Kokkos::Array<CView, kMaxScalars> stored;
  for (int s = 0; s < int(scalars_.size()); ++s) {
    h[s] = scalars_[s].h;
    stored[s] = stored_value(s);
  }
  with_output_forcing([&](const auto& F) {
    probe_cells<S, SS, Exec>(f_, h, int(scalars_.size()), flags_, table_, F,
                             state_viscosity_, cells, Kokkos::subview(out, sample, Kokkos::ALL, Kokkos::ALL),
                             stored, bc_u_);
  });
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::to_host(const ProbeView& out) {
  std::vector<double> res(out.size());
  Kokkos::deep_copy(Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        res.data(), out.extent(0), out.extent(1), out.extent(2)),
                    out);
  return res;
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::brinkman_probes(const std::vector<std::array<int,
    3>>& cells,
    std::vector<double> v) const {
  if (!adj_.state_active() || cells.empty()) return v;
  const std::vector<double> a = adj_.state_brinkman(cfg_);
  const std::size_t nv = std::size_t(probe_values());
  for (std::size_t row = 0; row < v.size() / nv; ++row) {
    const auto& c = cells[row % cells.size()];
    const std::size_t k = (std::size_t(c[0]) * cfg_.ny + c[1]) * cfg_.nz + c[2];
    if ((!ids_host_.empty() && is_boundary(ids_host_[k])) || a[k] == 0.0) continue;
    const double s = 1.0 / (1.0 - 0.5 * a[k]);
    for (int d = 0; d < S::dim; ++d) v[row * nv + 1 + d] *= s;
  }
  return v;
}

}  // namespace lattiflow::detail
