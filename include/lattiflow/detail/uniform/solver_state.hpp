// KokkosSolver: populations, restart and checkpoints.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::populations(int which) const {
  if (which >= 0) no_populations(which, "populations");
  const FView& src = which < 0 ? f_ : field(which, "populations").h;
  const int q = int(src.extent(3));
  std::vector<double> out(std::size_t(cells_) * q);
  PopsView d("lattiflow::pops", cfg_.nx, cfg_.ny, cfg_.nz, q);
  copy_populations<Exec>(d, src);
  Kokkos::fence();
  Kokkos::deep_copy(HostPops(out.data(), cfg_.nx, cfg_.ny, cfg_.nz, q), d);
  return out;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_populations(const std::vector<double>& values, int which) {
  if (which >= 0) no_populations(which, "set_populations");
  if (which >= 0 && any_reaction())
    throw std::logic_error("lattiflow::set_populations: not for a scalar while a reaction is set "
                           "(set_reaction)");
  FView dst = which < 0 ? f_ : field(which, "set_populations").h;
  const int q = int(dst.extent(3));
  if (values.size() != std::size_t(cells_) * q)
    throw std::invalid_argument("lattiflow::set_populations: got " +
                                std::to_string(values.size()) + " values, expected nx*ny*nz*" +
                                std::to_string(q));
  HostPops h(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz, q);
  auto d = Kokkos::create_mirror_view_and_copy(Mem(), h);
  copy_populations<Exec>(dst, d);
  if (which < 0) mark_state(), shear_known_ = force_prev_known_ = false;  // the outputs read f* with the force set now
  if (which >= 0 && source_on(which)) {  // sum_i h_i = C + Q/2
    with_output_forcing([&](const auto& F) {
      scalar_from_populations<S, SS, Exec>(dst, scalars_[which].c, f_, flags_, table_,
                                           F, state_viscosity_, sources(), which);
    });
  } else if (which >= 0) {
    // The buoyancy force reads C from the previous step; C = sum_i h_i of the
    // populations entering this step (collision conserves the sum).
    auto c = scalars_[which].c;
    Kokkos::parallel_for(
        "lattiflow::scalar_from_populations",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          Real s = 0;
          for (int i = 0; i < q; ++i) s += dst(x, y, z, i);
          c(x, y, z) = s;
        });
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::fv_state(int s) const {
  const ScalarField& sc = fv_field(s, "fv_state");
  if (sc.fine.data()) throw std::logic_error("lattiflow::fv_state: not for a scalar on finer cells (finer of add_scalar)");
  std::vector<double> out(2 * std::size_t(cells_));
  ScalarView d("lattiflow::fv_state", cfg_.nx, cfg_.ny, cfg_.nz);
  for (int k = 0; k < 2; ++k) {
    compute_scalar<SS, Exec>(sc.h, flags_, table_, d, s, k == 1 && sc.have_prev ? sc.c_prev : sc.c);
    Kokkos::deep_copy(HostScalar(out.data() + k * std::size_t(cells_), cfg_.nx, cfg_.ny, cfg_.nz),
                      d);
  }
  return out;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_fv_state(const std::vector<double>& values, int s) {
  ScalarField& sc = fv_field(s, "set_fv_state");
  if (sc.fine.data()) throw std::logic_error("lattiflow::set_fv_state: not for a scalar on finer cells (finer of add_scalar)");
  if (values.size() != 2 * std::size_t(cells_))
    throw std::invalid_argument("lattiflow::set_fv_state: got " + std::to_string(values.size()) +
                                " values, expected 2*nx*ny*nz = " + std::to_string(2 * cells_));
  Kokkos::deep_copy(sc.c, to_cells(values.data(), "lattiflow::fv_state"));
  Kokkos::deep_copy(sc.c_prev, to_cells(values.data() + cells_, "lattiflow::fv_state"));
  fv_reset_midpoint(sc);  // the buoyancy that the outputs see, as set_scalar
  sc.have_prev = true;
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_fv_last_window(int steps) {
  if (steps < 1)
    throw std::invalid_argument("lattiflow::set_fv_last_window: steps must be >= 1 (got " +
                                std::to_string(steps) + ")");
  fv_m_prev_ = steps;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_fv_window(int steps) {
  if (steps < 0)
    throw std::invalid_argument("lattiflow::set_fv_window: steps must be >= 0, 0 for a window "
                                "chosen from the flow (got " + std::to_string(steps) + ")");
  fv_fixed_ = steps;
}

template <class S, class Exec, class Real>
int KokkosSolver<S, Exec, Real>::fv_adaptive_window(bool margin) {
  if (!any_fv())
    throw std::logic_error("lattiflow::fv_adaptive_window: the solver has no finite-volume "
                           "scalar (add_scalar with ScalarScheme::Weno5, Muscl, ...)");
  return fv_start(false, margin);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_tau(double tau) {
  if (!(tau > 0.5))
    throw std::invalid_argument("lattiflow::set_tau: tau must be > 0.5 (got " +
                                std::to_string(tau) + ")");
  cfg_.tau = tau;
  omega_ = Real(1.0 / tau);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_scalar_diffusivity(int s, double diffusivity) {
  if (!(diffusivity > 0.0))
    throw std::invalid_argument("lattiflow::set_scalar_diffusivity: diffusivity must be > 0");
  ScalarField& sc = field(s, "set_scalar_diffusivity");
  if (sc.fv) fv_check_diffusivity(diffusivity, "set_scalar_diffusivity");
  sc.diffusivity = diffusivity;
  sc.omega = Real(1.0 / (diffusivity / SS::cs2 + 0.5));
  sadj_.clear_field(s);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::check_checkpoint() const {
  no_fv_scalars("save_checkpoint", "checkpoints");
  if (pm_.active())
    throw std::logic_error("lattiflow::save_checkpoint: a checkpoint does not hold the position of "
                           "a moving porous shape yet; save populations() and body_position() instead");
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::save_checkpoint(const std::string& path) const {
  check_checkpoint();
  Kokkos::fence();
  CheckpointWriter w(path);
  const std::vector<index_t> bc = boundary_cells();
  checkpoint_header(w, "regular", lattice_name(S::dim, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                    precision_name(sizeof(Real)), 1);
  w.header("scalars", static_cast<long long>(scalars_.size()));
  w.header("phase field", !phase_on_ ? "off" : phase_volumes() ? "weno5" : "on");
  if (has_viscosity()) w.header("viscosity", "formula");
  if (has_force_formula()) w.header("body force", "formula");
  if (tracers_.any()) w.header("particles", tracers_.summary());
  if (ice_.on) w.header("ice", "on");  // the cells that are ice change: they are in the file
  else w.header("boundary cells", static_cast<long long>(bc.size()));
  w.header("immersed bodies", static_cast<long long>(ibm_.size()));
  w.header("IBM markers", static_cast<long long>(ib_pos_.extent(0)));
  w.value(std::int64_t(time_step_));
  if (ice_.on) write_view(w, flags_), write_view(w, ice_.phi);
  save_buffers(w, f_, f_next_, bc);
  w.array(state_forcing_.f, 3);  // the force of the last step (output_forcing())
  w.value(state_forcing_.n);
  w.array(&state_forcing_.b[0][0], std::size_t(kMaxScalars) * 3);
  for (const ScalarField& sc : scalars_) {
    save_buffers(w, sc.h, sc.h_next, bc);
    write_view(w, sc.c);
  }
  if (has_viscosity()) w.value(int(shear_known_)), write_view(w, nu_shear_);
  if (has_force_formula()) w.value(int(force_prev_known_));
  if (has_force_formula())
    for (int k = 0; k < S::dim; ++k) write_view(w, force_field_[k]), write_view(w, force_prev_[k]), write_view(w, force_prev2_[k]);
  if (phase_on_) {
    if (!phase_volumes()) save_buffers(w, ph_h_, ph_h_next_, bc);
    write_view(w, ph_phi_);
    write_view(w, ph_p_);
    for (const CView& u : ph_u_) write_view(w, u);
    if (phase_volumes())
      for (int a = 0; a < S::dim; ++a) write_view(w, ph_s_[a]);
  }
  for (const IbmBody& b : ibm_) {
    w.value(b.s);
    w.array(b.v_last, 3);
    w.array(b.inertia, 3);
    w.array(b.dyn.x, 3);
    w.array(b.dyn.v, 3);
    w.array(b.dyn.turn, 3);
    if (b.spring) w.array(b.dyn.w, 3), w.array(&b.dyn.Q[0][0], 9);
    w.value(std::uint64_t(b.history.size()));
    w.array(b.history.data(), b.history.size());
  }
  if (!ibm_.empty()) {
    write_view(w, ib_pos_);
    write_view(w, ib_pos_used_);
    write_view(w, ib_force_);
    for (const CView& f : ib_field_) write_view(w, f);
  }
  const bool averages = avg_.sum1.data() != nullptr;
  w.value(int(averages));
  if (averages) {
    w.value(std::uint64_t(avg_.fields.size()));
    for (const std::string& f : avg_.fields) w.text(f);
    w.value(avg_.every);
    w.value(int(avg_.products));
    w.value(int(avg_.on));
    w.value(avg_.phase);
    w.value(std::int64_t(avg_.samples));
    write_view(w, avg_.shift);
    write_view(w, avg_.sum1);
    write_view(w, avg_.sum2);
  }
  tracers_.save(w);
  checkpoint_viscosity(w, viscosity());
  w.close();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::load_checkpoint(const std::string& path) {
  no_fv_scalars("load_checkpoint", "checkpoints");
  CheckpointReader r(path);
  std::vector<index_t> bc = boundary_cells();
  check_header(r, "regular", lattice_name(S::dim, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
               precision_name(sizeof(Real)), 1);
  r.expect("scalars", static_cast<long long>(scalars_.size()));
  r.expect("phase field", !phase_on_ ? "off" : phase_volumes() ? "weno5" : "on");
  if (has_viscosity()) r.expect("viscosity", "formula");
  if (has_force_formula()) r.expect("body force", "formula");
  if (tracers_.any()) r.expect("particles", tracers_.summary());
  if (ice_.on) r.expect("ice", "on");
  else r.expect("boundary cells", static_cast<long long>(bc.size()));
  r.expect("immersed bodies", static_cast<long long>(ibm_.size()));
  r.expect("IBM markers", static_cast<long long>(ib_pos_.extent(0)));
  time_step_ = flow_step_ = r.value<std::int64_t>();
  if (ice_.on) {
    read_view(r, flags_, "cells of ice");
    read_view(r, ice_.phi, "share of water");
    ids_host_ = geometry();
    ids_changed();
    bc = boundary_cells();
  }
  fluxes_.forget();
  load_buffers(r, f_, f_next_, bc, "flow populations");
  mark_state();
  r.array(state_forcing_.f, 3, "force of the last step");
  state_forcing_.n = r.value<int>();
  r.array(&state_forcing_.b[0][0], std::size_t(kMaxScalars) * 3, "buoyancy of the last step");
  for (ScalarField& sc : scalars_) {
    load_buffers(r, sc.h, sc.h_next, bc, "scalar populations");
    read_view(r, sc.c, "scalar values");
  }
  if (has_viscosity()) shear_known_ = r.value<int>() != 0, read_view(r, nu_shear_, "shear rate");
  if (has_force_formula()) force_prev_known_ = r.value<int>() != 0;
  if (has_force_formula())
    for (int k = 0; k < S::dim; ++k)
      read_view(r, force_field_[k], "body force"), read_view(r, force_prev_[k], "body force"),
          read_view(r, force_prev2_[k], "body force");
  fill_sources(double(time_step_));
  if (phase_on_) {
    if (!phase_volumes()) load_buffers(r, ph_h_, ph_h_next_, bc, "phase-field populations");
    read_view(r, ph_phi_, "phase field");
    read_view(r, ph_p_, "pressure");
    for (const CView& u : ph_u_) read_view(r, u, "velocity");
    if (phase_volumes())
      for (int a = 0; a < S::dim; ++a) read_view(r, ph_s_[a], "sharpening of the interface");
  }
  for (std::size_t k = 0; k < ibm_.size(); ++k) {
    IbmBody& b = ibm_[k];
    b.s = r.value<BodyState>();
    r.array(b.v_last, 3, "body velocity");
    r.array(b.inertia, 3, "body inertia");
    r.array(b.dyn.x, 3, "spring displacement");
    r.array(b.dyn.v, 3, "spring velocity");
    r.array(b.dyn.turn, 3, "body rotation");
    if (b.spring) r.array(b.dyn.w, 3, "spring angular velocity"), r.array(&b.dyn.Q[0][0], 9, "body rotation");
    b.history.resize(std::size_t(r.value<std::uint64_t>()));
    r.array(b.history.data(), b.history.size(), "body history");
    ib_state_host_(k) = b.s;
  }
  if (!ibm_.empty()) {
    Kokkos::deep_copy(ib_state_, ib_state_host_);
    read_view(r, ib_pos_, "IBM marker positions");
    read_view(r, ib_pos_used_, "IBM marker positions");
    read_view(r, ib_force_, "IBM marker forces");
    for (const CView& f : ib_field_) read_view(r, f, "IBM force field");
  }
  if (r.value<int>() != 0) {  // running averages: as in the run that wrote the file
    std::vector<std::string> fields(std::size_t(r.value<std::uint64_t>()));
    for (std::string& f : fields) f = r.text();
    const int every = r.value<int>();
    const bool products = r.value<int>() != 0;
    start_averaging(fields, every, products);
    avg_.on = r.value<int>() != 0;
    avg_.phase = r.value<int>();
    avg_.samples = r.value<std::int64_t>();
    read_view(r, avg_.shift, "averages (first sample)");
    read_view(r, avg_.sum1, "averages (sums)");
    read_view(r, avg_.sum2, "averages (sums of products)");
  } else {
    reset_averaging();  // the samples taken so far are of another history (as RefinedSolver)
  }
  tracers_.load(r);
  Kokkos::fence();
}

template <class S, class Exec, class Real>
std::vector<index_t> KokkosSolver<S, Exec, Real>::boundary_cells() const {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), flags_);
  std::vector<index_t> out;
  for (int x = 0; x < cfg_.nx; ++x)
    for (int y = 0; y < cfg_.ny; ++y)
      for (int z = 0; z < cfg_.nz; ++z)
        if (is_boundary(h(x, y, z))) out.push_back((index_t(x) * cfg_.ny + y) * cfg_.nz + z);
  return out;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::save_buffers(CheckpointWriter& w, const FView& in, const FView& out,
    const std::vector<index_t>& bc) const {
  write_view(w, in);
  const int q = int(out.extent(3));
  std::vector<Real> v(bc.size() * q);
  if (!bc.empty()) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    for (std::size_t k = 0; k < bc.size(); ++k) {
      const int z = bc[k] % cfg_.nz, y = bc[k] / cfg_.nz % cfg_.ny, x = bc[k] / cfg_.nz / cfg_.ny;
      for (int i = 0; i < q; ++i) v[k * q + i] = h(x, y, z, i);
    }
  }
  w.array(v.data(), v.size());
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::load_buffers(CheckpointReader& r, const FView& in, const FView& out,
    const std::vector<index_t>& bc, const std::string& what) {
  read_view(r, in, what);
  const int q = int(out.extent(3));
  std::vector<Real> v(bc.size() * q);
  r.array(v.data(), v.size(), what + " in boundary cells");
  Kokkos::deep_copy(out, in);
  if (bc.empty()) return;
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (std::size_t k = 0; k < bc.size(); ++k) {
    const int z = bc[k] % cfg_.nz, y = bc[k] / cfg_.nz % cfg_.ny, x = bc[k] / cfg_.nz / cfg_.ny;
    for (int i = 0; i < q; ++i) h(x, y, z, i) = v[k * q + i];
  }
  Kokkos::deep_copy(out, h);
}

}  // namespace lattiflow::detail
