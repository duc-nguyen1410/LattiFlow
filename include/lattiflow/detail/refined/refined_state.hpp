// RefinedKokkosSolver: populations, restart and checkpoints.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::populations(int which) const {
  require_built("populations");
  if (which >= 0) no_populations(which, "populations");
  const int M = num_levels() - 1, q = which < 0 ? S::Q : SS::Q;
  const auto n = grid(M);
  std::vector<double> out(std::size_t(n[0]) * n[1] * n[2] * q);
  for (int L = 0; L <= M; ++L) {
    const Level& l = levels_[L];
    const auto g =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), which < 0 ? l.cur : l.sc[which].h);
    for_each_sample(L, M, [&](int b, int r, std::size_t o, double) {
      int x, y, z;
      Shape::coords(r, x, y, z);
      for (int i = 0; i < q; ++i) out[o * q + i] = g(Shape::index(x, y, z), i, b);
    });
  }
  return out;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_populations(const std::vector<double>& values,
    int which) {
  no_two_fluids("set_populations (use set_phase)");
  require_built("set_populations");
  if (which >= 0) no_populations(which, "set_populations");
  if (which >= 0 && reactions_on())
    throw std::logic_error("lattiflow::set_populations: not for a scalar while a reaction is set "
                           "(set_reaction)");
  const int M = num_levels() - 1, q = which < 0 ? S::Q : SS::Q;
  const auto n = grid(M);
  if (values.size() != std::size_t(n[0]) * n[1] * n[2] * q)
    throw std::invalid_argument("lattiflow::set_populations: got " +
                                std::to_string(values.size()) + " values, expected nx*ny*nz*" +
                                std::to_string(q) + " on the finest level's grid (" +
                                std::to_string(n[0]) + ", " + std::to_string(n[1]) + ", " +
                                std::to_string(n[2]) + ")");
  for (int L = 0; L <= M; ++L) {
    Level& l = levels_[L];
    const FView dst = which < 0 ? l.cur : l.sc[which].h;
    auto h = Kokkos::create_mirror_view(dst);
    const int m = 1 << (M - L), mz = D == 3 ? m : 1;
    const auto nl = grid(L);
    const double w = std::ldexp(1.0, -D * (M - L));
    for (int b = 0; b < l.nblocks; ++b)
      for (int p = 0; p < Shape::cells; ++p) {
        int c[3];
        Shape::place(p, c[0], c[1], c[2]);
        int g[3] = {0, 0, 0};
        for (int d = 0; d < D; ++d) g[d] = (l.coords[b][d] * kB + c[d] + nl[d]) % nl[d] * m;
        const auto at = [&](int i, int j, int k) {
          return &values[((std::size_t(g[0] + i) * n[1] + g[1] + j) * n[2] + g[2] + k) * q];
        };
        const double* first = at(0, 0, 0);
        for (int a = 0; a < q; ++a) {
          double mean = 0.0;  // of the differences: exact when the values are equal
          for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
              for (int k = 0; k < mz; ++k) mean += w * (at(i, j, k)[a] - first[a]);
          h(p, a, b) = Real(first[a] + mean);
        }
      }
    Kokkos::deep_copy(dst, h);
  }
  for (int L = 0; L <= M; ++L) {  // the interface records are pulled from the old buffer
    const Level& l = levels_[L];
    if (which < 0)
      Kokkos::deep_copy(l.old, l.cur);
    else
      Kokkos::deep_copy(l.sc[which].h_old, l.sc[which].h);
  }
  if (which < 0) {
    if (any_fv()) update_fv_force(false);
    force_known_ = shear_known_ = false;
    restart_ = nullptr;
    mark_state();  // the outputs read f* with the force set now
    sync_sponge_state();
    init_moments();
  } else {
    for (int L = 0; L <= M; ++L) scalar_from_populations(L, which);
    init_scalar_moments(which);
  }
}

template <class S, class Exec, class Real, int B>
std::vector<std::array<int, 3>> RefinedKokkosSolver<S, Exec, Real, B>::interface_cells(int level) const {
  const Level& l = levels_[built_level(level, "interface_cells")];
  const auto n = grid(level);
  const auto cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_cells);
  std::vector<std::array<int, 3>> out;
  for (int k : fluid_records(level)) {
    const int p = cells(k, 0), b = cells(k, 1);
    int c[3];
    Shape::place(p, c[0], c[1], c[2]);
    std::array<int, 3> g{0, 0, 0};
    for (int d = 0; d < D; ++d) g[d] = (l.coords[b][d] * kB + c[d] + n[d]) % n[d];
    out.push_back(g);
  }
  return out;
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::interface_records(int level) const {
  const Level& l = levels_[built_level(level, "interface_records")];
  const auto rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_new);
  const int nv = kMoments<D> + int(l.sc.size()) * kScalarMoments<D>;
  std::vector<double> out;
  for (int k : fluid_records(level))
    for (int j = 0; j < nv; ++j) out.push_back(rec(k, j));
  return out;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_interface_records(int level,
    const std::vector<double>& values) {
  const Level& l = levels_[built_level(level, "set_interface_records")];
  const std::vector<int> rows = fluid_records(level);
  const std::size_t nv = kMoments<D> + l.sc.size() * kScalarMoments<D>;
  if (values.size() != rows.size() * nv)
    throw std::invalid_argument("lattiflow::set_interface_records: got " +
                                std::to_string(values.size()) + " values, expected " +
                                std::to_string(rows.size()) + " cells x " + std::to_string(nv));
  const auto rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_new);
  for (std::size_t k = 0; k < rows.size(); ++k)
    for (std::size_t j = 0; j < nv; ++j) rec(rows[k], j) = Real(values[k * nv + j]);
  Kokkos::deep_copy(l.mom_new, rec);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_tau(double tau_0) {
  if (!(tau_0 > 0.5))
    throw std::invalid_argument("lattiflow::set_tau: tau must be > 0.5 (got " +
                                std::to_string(tau_0) + ")");
  cfg_.tau = tau_0;
  for (int L = 0; L < num_levels(); ++L) levels_[L].omega = Real(1.0 / tau(L));
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_scalar_diffusivity(int s, double diffusivity) {
  if (!(diffusivity > 0.0))
    throw std::invalid_argument("lattiflow::set_scalar_diffusivity: diffusivity must be > 0");
  if (info(s, "set_scalar_diffusivity").fv)
    fv_check_diffusivity(diffusivity, "set_scalar_diffusivity");
  scalars_[s].diffusivity = diffusivity;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_checkpoint() const {
  require_built("save_checkpoint");
  no_two_fluids("save_checkpoint");
  if (ibm_.any_porous())
    throw std::logic_error("lattiflow::RefinedSolver::save_checkpoint: a porous shape that moves "
                           "is not written to a checkpoint yet; run without a break, or keep the "
                           "shape at rest (no velocity, angular_velocity or spring)");
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::save_checkpoint(const std::string& path) const {
  check_checkpoint();
  Kokkos::fence();
  CheckpointWriter w(path);
  checkpoint_header(w, "refined", lattice_name(D, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                    precision_name(sizeof(Real)), 1);
  w.header("block size", B);
  if (follow_.rule.every > 0) {
    save_blocks(w);
  } else {
    w.header("levels", static_cast<long long>(levels_.size()));
    for (std::size_t L = 0; L < levels_.size(); ++L)
      w.header("blocks of level " + std::to_string(L), levels_[L].nblocks);
  }
  w.header("scalars", static_cast<long long>(scalars_.size()));
  if (any_fv()) w.header("scalar schemes", fv_schemes());
  if (has_viscosity()) w.header("viscosity", "formula");
  if (has_force_formula()) w.header("body force", "formula");
  if (tracers_.any()) w.header("particles", tracers_.summary());
  if (ice_.on) w.header("ice", salty() ? "in salt water" : "on");
  w.header("immersed bodies", ibm_.summary());
  w.value(std::int64_t(time_step_));
  w.value(state_force_);  // the force of the last step
  for (const Level& l : levels_) {
    w.array(l.coords.data(), l.coords.size());
    write_blocks<Shape>(w, l.cur);
    write_blocks<Shape>(w, l.old);
    const MView records[2] = {l.mom_old, l.mom_new};
    for (const MView& m : records) {
      const FileRecords h("lattiflow::checkpoint", m.extent(0), m.extent(1));
      Kokkos::deep_copy(h, m);
      write_view(w, h, false);
    }
    for (const auto& sc : l.sc) {
      write_blocks<Shape>(w, sc.h);
      write_blocks<Shape>(w, sc.h_old);
      write_blocks<Shape>(w, sc.c);
    }
    if (has_viscosity()) write_blocks<Shape>(w, l.rate), write_blocks<Shape>(w, l.shear);
    if (ice_.on) write_view(w, l.flags, false), write_view(w, ice_.phi[&l - &levels_[0]], false);
    if (salty()) write_view(w, ice_.salt[&l - &levels_[0]], false);
  }
  if (has_viscosity()) w.value(int(shear_known_));
  if (has_force_formula()) w.value(int(force_known_));
  if (has_force_formula())
    for (const Level& l : levels_)
      for (int a = 0; a < D; ++a) {
        write_blocks<Shape>(w, (any_fv() ? l.given : l.force).f[a]);
        write_blocks<Shape>(w, l.prev.f[a]);
        write_blocks<Shape>(w, l.prev2.f[a]);
      }
  if (any_fv()) {
    w.value(fv_force_b_);
    fv_.each_state([&](const auto& v) { write_view(w, v, false); });
    finer_.fv.each_state([&](const auto& v) { write_view(w, v, false); });
    for (const auto& l : fv_.levels) {
      w.value(l.history());
      w.value(l.t_now);
      w.value(l.t_old);
      w.value(l.t_last);
    }
    for (const Level& l : levels_)
      for (int a = 0; a < D && fv_force_b_.any; ++a) write_blocks<Shape>(w, l.force.f[a]);
  }
  ibm_.save(w);
  tracers_.save(w);
  checkpoint_viscosity(w, (tau(0) - 0.5) / 3.0);
  w.close();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::load_checkpoint(const std::string& path) {
  require_built("load_checkpoint");
  no_two_fluids("load_checkpoint");
  restart_ = nullptr;
  CheckpointReader r(path);
  check_header(r, "refined", lattice_name(D, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
               precision_name(sizeof(Real)), 1);
  r.expect("block size", B);
  if (follow_.rule.every > 0) {
    load_blocks(r);
  } else {
    r.expect("levels", static_cast<long long>(levels_.size()));
    for (std::size_t L = 0; L < levels_.size(); ++L)
      r.expect("blocks of level " + std::to_string(L), levels_[L].nblocks);
  }
  r.expect("scalars", static_cast<long long>(scalars_.size()));
  if (any_fv()) r.expect("scalar schemes", fv_schemes());
  if (has_viscosity()) r.expect("viscosity", "formula");
  if (has_force_formula()) r.expect("body force", "formula");
  if (tracers_.any()) r.expect("particles", tracers_.summary());
  if (ice_.on) r.expect("ice", salty() ? "in salt water" : "on");
  r.expect("immersed bodies", ibm_.summary());
  time_step_ = r.value<std::int64_t>();
  fluxes_.forget();
  mark_state();
  state_force_ = r.value<Buoyancy<Real>>();
  for (std::size_t L = 0; L < levels_.size(); ++L) {
    Level& l = levels_[L];
    std::vector<std::array<int, 3>> coords(l.coords.size());
    r.array(coords.data(), coords.size(), "blocks of level " + std::to_string(L));
    if (coords != l.coords)
      r.fail("the blocks of level " + std::to_string(L) +
             " are not at the same places in the file and in this solver. Build the solver "
             "with the same refinement as the run that wrote the file, then load it");
    read_blocks<Shape>(r, l.cur, "populations");
    read_blocks<Shape>(r, l.old, "populations");
    const MView records[2] = {l.mom_old, l.mom_new};
    for (const MView& m : records) {
      const FileRecords h("lattiflow::checkpoint", m.extent(0), m.extent(1));
      read_view(r, h, "level coupling", false);
      Kokkos::deep_copy(m, h);
    }
    for (auto& sc : l.sc) {
      read_blocks<Shape>(r, sc.h, "scalar populations");
      read_blocks<Shape>(r, sc.h_old, "scalar populations");
      read_blocks<Shape>(r, sc.c, "scalar values");
    }
    if (has_viscosity()) read_blocks<Shape>(r, l.rate, "viscosity"), read_blocks<Shape>(r, l.shear, "shear rate");
    if (ice_.on) {
      read_view(r, l.flags, "cells of ice", false);
      read_view(r, ice_.phi[L], "share of water", false);
      if (salty()) read_view(r, ice_.salt[L], "salt in the ice", false);
      if (kOnCpu<Exec>) find_near(l);
    }
  }
  if (ice_.on) count_ice();
  if (salty()) fv_tables();  // for the ids of the file
  if (has_viscosity()) shear_known_ = r.value<int>() != 0;
  if (has_force_formula()) force_known_ = r.value<int>() != 0;
  if (has_force_formula())
    for (Level& l : levels_)
      for (int a = 0; a < D; ++a) {
        read_blocks<Shape>(r, given_force(l).f[a], "body force");
        read_blocks<Shape>(r, l.prev.f[a], "body force");
        read_blocks<Shape>(r, l.prev2.f[a], "body force");
      }
  if (any_fv()) {
    update_fv_force(false);  // the arrays of the force
    const FvBuoyancy saved = r.value<FvBuoyancy>();
    fv_.each_state([&](const auto& v) { read_view(r, v, "finite-volume scalars", false); });
    finer_.fv.each_state([&](const auto& v) { read_view(r, v, "scalars on finer cells", false); });
    for (auto& l : fv_.levels) {
      l.set_history(r.value<std::int64_t>());
      l.t_now = r.value<double>();
      l.t_old = r.value<double>();
      l.t_last = r.value<double>();
    }
    for (std::size_t L = 0; L < finer_.fv.levels.size(); ++L) {
      auto &l = finer_.fv.levels[L];
      const auto& of = fv_.levels[L];
      for (auto& [s, f] : l.sc) {
        f.have_last = of.sc.at(s).have_last;
        f.D = std::ldexp(scalars_[s].diffusivity, int(L)) * finer_.r * finer_.r;
      }
      l.t_now = of.t_now;
      l.t_old = of.t_old;
      l.t_last = of.t_last;
    }
    std::vector<typename Level::ForceField> last;  // the force of the last step
    for (const Level& l : levels_) {
      last.push_back(l.given);
      for (int a = 0; a < D && saved.any; ++a) {
        last.back().f[a] = CView("lattiflow::refined_fv_force", Shape::cells, l.nblocks);
        read_blocks<Shape>(r, last.back().f[a], "force of the finite-volume scalars");
      }
    }
    const bool same = saved == fv_force_b_;
    if (!same)  // another buoyancy is set now: its force from the values of the file
      for (int s = 0; s < int(scalars_.size()); ++s)
        if (scalars_[s].fv) fv_.refresh(s, scalars_[s].diffusivity, table_);
    for (int L = 0; L < num_levels(); ++L) {
      if (same)
        levels_[L].force = last[L];
      else if (fv_force_b_.any)
        fv_force(L, levels_[L].force, levels_[L].given, fv_force_b_, 0.0);
    }
    sync_sponge_state();
    if (!same) {
      fv_state_b_ = saved;
      for (int L = 0; L < num_levels(); ++L) levels_[L].force_state = last[L];
    }
  }
  ibm_.load(r);
  tracers_.load(r);
  if (!any_fv()) sync_sponge_state();  // not in the file: the sponge set now (as Solver)
  for (int L = 0; L < num_levels(); ++L) fill_sources(L, double(time_step_));
  reset_averaging();    // not in the file: sums of another history
  Kokkos::fence();
}

}  // namespace lattiflow::detail
