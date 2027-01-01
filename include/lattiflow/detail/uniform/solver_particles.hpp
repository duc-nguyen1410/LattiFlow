// KokkosSolver: tracers and grains (particles.hpp).
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

// The velocity of one cell from its populations, as cell_moments().
template <class S, bool Walls, class FView, class FlagView, class TableView, class Force, class WallView>
struct PopulationCell {
  FView f;
  FlagView flags;
  TableView table;
  Force F;
  double nu;
  FView bc_u;
  WallView wall;
  KOKKOS_INLINE_FUNCTION TracerValue operator()(int x, int y, int z) const {
    double r;
    TracerValue v{{0.0, 0.0, 0.0}, 1.0};
    cell_moments<S>(f, flags, table, F, nu, x, y, z, r, v.u[0], v.u[1], v.u[2], bc_u);
    if constexpr (Walls) v.d = wall(x, y, z);
    return v;
  }
};

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::check_tracers(bool grains) const {
  if (next_porous_ > kFirstPorousId)
    throw std::logic_error("lattiflow::add_particles: particles cannot be combined with porous zones or "
                           "porous shapes yet");
  if (adj_.active() || sadj_.active() || shape_.active())
    throw std::logic_error("lattiflow::add_particles: particles cannot be combined with a Brinkman field "
                           "(set_brinkman) or the adjoint");
  if (ice_.on) throw std::logic_error("lattiflow::add_particles: particles cannot be combined with ice (add_ice) yet");
  if (grains && (phase_on_ || has_viscosity() || rot_.data() != nullptr || sponge_w_[3] != 0.0 || sponge_w_[4] != 0.0 ||
                 sponge_w_[5] != 0.0))
    throw std::logic_error("lattiflow::add_particles: particles with a weight cannot be combined with two fluids, "
                           "a viscosity per cell or a rotation");
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::find_tracer_walls() {
  tracer_walls_known_ = true;
  tracer_wall_ = ScalarView();
  if (!has_boundaries_) return;
  tracer_wall_ = ScalarView("lattiflow::tracer_walls", cfg_.nx, cfg_.ny, cfg_.nz);
  const auto kinds = wall_kinds<DeviceT>(table_host_, interpolated_);
  const auto wall = tracer_wall_;
  const FlagView flags = flags_;
  const LinkIdx row = link_row_;
  const LinkQ q = link_q_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::parallel_for(
      "lattiflow::tracer_walls", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(const int x, const int y, const int z) {
        const auto link = [&](int a, int b, int c, int i) {
          const int r = row.data() != nullptr ? row(a, b, c) : -1;
          return r >= 0 ? double(q(r, i)) : -1.0;
        };
        wall(x, y, z) = wall_number<S>(
            flags(x, y, z), kinds, [&](int i) { return link(x, y, z, i); },
            [&](int i) {
              return link(wrap(x + S::cx(i), nx), wrap(y + S::cy(i), ny), wrap(z + S::cz(i), nz), S::opp(i));
            });
      });
}

// Calls fn with the sampler of the velocity of the stored populations. Few tracers read the cells around
// them; for many the velocity of all cells is computed first.
template <class S, class Exec, class Real>
template <class Fn>
void KokkosSolver<S, Exec, Real>::with_tracer_sampler(const Fn& fn) {
  const auto use = [&](const auto& make) {
    if (tracer_wall_.data() != nullptr)
      fn(make(std::true_type{}));
    else
      fn(make(std::false_type{}));
  };
  if (!phase_on_ && (long long)(tracers_.count()) * (2 << S::dim) < cells_) {
    with_output_forcing([&](const auto& F) {
      use([&](auto walls) {
        constexpr bool W = decltype(walls)::value;
        using Cell = PopulationCell<S, W, FView, FlagView, TableView, std::decay_t<decltype(F)>, ScalarView>;
        return GridSampler<S::dim, W, Cell>{Cell{f_, flags_, table_, F, state_viscosity_, bc_u_, tracer_wall_},
                                            {cfg_.nx, cfg_.ny, cfg_.nz}};
      });
    });
    return;
  }
  if (tracer_u_.data() == nullptr)
    tracer_u_ = VectorView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::tracer_field"), S::dim,
                           cfg_.nx, cfg_.ny, cfg_.nz);
  if (phase_on_)
    phase_outputs(ScalarView(), ScalarView(), ScalarView(), tracer_u_);
  else
    with_output_forcing([&](const auto& F) {
      compute_moments<S, Exec>(f_, flags_, table_, F, ScalarView(), tracer_u_, state_viscosity_, bc_u_);
    });
  use([&](auto walls) {
    constexpr bool W = decltype(walls)::value;
    using Cell = FieldCell<S::dim, W, VectorView, ScalarView>;
    return GridSampler<S::dim, W, Cell>{Cell{tracer_u_, tracer_wall_}, {cfg_.nx, cfg_.ny, cfg_.nz}};
  });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::start_tracers() {
  check_tracers(tracers_.any_grains());
  if (!tracer_walls_known_) find_tracer_walls();
  with_tracer_sampler([&](const auto& U) { tracers_.start_run(U); });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::step_tracers() {
  with_tracer_sampler([&](const auto& U) { tracers_.step(U, gravity(), viscosity()); });
}

template <class S, class Exec, class Real>
int KokkosSolver<S, Exec, Real>::add_particles(const std::vector<double>& start, double diameter,
                                                double density) {
  check_tracers(diameter != 0.0);
  if (!tracer_walls_known_) find_tracer_walls();
  return tracers_.add(start, diameter, density, [&](const auto& fn) { with_tracer_sampler(fn); });
}

}  // namespace lattiflow::detail
