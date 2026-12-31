// KokkosSolver: the grid, its start values, boundaries and cell ids.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_uniform(double rho, double ux, double uy, double uz) {
  if (phase_on_) throw std::logic_error("lattiflow::set_uniform: with a phase field use set_phase()");
  if (S::dim == 2) uz = 0.0;
  clear_ibm_field();
  mark_state();
  shear_known_ = false;
  fill_state([&](const auto& F) {
    fill_uniform<S, Exec>(f_, f_next_, flags_, table_, F, brinkman_skip(), viscosity(),
                          rho, ux, uy, uz);
  });
  refill_scalars();
  time_step_ = flow_step_ = 0;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_fields(const std::vector<double>& rho,
    const std::vector<double>& u) {
  if (phase_on_) throw std::logic_error("lattiflow::set_fields: with a phase field use set_phase()");
  const std::size_t n = std::size_t(cells_);
  if (rho.size() != n)
    throw std::invalid_argument("lattiflow::set_fields: rho has " + std::to_string(rho.size()) +
                                " values, expected nx*ny*nz = " + std::to_string(n));
  if (u.size() != n * S::dim)
    throw std::invalid_argument("lattiflow::set_fields: u has " + std::to_string(u.size()) +
                                " values, expected dim*nx*ny*nz = " +
                                std::to_string(n * S::dim));
  // const_cast is safe: the host views are only read from.
  HostScalar h_rho(const_cast<double*>(rho.data()), cfg_.nx, cfg_.ny, cfg_.nz);
  HostVector h_u(const_cast<double*>(u.data()), S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
  auto d_rho = Kokkos::create_mirror_view_and_copy(Mem(), h_rho);
  auto d_u = Kokkos::create_mirror_view_and_copy(Mem(), h_u);
  clear_ibm_field();
  mark_state();
  shear_known_ = false;
  fill_state([&](const auto& F) {
    fill_from_fields<S, Exec>(f_, f_next_, flags_, table_, F, brinkman_skip(),
                              viscosity(), d_rho, d_u);
  });
  refill_scalars();
  time_step_ = flow_step_ = 0;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::add_boundary(const Boundary& b) -> CellId {
  if (next_id_ >= kFirstPorousId)
    throw std::runtime_error("lattiflow: at most " + std::to_string(kFirstPorousId - 1) +
                             " boundary ids can be registered");
  const CellId id = static_cast<CellId>(next_id_++);
  update_boundary(id, b);
  return id;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::update_boundary(CellId id, const Boundary& b) {
  if (id == kFluid || id >= next_id_)
    throw std::invalid_argument("lattiflow::update_boundary: id " + std::to_string(int(id)) +
                                " was not returned by add_boundary()");
  if (interpolated_.count(id)) require_at_rest(b);
  require_interpolated(b, interpolated_.count(id) > 0);
  const bool profile = table_host_(id).profile;  // set_boundary_profile() stays
  table_host_(id) = make_bc_entry<Real>(b, S::dim);
  types_[id] = b.type;
  table_host_(id).profile = profile && b.type == BoundaryType::Velocity;
  Kokkos::deep_copy(table_, table_host_);
  shape_.boundary_changed();
  tracer_walls_known_ = false;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_boundary_profile(CellId id, const std::vector<double>& u) {
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::set_boundary_profile: id " + std::to_string(int(id)) +
                                " was not returned by add_boundary()");
  if (types_[id] != BoundaryType::Velocity)
    throw std::invalid_argument("lattiflow::set_boundary_profile: boundary " +
                                std::to_string(int(id)) + " is not a velocity boundary");
  if (u.size() != std::size_t(cells_) * S::dim)
    throw std::invalid_argument("lattiflow::set_boundary_profile: got " +
                                std::to_string(u.size()) + " values, expected dim*nx*ny*nz = " +
                                std::to_string(std::size_t(cells_) * S::dim));
  if (ids_host_.empty())
    throw std::logic_error("lattiflow::set_boundary_profile: call set_geometry() first (the "
                           "profile is stored at the cells marked with the id)");
  if (bc_u_.data() == nullptr) bc_u_ = FView("lattiflow::bc_profile", cfg_.nx, cfg_.ny, cfg_.nz, 3);
  auto h = Kokkos::create_mirror_view(bc_u_);
  Kokkos::deep_copy(h, bc_u_);
  for (int x = 0; x < cfg_.nx; ++x)
    for (int y = 0; y < cfg_.ny; ++y)
      for (int z = 0; z < cfg_.nz; ++z) {
        const std::size_t c = (std::size_t(x) * cfg_.ny + y) * cfg_.nz + z;
        if (ids_host_[c] != id) continue;
        for (int a = 0; a < S::dim; ++a) h(x, y, z, a) = Real(u[std::size_t(a) * cells_ + c]);
      }
  Kokkos::deep_copy(bc_u_, h);
  table_host_(id).profile = true;
  Kokkos::deep_copy(table_, table_host_);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_geometry(const std::vector<CellId>& ids) {
  if (ids.size() != std::size_t(cells_))
    throw std::invalid_argument("lattiflow::set_geometry: got " + std::to_string(ids.size()) +
                                " ids, expected nx*ny*nz = " + std::to_string(cells_));
  if (ice_.on)  // the new ids would remove those of the ice cells, but not their share of ice
    throw std::logic_error("lattiflow::set_geometry: give the ids of the cells before add_ice()");
  long long fluid = 0, special = 0;
  for (CellId id : ids) {
    if (id != kFluid) ++special;
    if (!is_boundary(id)) ++fluid;  // porous cells hold fluid too
    if ((is_boundary(id) && id >= next_id_) || (id >= kFirstPorousId && id >= next_porous_))
      throw std::invalid_argument("lattiflow::set_geometry: id " + std::to_string(int(id)) +
                                  " was not registered with add_boundary() / add_porous()");
    if (pm_.has(id)) moving_shape_marked(id);
  }
  ids_host_ = ids;
  openings_ = false;
  link_rows_.clear();  // bodies added with add_geometry() are replaced too
  link_qs_.clear();
  link_row_ = LinkIdx();
  link_q_ = LinkQ();
  ibm_.clear();
  pm_.clear();
  has_springs_ = false;
  upload_markers({}, {}, {});
  upload_ids();
  Kokkos::fence();
  fluid_cells_ = fluid;
  has_boundaries_ = special > 0;  // boundaries or porous zones: general kernel
}

template <class S, class Exec, class Real>
std::vector<CellId> KokkosSolver<S, Exec, Real>::geometry() const {
  std::vector<CellId> out(static_cast<std::size_t>(cells_));
  Kokkos::View<CellId***, Kokkos::LayoutRight, DeviceT> d("lattiflow::ids_c", cfg_.nx, cfg_.ny,
                                                           cfg_.nz);
  copy_cells<Exec>(d, flags_);
  Kokkos::fence();
  Kokkos::deep_copy(HostCells(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
  return out;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::upload_ids() {
  HostCells h(ids_host_.data(), cfg_.nx, cfg_.ny, cfg_.nz);
  auto d = Kokkos::create_mirror_view_and_copy(Mem(), h);  // C order on the device
  copy_cells<Exec>(flags_, d);                             // -> device layout
  flat_ice_known_ = false;
  fluxes_.ran = -1;
  near_known_ = fine_.rules_known = fv_rules_known_ = jump_known_ = ph_wall_known_ = tracer_walls_known_ = false;
  Kokkos::fence();
}

}  // namespace lattiflow::detail
