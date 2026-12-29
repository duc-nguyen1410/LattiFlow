// KokkosSolver: ice that melts and freezes in fresh water (Ice in lattiflow.hpp, docs/algorithms/ice.md).
// Included at the end of solver_impl.hpp.
//
// The heat of a cell, per heat capacity of the water, with phi the share of water in it:
//   ice      H = Tm + r (T - Tm)       phi = 0, T < Tm     (r: heat capacity of ice over water)
//   melting  H = Tm + L phi            0 <= phi <= 1, T = Tm
//   water    H = L + T                 phi = 1, T > Tm
// H grows with T and phi, so H gives both (heat_state()). The populations of the temperature sum to H; the
// equilibrium holds T and the rest population the difference:
//   h_i^eq = w_i T (1 + c_i.j / c_s^2) (i > 0),  h_0^eq = H - (1 - w_0) T.
// Two relaxation rates: the odd one sets the conductivity k = phi + (1 - phi) k_ice (times the diffusivity
// of the water), the even one follows from Lambda = 1/4.
// Ice cells are wall cells at rest for the flow (id ice_.id); heat streams through them.
#pragma once

namespace lattiflow::detail {

// Temperature and share of water of a cell with the heat H.
template <class Real>
struct IceLaw {
  Real tm, latent, capacity, conductivity, diffusivity;
  KOKKOS_FORCEINLINE_FUNCTION void state(Real H, Real& T, Real& phi) const {
    const Real d = H - tm;
    phi = d <= Real(0) ? Real(0) : d >= latent ? Real(1) : d / latent;
    T = d < Real(0) ? tm + d / capacity : d > latent ? H - latent : tm;
  }
  KOKKOS_FORCEINLINE_FUNCTION Real heat(Real T, Real phi) const {
    if (phi >= Real(1) && T > tm) return latent + T;
    if (phi <= Real(0) && T < tm) return tm + capacity * (T - tm);
    return tm + latent * phi;
  }
  // tau - 1/2 of the odd part, cs2 of the scalar lattice
  KOKKOS_FORCEINLINE_FUNCTION Real odd(Real phi, Real cs2) const {
    return diffusivity * (phi + (Real(1) - phi) * conductivity) / cs2;
  }
};
// A cell becomes ice below kIceClose and water above kIceOpen, so it does not change in every step.
constexpr double kIceClose = 0.45, kIceOpen = 0.55;

template <class SS, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real ice_feq(int i, Real H, Real T, Real jx, Real jy, Real jz, Real ref) {
  if (i == 0) return H - Real(1.0 - SS::w(0)) * T;
  return scalar_feq<SS>(i, T, jx, jy, jz, ref);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::add_ice(const Ice& p, const std::vector<double>& share) {
  const auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("lattiflow::add_ice: ") + what);
  };
  need(!ice_.on, "the solver has ice already; give all of it in one call");
  need(p.latent_heat > 0.0, "latent_heat must be > 0");
  need(p.conductivity > 0.0, "conductivity must be > 0");
  need(p.heat_capacity > 0.0, "heat_capacity must be > 0");
  need(std::isfinite(p.melting_point), "melting_point must be a finite number");
  need(share.size() == std::size_t(cells_), "the share of ice needs nx*ny*nz values");
  need(std::all_of(share.begin(), share.end(), [](double v) { return v >= 0.0 && v <= 1.0; }),
       "the share of ice must lie between 0 and 1 in every cell");
  const ScalarField& sc = field(p.temperature, "add_ice");
  if (sc.fv)
    throw std::invalid_argument("lattiflow::add_ice: the temperature needs ScalarScheme::Lattice");
  ice_.law = p;
  check_ice("add_ice");
  ice_.id = add_boundary({BoundaryType::Wall});
  ice_.phi = CView("lattiflow::liquid_fraction", cfg_.nx, cfg_.ny, cfg_.nz);
  ice_.next = FlagView("lattiflow::ice_ids", cfg_.nx, cfg_.ny, cfg_.nz);
  if (ids_host_.empty()) ids_host_.assign(std::size_t(cells_), kFluid);
  std::vector<double> water(share.size());
  for (std::size_t c = 0; c < share.size(); ++c) {
    water[c] = 1.0 - share[c];
    if (share[c] > 0.5 && !is_boundary(ids_host_[c])) ids_host_[c] = ice_.id;
  }
  Kokkos::deep_copy(ice_.phi, to_cells(water.data(), "lattiflow::ice_values"));
  refresh_value(p.temperature);
  ice_.on = true;
  ids_changed();
  fill_heat();
}

// What run() cannot do together with ice.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::check_ice(const char* what) const {
  std::string no;
  if (phase_on_) no = "a phase field";
  else if (scalars_.size() > 1) no = "a second scalar";
  else if (!ibm_.empty() || pm_.active()) no = "moving bodies";
  else if (!link_rows_.empty()) no = "bodies with interpolated walls (use the staircase wall)";
  else if (next_porous_ > kFirstPorousId) no = "porous zones";
  else if (adj_.active() || sadj_.active() || shape_.active()) no = "the adjoint";
  else if (scalars_[ice_.law.temperature].prandtl > 0.0) no = "an eddy diffusivity";
  else if (source_on(ice_.law.temperature)) no = "a source, a sponge, a reaction or a formula that reads the temperature";
  if (!no.empty())
    throw std::logic_error(std::string("lattiflow::") + what + ": ice does not support " + no + " yet");
}

template <class S, class Exec, class Real>
IceLaw<Real> KokkosSolver<S, Exec, Real>::ice_law() const {
  const Ice& p = ice_.law;
  return {Real(p.melting_point), Real(p.latent_heat), Real(p.heat_capacity), Real(p.conductivity),
          Real(scalars_[p.temperature].diffusivity)};
}

// The populations of the temperature in equilibrium, from the value c and the share of water: a cell that is
// partly ice is at the melting point, ice is not warmer and water not colder.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fill_heat() {
  const ScalarField& sc = scalars_[ice_.law.temperature];
  const FView h = sc.h;
  const CView c = sc.c, water = ice_.phi;
  const IceLaw<Real> law = ice_law();
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::parallel_for(
      "lattiflow::ice_fill", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        Real T, phi;
        const Real H = law.heat(c(x, y, z), water(x, y, z));
        law.state(H, T, phi);
        c(x, y, z) = T;
        for (int i = 0; i < SS::Q; ++i)
          h(x, y, z, i) = ice_feq<SS>(i, H, T, Real(0), Real(0), Real(0), Real(0));
      });
  Kokkos::fence();
}

// One step of the heat after that of the flow, whose f_ holds the velocity now. Returns how many cells are
// to become ice or water; their ids are in ice_.next.
template <class S, class Exec, class Real>
template <class Force>
long long KokkosSolver<S, Exec, Real>::ice_step(const Force& F) {
  const ScalarField& sc = scalars_[ice_.law.temperature];
  const FView f = f_, in = sc.h, out = sc.h_next, bc_u = bc_u_;
  const CView c = sc.c, water = ice_.phi;
  const FlagView flags = flags_, next = ice_.next;
  const TableView table = table_;
  const IceLaw<Real> law = ice_law();
  const CellId ice = ice_.id;
  const Real ref = Real(sc.reference);
  const double nu = state_viscosity_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz, s = ice_.law.temperature;
  long long changed = 0;
  Kokkos::parallel_reduce(
      "lattiflow::ice_step", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, long long& n) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const CellId id = flags(x, y, z);
        next(x, y, z) = id;
        if (is_boundary(id) && id != ice) return;
        Real jx = 0, jy = 0, jz = 0;
        if (id != ice) {
          double r, ux, uy, uz;
          cell_moments<S>(f, flags, table, F, nu, x, y, z, r, ux, uy, uz, bc_u);
          jx = Real(r * ux), jy = Real(r * uy), jz = Real(r * uz);
        }
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        Real p[SS::Q], H = 0;
        for (int i = 0; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          const CellId there = flags(xs, ys, zs);
          p[i] = is_boundary(there) && there != ice
                     ? scalar_boundary<SS>(i, s, table(there), [&](int k) { return Real(in(x, y, z, k)); })
                     : Real(in(xs, ys, zs, i));
          H += p[i];
        }
        Real T, phi;
        law.state(H, T, phi);
        const Real odd = law.odd(phi, Real(SS::cs2));
        const Real wm = Real(1) / (odd + Real(0.5)), wp = Real(1) / (Real(0.25) / odd + Real(0.5));
        for (int i = 0; i < SS::Q; ++i) {
          const int o = SS::opp(i);
          const Real d = p[i] - ice_feq<SS>(i, H, T, jx, jy, jz, ref), b = p[o] - ice_feq<SS>(o, H, T, jx, jy, jz, ref);
          out(x, y, z, i) = p[i] - Real(0.5) * (wp * (d + b) + wm * (d - b));
        }
        c(x, y, z) = T;
        water(x, y, z) = phi;
        const bool turns = id == ice ? phi > Real(kIceOpen) : phi < Real(kIceClose);
        if (!turns) return;
        next(x, y, z) = id == ice ? kFluid : ice;
        ++n;
      },
      changed);
  return changed;
}

// New ids: water that appears is at rest, with the mean density of the water beside it.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ice_change() {
  const FView f = f_;
  const FlagView flags = flags_, next = ice_.next;
  const CellId ice = ice_.id;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::parallel_for(
      "lattiflow::ice_opens", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (flags(x, y, z) != ice || next(x, y, z) == ice) return;
        const Upstream<S> up(x, y, z, nx, ny, nz);
        double sum = 0;
        int n = 0;
        for (int i = 1; i < S::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          if (is_boundary(flags(xs, ys, zs))) continue;
          ++n;
          for (int k = 0; k < S::Q; ++k) sum += double(f(xs, ys, zs, k));
        }
        const double rho = n > 0 ? sum / n : 1.0;
        for (int k = 0; k < S::Q; ++k) f(x, y, z, k) = Real(S::w(k) * rho);
      });
  Kokkos::deep_copy(flags_, next);
  near_known_ = fv_rules_known_ = jump_known_ = false;
  ice_.moved = true;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::advance_ice(int steps) {
  check_ice("run");
  ScalarField& sc = scalars_[ice_.law.temperature];
  for (int k = 0; k < steps; ++k) {
    advance_flow(1);
    long long changed = 0;
    with_output_forcing([&](const auto& F) { changed = ice_step(F); });
    std::swap(sc.h, sc.h_next);
    if (changed > 0) ice_change();
  }
  if (!ice_.moved) return;
  ids_host_ = geometry();
  fluid_cells_ = std::count_if(ids_host_.begin(), ids_host_.end(), [](CellId c) { return !is_boundary(c); });
  ice_.moved = false;
}

// The temperature in the ice too, where the outputs have the value of a wall.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::temperature_in_ice(int s, const ScalarView& out) const {
  if (!is_ice(s)) return;
  const CView c = scalars_[s].c;
  const FlagView flags = flags_;
  const CellId ice = ice_.id;
  Kokkos::parallel_for(
      "lattiflow::ice_temperature", fv_cells(), KOKKOS_LAMBDA(int x, int y, int z) {
        if (flags(x, y, z) == ice) out(x, y, z) = double(c(x, y, z));
      });
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::liquid_fraction() const {
  if (!ice_.on) throw std::logic_error("lattiflow::liquid_fraction: call add_ice() first");
  std::vector<double> out(static_cast<std::size_t>(cells_));
  ScalarView d("lattiflow::liquid_fraction_out", cfg_.nx, cfg_.ny, cfg_.nz);
  const CView water = ice_.phi;
  const FlagView flags = flags_;
  const CellId ice = ice_.id;
  Kokkos::parallel_for(
      "lattiflow::ice_water", fv_cells(), KOKKOS_LAMBDA(int x, int y, int z) {
        const CellId id = flags(x, y, z);
        d(x, y, z) = is_boundary(id) && id != ice ? 1.0 : double(water(x, y, z));
      });
  Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
  return out;
}

// The heat of water and ice together, H summed over their cells.
template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::total_heat() const {
  const FView h = scalars_[ice_.law.temperature].h;
  const FlagView flags = flags_;
  const CellId ice = ice_.id;
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::ice_heat", fv_cells(),
      KOKKOS_LAMBDA(int x, int y, int z, double& t) {
        const CellId id = flags(x, y, z);
        if (is_boundary(id) && id != ice) return;
        for (int i = 0; i < SS::Q; ++i) t += double(h(x, y, z, i));
      },
      sum);
  return sum;
}

}  // namespace lattiflow::detail
