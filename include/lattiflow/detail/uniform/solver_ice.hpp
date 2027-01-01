// KokkosSolver: ice that melts and freezes in fresh or salt water (Ice in lattiflow.hpp, docs/algorithms/ice.md).
// Included at the end of solver_impl.hpp.
//
// The heat of a cell, per heat capacity of the water, with phi the share of water in it:
//   ice      H = Tm + r (T - Tm)       phi = 0, T < Tm     (r: heat capacity of ice over water)
//   melting  H = Tm + L phi            0 <= phi <= 1, T = Tm
//   water    H = L + T                 phi = 1, T > Tm
// H grows with T and phi, so H gives both (heat_state()). The populations of the temperature sum to H; the
// equilibrium holds T and the rest population the difference:
//   h_i^eq = w_i T (a + c_i.j / c_s^2) (i > 0),  h_0^eq = H - a (1 - w_0) T,  a = min(1, r).
// With a = 1 the rest population of ice, (r - 1 + w_0) T, is negative for r < 1 - w_0 (real ice: r = 0.5), and a
// pattern that changes sign from cell to cell and from step to step grows.
// Two relaxation rates: the odd one sets the conductivity k = phi + (1 - phi) k_ice (times the diffusivity
// of the water). The even one follows from Lambda = 1/4 in ice and in the water beside it, which places the
// front best. In the other water it is the same up to tau - 1/2 = 1/2, as for the other scalars: there Lambda =
// 1/4 would answer to a flow that jumps a little from step to step beside a plate with temperatures that jump
// 100 times as much.
// Ice cells are wall cells at rest for the flow (id ice_.id); heat streams through them.
//
// Salt water: the melting point is Tm - G S. A cell keeps its salt M when phi changes, in the water of the
// cell, S = M / phi, and T is the melting point of that water:
//   H = Tm + L phi - (G M / phi) (phi + r (1 - phi)),
// a quadratic equation for phi. The finite volumes move the salt between water cells, with the room for it
// rho - 1 + phi in place of rho. Ice cells hold their M in ice_.salt and exchange it with the water beside
// them (ice_exchange()). Water freezes only beside ice or a wall: elsewhere it can be colder than Tm.
#pragma once

#include "lattiflow/detail/cell/ice.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::add_ice(const Ice& p, const std::vector<double>& share) {
  const auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("lattiflow::add_ice: ") + what);
  };
  need(!ice_.on, "the solver has ice already; give all of it in one call");
  need(flat_ice_.empty(), "flat ice and ice of a region do not work together yet");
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
  if (p.salt >= 0) {
    need(p.salt != p.temperature && field(p.salt, "add_ice").fv,
         "the salt needs a scalar of a finite-volume scheme (ScalarScheme::Weno5, Muscl, ...)");
    need(8.0 * S::dim * field(p.salt, "add_ice").diffusivity <= 1.0, "the diffusivity of the salt must be <= 1 / (8 dim)");
  }
  need(std::isfinite(p.melting_slope) && p.melting_slope >= 0.0, "melting_slope must be >= 0: salt lowers the melting point");
  need(p.melting_slope == 0.0 || p.salt >= 0, "melting_slope needs a salinity (salt)");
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
  if (p.salt >= 0) {
    ice_.salt = CView("lattiflow::ice_salt", cfg_.nx, cfg_.ny, cfg_.nz);
    ice_.give = CView("lattiflow::ice_give", cfg_.nx, cfg_.ny, cfg_.nz);
  }
  refresh_value(p.temperature);
  ice_.on = true;
  ids_changed();
  fill_heat(true);
}

// What run() cannot do together with ice.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::check_ice(const char* what) const {
  std::string no;
  if (phase_on_) no = "a phase field";
  else if (scalars_.size() > (ice_.law.salt >= 0 ? 2u : 1u)) no = "other scalars than the temperature and the salt";
  else if (!ibm_.empty() || pm_.active()) no = "moving bodies";
  else if (!link_rows_.empty()) no = "bodies with interpolated walls (use the staircase wall)";
  else if (next_porous_ > kFirstPorousId) no = "porous zones";
  else if (tracers_.any()) no = "particles";
  else if (adj_.active() || sadj_.active() || shape_.active()) no = "the adjoint";
  const int used[] = {ice_.law.temperature, ice_.law.salt};
  for (const int s : used) {
    if (s < 0 || !no.empty()) continue;
    if (scalars_[s].prandtl > 0.0) no = "an eddy diffusivity";
    else if (source_term(s)) no = "a source, a sponge, a reaction or a viscosity formula that reads a scalar";
  }
  if (!no.empty())
    throw std::logic_error(std::string("lattiflow::") + what + ": ice does not support " + no + " yet");
}

template <class S, class Exec, class Real>
IceLaw<Real> KokkosSolver<S, Exec, Real>::ice_law() const {
  const Ice& p = ice_.law;
  return {Real(p.melting_point), Real(p.latent_heat), Real(p.heat_capacity), Real(p.conductivity),
          Real(scalars_[p.temperature].diffusivity), Real(p.melting_slope)};
}

// The populations of the temperature in equilibrium, from the value c and the share of water. salt: the
// salinity was set too, so ice cells get the salt of the water in them.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fill_heat(bool salt) {
  const ScalarField& sc = scalars_[ice_.law.temperature];
  const FView h = sc.h;
  const CView c = sc.c, water = ice_.phi, held = ice_.salt;
  const CView salinity = ice_.law.salt >= 0 ? scalars_[ice_.law.salt].c : CView();
  const FlagView flags = flags_;
  const CellId ice = ice_.id;
  const IceLaw<Real> law = ice_law();
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::parallel_for(
      "lattiflow::ice_fill", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        Real T, phi = water(x, y, z), a = 0;
        if (salinity.data() != nullptr) {
          const bool frozen = flags(x, y, z) == ice;
          if (salt) held(x, y, z) = frozen ? salinity(x, y, z) * phi : Real(0);
          a = law.slope * (frozen ? held(x, y, z) : salinity(x, y, z) * phi);
        }
        const Real H = law.heat(c(x, y, z), phi, a);
        if (phi >= Real(1))
          T = H - law.latent;
        else
          law.state(H, a, T, phi);
        c(x, y, z) = T;
        for (int i = 0; i < SS::Q; ++i)
          h(x, y, z, i) = ice_feq<SS>(i, law.part, H, T, Real(0), Real(0), Real(0), Real(0));
      });
  Kokkos::fence();
}

// Room for the salt in a water cell in the finite volumes: rho - 1 + phi in place of rho.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ice_capacity() {
  const DensityView r0 = fv_rho_, r1 = fv_rho1_;
  const CView water = ice_.phi;
  const FlagView flags = flags_;
  Kokkos::parallel_for(
      "lattiflow::ice_capacity", fv_cells(), KOKKOS_LAMBDA(int x, int y, int z) {
        if (is_boundary(flags(x, y, z))) return;
        r0(x, y, z) += double(water(x, y, z)) - 1.0;
        r1(x, y, z) += double(water(x, y, z)) - 1.0;
      });
}

// Water passes on a link between two ice cells that touch at a corner, where the finite volumes have no
// face. Before their step (after = false) that mass is taken out of it; after it each cell gives the other
// the mass with the salinity of the cell it comes from, so that no salt is lost.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ice_corners(bool after) {
  const FView f = f_next_;  // the populations that streamed in this step
  const DensityView r1 = fv_rho1_;
  const CView ex = fv_ex_, c = scalars_[ice_.law.salt].c, next = fv_c1_;
  const FineCells<S::dim, CView> fine{scalars_[ice_.law.salt].fine, fine_.r};
  const FlagView flags = flags_;
  const auto list = near_cells_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  const FvRange near(0, index_t(list.extent(0)));
  Kokkos::parallel_for(
      "lattiflow::ice_corners", near, KOKKOS_LAMBDA(const index_t k) {
        int x, y, z;
        cell_coords<Layout>(list(k), nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        double mass = 0, salt = 0, leaves = 0;
        for (int i = 1; i < S::Q; ++i) {
          const int o[3] = {-S::cx(i), -S::cy(i), -S::cz(i)};
          const int xs = wrap(x + o[0], nx), ys = wrap(y + o[1], ny), zs = wrap(z + o[2], nz);
          if (is_boundary(flags(xs, ys, zs)) || !closed_corner(o, [&](const int(&d)[3]) {
                return is_boundary(flags(wrap(x + d[0], nx), wrap(y + d[1], ny), wrap(z + d[2], nz)));
              }))
            continue;
          const double J = double(f(xs, ys, zs, i)) - double(f(x, y, z, S::opp(i)));
          mass += J;
          if (after && J > 0) salt += J * double(c(xs, ys, zs));
          if (J < 0) leaves += J;
        }
        if (after) {
          const double room = r1(x, y, z);
          const auto mix = [&](double value) { return Real((value * (room + leaves) + salt) / (room + mass)); };
          const bool still = mass == 0 && salt == 0 && leaves == 0;
          next(x, y, z) = still ? c(x, y, z) : mix(double(c(x, y, z)));
          if (fine.on() && !still) fine.each(x, y, z, [&](Real& value) { value = mix(double(value)); });
        } else {
          r1(x, y, z) -= mass;
          ex(x, y, z) += Real(mass);
        }
      });
  if (!after) return;
  Kokkos::parallel_for(
      "lattiflow::ice_corners_copy", near, KOKKOS_LAMBDA(const index_t k) {
        int x, y, z;
        cell_coords<Layout>(list(k), nx, ny, nz, x, y, z);
        if (!is_boundary(flags(x, y, z))) c(x, y, z) = next(x, y, z);
      });
}

// Ice cells and the water beside them exchange salt: an ice cell moves towards the salt it would hold with
// water of the mean salinity beside it. What it takes from a cell is in proportion to the salinity there, at
// most kIceSalt of it per side, so no cell gives more than it has. All contents together stay the same.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ice_exchange() {
  const FView f = f_, h = scalars_[ice_.law.temperature].h;
  const CView c = scalars_[ice_.law.salt].c, water = ice_.phi, held = ice_.salt, give = ice_.give;
  const FineCells<S::dim, CView> fine{scalars_[ice_.law.salt].fine, fine_.r};
  const FlagView flags = flags_;
  const IceLaw<Real> law = ice_law();
  const CellId ice = ice_.id;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::parallel_for(
      "lattiflow::ice_gives", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (flags(x, y, z) != ice) return;
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        Real sum = 0, H = h(x, y, z, 0);
        int n = 0;
        for (int i = 1; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          H += h(x, y, z, i);
          if (is_boundary(flags(xs, ys, zs))) continue;
          sum += fine.on() ? Real(fine.side_mean(xs, ys, zs, {SS::cx(i), SS::cy(i), SS::cz(i)})) : Real(c(xs, ys, zs));
          ++n;
        }
        give(x, y, z) = 0;
        if (n == 0) return;
        const Real mean = Kokkos::max(sum / n, Real(0));
        // The ice never takes more than this share of the salt beside it. mean is 0 where the finite volumes left a salinity
        // just below 0: then it takes nothing, and the division below is safe.
        const Real e = Kokkos::max(Real(kIceSalt) * (held(x, y, z) - law.share(H, mean) * mean), -Real(kIceSalt) * mean);
        held(x, y, z) -= e;
        give(x, y, z) = e < Real(0) ? e / sum : e / n;  // per salinity of the other cell, or per cell
      });
  Kokkos::parallel_for(
      "lattiflow::ice_takes", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        const Real S0 = c(x, y, z);
        Real sum = 0;
        bool any = false;
        for (int i = 1; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          if (flags(xs, ys, zs) != ice) continue;
          const Real g = give(xs, ys, zs);
          sum += g < Real(0) ? g * S0 : g;
          any = any || g != Real(0);
        }
        if (!any) return;
        double r = 0;
        for (int k = 0; k < S::Q; ++k) r += double(f(x, y, z, k));
        const double room = r - 1.0 + double(water(x, y, z));
        if (!fine.on()) {
          c(x, y, z) = Real(S0 + sum / room);
          return;
        }
        Real gives[3][2] = {{0, 0}, {0, 0}, {0, 0}};  // through the lower and the upper side on each axis
        for (int i = 1; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          if (flags(xs, ys, zs) != ice) continue;
          const int a = SS::cx(i) != 0 ? 0 : SS::cy(i) != 0 ? 1 : 2;
          gives[a][SS::cx(i) + SS::cy(i) + SS::cz(i) > 0 ? 0 : 1] = Real(give(xs, ys, zs) * fine.r / room);
        }
        fine.each_at(x, y, z, [&](const int(&k)[3], Real& value) {  // the finer cells at the ice give and take
          Real more = 0;
          for (int a = 0; a < S::dim; ++a)
            for (int b = 0; b < 2; ++b) {
              const Real g = k[a] == b * (fine.r - 1) ? gives[a][b] : Real(0);
              more += g < Real(0) ? g * value : g;
            }
          value += more;
        });
        c(x, y, z) = Real(fine.mean(x, y, z));
      });
}

// One step of the heat after that of the flow, whose f_ holds the velocity now. Returns how many cells are
// to become ice or water; their ids are in ice_.next.
template <class S, class Exec, class Real>
template <class Force>
long long KokkosSolver<S, Exec, Real>::ice_step(const Force& F) {
  const ScalarField& sc = scalars_[ice_.law.temperature];
  const FView f = f_, in = sc.h, out = sc.h_next, bc_u = bc_u_;
  const CView c = sc.c, water = ice_.phi, held = ice_.salt;
  const CView salinity = ice_.law.salt >= 0 ? scalars_[ice_.law.salt].c : CView();
  const FineCells<S::dim, CView> fine{ice_.law.salt >= 0 ? scalars_[ice_.law.salt].fine : CView(), fine_.r};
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
        double r = 1;
        if (id != ice) {
          double ux, uy, uz;
          cell_moments<S>(f, flags, table, F, nu, x, y, z, r, ux, uy, uz, bc_u);
          jx = Real(r * ux), jy = Real(r * uy), jz = Real(r * uz);
        }
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        Real p[SS::Q], H = 0;
        bool beside = false, by_ice = false;  // beside: ice or a wall
        double near = 0;                      // salinity of the finer cells at the ice, summed over its sides
        int sides = 0;
        for (int i = 0; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          const CellId there = flags(xs, ys, zs);
          beside = beside || is_boundary(there);
          by_ice = by_ice || there == ice;
          if (fine.on() && id != ice && i > 0 && there == ice)
            near += fine.side_mean(x, y, z, {-SS::cx(i), -SS::cy(i), -SS::cz(i)}), ++sides;
          p[i] = is_boundary(there) && there != ice
                     ? scalar_boundary<SS>(i, s, table(there), [&](int k) { return Real(in(x, y, z, k)); }, law.part)
                     : Real(in(xs, ys, zs, i));
          H += p[i];
        }
        const bool salted = salinity.data() != nullptr;
        const Real before = water(x, y, z);
        const Real M = !salted ? Real(0) : id == ice ? held(x, y, z) : Real(salinity(x, y, z) * (r - 1.0 + before));
        Real T, phi;
        // the melting point is that of the water at the ice: the finer cells there, or the mean of the cell
        law.state(H, law.slope * (sides > 0 ? Real(near / sides * (r - 1.0 + before)) : M), T, phi);
        if (salted && id != ice && before >= Real(1) && !beside) phi = 1, T = H - law.latent;
        const Real odd = law.odd(phi, Real(SS::cs2));
        const bool front = id == ice || by_ice || phi < Real(1);
        const Real even = front ? Real(0.25) / odd : Kokkos::min(odd, Real(0.25) / odd);
        const Real wm = Real(1) / (odd + Real(0.5)), wp = Real(1) / (even + Real(0.5));
        for (int i = 0; i < SS::Q; ++i) {
          const int o = SS::opp(i);
          const Real d = p[i] - ice_feq<SS>(i, law.part, H, T, jx, jy, jz, ref),
                     b = p[o] - ice_feq<SS>(o, law.part, H, T, jx, jy, jz, ref);
          out(x, y, z, i) = p[i] - Real(0.5) * (wp * (d + b) + wm * (d - b));
        }
        c(x, y, z) = T;
        water(x, y, z) = phi;
        const bool turns = id == ice ? phi > Real(kIceOpen) : phi < Real(kIceClose);
        if (salted && id != ice) {
          if (turns)
            held(x, y, z) = M;
          else
            salinity(x, y, z) = Real(M / (r - 1.0 + phi));
          if (!turns && fine.on() && phi != before) {
            const Real thinner = Real((r - 1.0 + before) / (r - 1.0 + phi));
            fine.each(x, y, z, [&](Real& value) { value *= thinner; });
          }
        }
        if (!turns) return;
        next(x, y, z) = id == ice ? kFluid : ice;
        ++n;
      },
      changed);
  return changed;
}

// New ids: water that appears is at rest, with the mean density of the water beside it. A force from a formula
// goes on from its last values there (force_in_cell()).
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ice_change() {
  const FView f = f_;
  const FlagView flags = flags_, next = ice_.next;
  const bool salted = ice_.law.salt >= 0;
  const CView water = ice_.phi, held = ice_.salt;
  const CView c = salted ? scalars_[ice_.law.salt].c : CView(), c_prev = salted ? scalars_[ice_.law.salt].c_prev : CView();
  const FineCells<S::dim, CView> fine{salted ? scalars_[ice_.law.salt].fine : CView(), fine_.r};
  ForceArrays<CView> g;
  for (int k = 0; k < S::dim; ++k) g.force[k] = force_field_[k], g.prev[k] = force_prev_[k], g.prev2[k] = force_prev2_[k];
  const bool forced = force_prev_[0].data() != nullptr;
  const CellId ice = ice_.id;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::parallel_for(
      "lattiflow::ice_opens", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (flags(x, y, z) != ice || next(x, y, z) == ice) return;
        const Upstream<S> up(x, y, z, nx, ny, nz);
        double sum = 0, push[3] = {0, 0, 0}, last[3] = {0, 0, 0}, last2[3] = {0, 0, 0};
        int n = 0;
        for (int i = 1; i < S::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          if (is_boundary(flags(xs, ys, zs))) continue;
          ++n;
          for (int k = 0; k < S::Q; ++k) sum += double(f(xs, ys, zs, k));
          for (int k = 0; forced && k < S::dim; ++k)
            push[k] += g.force[k](xs, ys, zs), last[k] += g.prev[k](xs, ys, zs), last2[k] += g.prev2[k](xs, ys, zs);
        }
        const double rho = n > 0 ? sum / n : 1.0;
        for (int k = 0; forced && k < S::dim; ++k) {
          const double one = 1.0 / Kokkos::max(n, 1);
          g.force[k](x, y, z) = Real(push[k] * one), g.prev[k](x, y, z) = Real(last[k] * one);
          g.prev2[k](x, y, z) = Real(last2[k] * one);
        }
        for (int k = 0; k < S::Q; ++k) f(x, y, z, k) = Real(S::w(k) * rho);
        if (!salted) return;
        c(x, y, z) = c_prev(x, y, z) = Real(held(x, y, z) / (rho - 1.0 + water(x, y, z)));
        if (fine.on()) fine.each(x, y, z, [&](Real& value) { value = c(x, y, z); });
        held(x, y, z) = 0;
      });
  Kokkos::deep_copy(flags_, next);
  near_known_ = fine_.rules_known = fv_rules_known_ = jump_known_ = false;
  ice_.moved = true;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::advance_ice(int steps) {
  check_ice("run");
  ScalarField& sc = scalars_[ice_.law.temperature];
  for (int k = 0; k < steps; ++k) {
    if (ice_.law.salt >= 0) {
      advance_fv(1);
      ice_exchange();
    } else {
      start_fluxes(1);
      advance_flow(1);
    }
    long long changed = 0;
    with_output_forcing([&](const auto& F) { changed = ice_step(F); });
    std::swap(sc.h, sc.h_next);
    if (changed > 0) ice_change();
    record_fluxes();
  }
  if (!ice_.moved) return;
  ids_host_ = geometry();
  fluid_cells_ = std::count_if(ids_host_.begin(), ids_host_.end(), [](CellId c) { return !is_boundary(c); });
  ice_.moved = false;
}

// The temperature in the ice too, where the outputs have the value of a wall, and the salt it holds.
template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::values_in_ice(int s, const ScalarView& out) const {
  if (!is_ice(s) && !is_ice_salt(s)) return;
  const CView c = is_ice(s) ? scalars_[s].c : ice_.salt;
  const FlagView flags = flags_;
  const CellId ice = ice_.id;
  Kokkos::parallel_for(
      "lattiflow::ice_values", fv_cells(), KOKKOS_LAMBDA(int x, int y, int z) {
        if (flags(x, y, z) == ice) out(x, y, z) = double(c(x, y, z));
      });
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::ice_needles() const {
  if (!ice_.on) return 0.0;
  const FlagView flags = flags_;
  const CellId ice = ice_.id;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  long long surface = 0, thin = 0;
  Kokkos::parallel_reduce(
      "lattiflow::ice_needles", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, long long& all, long long& two) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (flags(x, y, z) != ice) return;
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        const auto wet = [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return !is_boundary(flags(xs, ys, zs));
        };
        bool any = false, both = false;
        for (int i = 1; i < SS::Q; ++i) {
          any = any || wet(i);
          both = both || (wet(i) && wet(SS::opp(i)));
        }
        all += any;
        two += both;
      },
      surface, thin);
  return surface > 0 ? double(thin) / double(surface) : 0.0;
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

// The salt of water and ice together.
template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::total_salt() const {
  const FView f = f_;
  const CView c = scalars_[ice_.law.salt].c, held = ice_.salt, water = ice_.phi;
  const FlagView flags = flags_;
  const CellId ice = ice_.id;
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::ice_total_salt", fv_cells(),
      KOKKOS_LAMBDA(int x, int y, int z, double& t) {
        const CellId id = flags(x, y, z);
        if (id == ice) t += double(held(x, y, z));
        if (is_boundary(id)) return;
        double r = 0;
        for (int k = 0; k < S::Q; ++k) r += double(f(x, y, z, k));
        t += double(c(x, y, z)) * (r - 1.0 + double(water(x, y, z)));
      },
      sum);
  return sum;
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
