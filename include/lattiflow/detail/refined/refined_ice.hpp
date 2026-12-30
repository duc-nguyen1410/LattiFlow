// RefinedKokkosSolver: ice that melts and freezes (Solver::add_ice, docs/algorithms/ice.md).
// The functions are declared, with comments, in refined_impl.hpp. The model and the step of a cell are those
// of the regular solver (solver_ice.hpp).
//
// The surface of the ice lies on the finest level: only there cells melt, freeze and change their ids. Levels
// meet in water or in ice, where the heat is an ordinary scalar with the diffusivity of that phase. The records
// of the coupling hold the temperature in place of the heat, and HaloFill makes the populations from it
// (IceHalo in level_coupling.hpp). The flow kernels leave this scalar out, as those of the finite volumes.
//
// Salt water (refined_ice_salt.hpp): the finest level exchanges salt between ice and water, so its finite volumes
// take one step per flow step. Ice cells hold salt on every level. A coarser level has no surface and its water
// never holds ice: where water beside a wall there would freeze, run() throws.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

// Pulls the heat of a cell: as pull_scalar(), but ice cells give their populations as water does.
template <class SS, int B, class Real, class FViewIn, class FlagView, class TableView, class NbrView>
struct IcePull {
  using Shape = BlockShape<SS::dim, B, Real>;
  FViewIn in;
  FlagView flags;
  TableView table;
  NbrView nbr;
  CellId ice;
  int s;
  Real part;
  // k: the populations. by_ice: ice beside the cell. meets: ice and water side by side here, 2: across levels.
  KOKKOS_FORCEINLINE_FUNCTION Real operator()(int x, int y, int z, int b, Real* k, bool& by_ice, int& meets) const {
    const int p = Shape::index(x, y, z);
    const bool own = flags(p, b) == ice;
    Real H = 0;
    by_ice = false;
    meets = 0;
    for (int i = 0; i < SS::Q; ++i) {
      const CellId there = flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b);
      if (is_boundary(there) && there != ice) {
        k[i] = scalar_boundary<SS>(i, s, table(there), [&](int j) { return Real(in(p, j, b)); }, part);
      } else {
        k[i] = Real(read_up<SS, B, Real>(in, nbr, x, y, z, b, i));
        by_ice = by_ice || there == ice;
        if ((there == ice) != own) {
          const int c[3] = {x - SS::cx(i), y - SS::cy(i), z - SS::cz(i)};
          int d[3];
          for (int a = 0; a < 3; ++a) d[a] = a >= SS::dim ? 0 : c[a] < 0 ? -1 : c[a] >= B ? 1 : 0;
          const bool inside = d[0] == 0 && d[1] == 0 && d[2] == 0;
          const bool same = inside || nbr((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1), b) >= 0;
          meets = same && meets < 2 ? 1 : 2;
        }
      }
      H += k[i];
    }
    return H;
  }
};

template <class S, class Exec, class Real, int B>
template <class T>
IceLaw<T> RefinedKokkosSolver<S, Exec, Real, B>::ice_law() const {
  const Ice& p = ice_.law;
  return {T(p.melting_point), T(p.latent_heat), T(p.heat_capacity), T(p.conductivity),
          T(scalars_[p.temperature].diffusivity), T(p.melting_slope)};
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::ice_pull(int L) const {
  const Level& l = levels_[L];
  return IcePull<SS, B, Real, FView, FlagView, TableView, NbrView>{
      l.sc[ice_.law.temperature].h_old, l.flags, table_, l.nbr, ice_.id, ice_.law.temperature, ice_law().part};
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_ice(const char* what) const {
  const bool salted = ice_.law.salt >= 0;  // then Level::force holds the buoyancy of the salt, which the ice knows
  std::string no;
  if (two_.on) no = "two fluids";
  else if (scalars_.size() > (ice_.law.salt >= 0 ? 2u : 1u)) no = "other scalars than the temperature and the salt";
  else if (ibm_.num_bodies() > 0) no = "moving bodies";
  else if (!wall_bodies_.empty()) no = "bodies with interpolated walls (use the staircase wall)";
  else if (next_porous_ > kFirstPorousId || brinkman_) no = "porous zones";
  else if (tracers_.any()) no = "particles";
  else if (sponge_on() || rotation_on() || source_on(ice_.law.temperature) || has_force_formula() ||
           (salted ? on_any_level([](const Level& l) { return l.given.f[0].data() != nullptr; }) : force_field_on()))
    no = "a source, a sponge, or a force that differs from cell to cell";
  else if (has_viscosity()) no = "a viscosity formula";
  else if (scalars_[ice_.law.temperature].prandtl > 0.0 || (ice_.law.salt >= 0 && scalars_[ice_.law.salt].prandtl > 0.0))
    no = "an eddy diffusivity";
  if (!no.empty())
    throw std::logic_error(std::string("lattiflow::RefinedSolver::") + what + ": ice on refined grids does not support " +
                           no + " yet");
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::add_ice(const Ice& p, const ScalarFn& share) {
  const auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("lattiflow::RefinedSolver::add_ice: ") + what);
  };
  require_built("add_ice");
  need(!ice_.on, "the solver has ice already; give all of it in one call");
  need(flat_ice_.empty(), "flat ice and ice of a region do not work together yet");
  need(bool(share), "empty function");
  need(p.latent_heat > 0.0, "latent_heat must be > 0");
  need(p.conductivity > 0.0, "conductivity must be > 0");
  need(p.heat_capacity > 0.0, "heat_capacity must be > 0");
  need(std::isfinite(p.melting_point), "melting_point must be a finite number");
  need(!info(p.temperature, "add_ice").fv, "the temperature needs ScalarScheme::Lattice");
  if (p.salt >= 0) {
    need(p.salt != p.temperature && info(p.salt, "add_ice").fv,
         "the salt needs a scalar of a finite-volume scheme (ScalarScheme::Weno5, Muscl, ...)");
    need(std::ldexp(8.0 * D * info(p.salt, "add_ice").diffusivity, num_levels() - 1) <= 1.0,
         "the diffusivity of the salt must be <= 1 / (8 dim 2^L) with the finest level L");
  }
  need(std::isfinite(p.melting_slope) && p.melting_slope >= 0.0, "melting_slope must be >= 0: salt lowers the melting point");
  need(p.melting_slope == 0.0 || p.salt >= 0, "melting_slope needs a salinity (salt)");
  ice_.law = p;
  check_ice("add_ice");
  std::vector<std::vector<double>> vals = padded_values(share);
  for (const auto& v : vals)
    need(std::all_of(v.begin(), v.end(), [](double a) { return a >= 0.0 && a <= 1.0; }),
         "the share of ice must lie between 0 and 1 in every cell");
  if (ice_.id == 0) ice_.id = add_boundary({BoundaryType::Wall});  // else given again on new blocks (adaptive_start())
  ice_.share = share;
  has_boundaries_ = true;
  ice_.phi.clear();
  ice_.salt.clear();
  for (int L = 0; L < num_levels(); ++L) {
    Level& l = levels_[L];
    ice_.phi.emplace_back("lattiflow::refined_water", Shape::cells, l.nblocks);
    if (p.salt >= 0) ice_.salt.emplace_back("lattiflow::refined_ice_salt", Shape::cells, l.nblocks);
    const auto water = Kokkos::create_mirror_view(ice_.phi[L]);
    const auto ids = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags);
    for (int b = 0; b < l.nblocks; ++b)
      for (int c = 0; c < Shape::cells; ++c) {
        const double v = vals[L][std::size_t(b) * Shape::cells + c];
        water(c, b) = Real(1.0 - v);
        if (v > 0.5 && !is_boundary(ids(c, b))) ids(c, b) = ice_.id;
      }
    Kokkos::deep_copy(ice_.phi[L], water);
    Kokkos::deep_copy(l.flags, ids);
    if (kOnCpu<Exec>) find_near(l);
  }
  ice_.next = FlagView("lattiflow::refined_ice_ids", Shape::cells, levels_.back().nblocks);
  ice_.on = true;
  if (p.salt >= 0) {
    ice_.give = CView("lattiflow::refined_ice_give", Shape::cells, levels_.back().nblocks);
    fv_tables();
    set_fv_values(p.salt);
  }
  init_moments();
  init_scalar_moments(p.salt >= 0 ? p.salt : p.temperature);
  count_ice();
}

// The populations of the temperature in equilibrium, from the value c and the share of water.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_heat(int L, bool salt) {
  const auto& sc = levels_[L].sc[ice_.law.temperature];
  const FView h = sc.h, h2 = sc.h_old;
  const CView c = sc.c, water = ice_.phi[L], held = salty() ? ice_.salt[L] : CView();
  const CView salinity = salty() ? levels_[L].sc[ice_.law.salt].c : CView();
  const FlagView flags = levels_[L].flags;
  const CellId ice = ice_.id;
  const bool new_salt = salt;
  const IceLaw<Real> law = ice_law();
  Kokkos::parallel_for(
      "lattiflow::refined_ice_fill", Policy(0, Shape::cells * index_t(levels_[L].nblocks)),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::cells, p = idx - b * index_t(Shape::cells);
        Real T, phi = water(p, b), a = 0;
        if (salinity.data() != nullptr) {
          const bool frozen = flags(p, b) == ice;
          if (new_salt) held(p, b) = frozen ? salinity(p, b) * phi : Real(0);
          a = law.slope * (frozen ? held(p, b) : salinity(p, b) * phi);
        }
        const Real H = law.heat(c(p, b), phi, a);
        if (salinity.data() != nullptr && phi >= Real(1))
          T = H - law.latent;
        else
          law.state(H, a, T, phi);
        c(p, b) = T;
        for (int i = 0; i < SS::Q; ++i)
          h(p, i, b) = h2(p, i, b) = ice_feq<SS>(i, law.part, H, T, Real(0), Real(0), Real(0), Real(0));
      });
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_records(int L, const MView& out) {
  const Level& l = levels_[L];
  if (l.mom_cells.extent(0) == 0) return;
  const auto pull = ice_pull(L);
  const CellList cells = l.mom_cells;
  const CView c = l.sc[ice_.law.temperature].c;
  const FlagView flags = l.flags;
  const CellId ice = ice_.id;
  const int at = kMoments<S::dim> + ice_.law.temperature * kScalarMoments<S::dim>;
  Kokkos::parallel_for(
      "lattiflow::refined_ice_records", Kokkos::RangePolicy<Exec>(0, cells.extent(0)), KOKKOS_LAMBDA(const int k) {
        const int p = cells(k, 0), b = cells(k, 1);
        if (is_boundary(flags(p, b)) && flags(p, b) != ice) return;
        int x, y, z, meets;
        Shape::place(p, x, y, z);
        Real h[SS::Q], J[3] = {0, 0, 0};
        bool by_ice;
        pull(x, y, z, b, h, by_ice, meets);
        for (int i = 1; i < SS::Q; ++i) {
          J[0] += h[i] * Real(SS::cx(i));
          J[1] += h[i] * Real(SS::cy(i));
          J[2] += h[i] * Real(SS::cz(i));
        }
        out(k, at) = c(p, b);
        for (int a = 0; a < S::dim; ++a) out(k, at + 1 + a) = J[a];
      });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_step(int L) {
  Level& l = levels_[L];
  const bool finest = L + 1 == num_levels();
  const int s = ice_.law.temperature;
  StoreMoments<S, Real, FView, FlagView, TableView, MView, CellList, NbrView, ScalarsT, B> flow{
      l.old, l.flags, table_, l.mom_cells, l.mom_new, l.nbr, scalars_for(L, false)};
  flow.omega = l.omega;
  flow.lev = Real(std::ldexp(1.0, -L));
  flow.bc_u = l.bc_u;
  const auto pull = ice_pull(L);
  const FView out = l.sc[s].h;
  const CView c = l.sc[s].c, water = ice_.phi[L], held = salty() ? ice_.salt[L] : CView();
  const FView salinity = salty() ? fv_.levels[L].sc.at(ice_.law.salt).now : FView();
  const Kokkos::Array<CView, 3> force{l.force.f[0], l.force.f[1], l.force.f[2]};  // the buoyancy of the salt
  const FlagView flags = l.flags, next = ice_.next;
  const IceLaw<Real> law = ice_law();
  const CellId ice = ice_.id;
  const Buoyancy<Real> buoy = scalars_for(L, false).buoy;
  const Real ref = Real(scalars_[s].reference), scale = Real(std::ldexp(1.0, L));
  long long changed = 0, bad = 0;
  Kokkos::parallel_reduce(
      "lattiflow::refined_ice_step", Policy(0, Shape::interior * index_t(l.nblocks)),
      KOKKOS_LAMBDA(const index_t idx, long long& n, long long& wrong) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int p = Shape::index(x, y, z);
        const CellId id = flags(p, b);
        if (finest) next(p, b) = id;
        if (is_boundary(id) && id != ice) return;
        Real j[3] = {0, 0, 0};
        double r = 1;
        if (id != ice) {  // rho u, with the force of this step
          Real g[S::Q];
          flow.pull(p, b, x, y, z, g);
          for (int i = 1; i < S::Q; ++i) {
            j[0] += g[i] * Real(S::cx(i));
            j[1] += g[i] * Real(S::cy(i));
            j[2] += g[i] * Real(S::cz(i));
          }
          for (int a = 0; a < 3; ++a) j[a] += Real(0.5) * (buoy.f0[a] + buoy.b[s][a] * c(p, b));
          if (salinity.data() != nullptr) {
            r = 0;
            for (int i = 0; i < S::Q; ++i) r += double(g[i]);
            for (int a = 0; a < S::dim; ++a)
              if (force[a].data() != nullptr) j[a] += Real(0.5) * force[a](p, b);
          }
        }
        Real h[SS::Q], T, phi;
        bool by_ice;
        int meets;
        const Real H = pull(x, y, z, b, h, by_ice, meets);
        const bool salted = salinity.data() != nullptr;
        const Real before = water(p, b);
        const int q = Weno::Shape::index(x, y, z);
        const Real M = !salted ? Real(0) : id == ice ? held(p, b) : Real(salinity(q, 0, b) * (r - 1.0 + before));
        law.state(H, law.slope * M, T, phi);
        bool turns = id == ice ? phi > Real(kIceOpen) : phi < Real(kIceClose);
        if (salted && id != ice && (!finest || before >= Real(1))) {  // water freezes beside ice or a wall only
          bool beside = false;
          for (int i = 1; i < SS::Q; ++i) beside = beside || is_boundary(flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b));
          turns = turns && beside;
          if (!finest || !beside) phi = 1, T = H - law.latent;
        }
        const Real odd = scale * law.odd(phi, Real(SS::cs2));
        const bool front = id == ice || by_ice || phi < Real(1);
        const Real even = front ? Real(0.25) / odd : Kokkos::min(odd, Real(0.25) / odd);
        const Real wm = Real(1) / (odd + Real(0.5)), wp = Real(1) / (even + Real(0.5));
        for (int i = 0; i < SS::Q; ++i) {
          const int o = SS::opp(i);
          const Real d = h[i] - ice_feq<SS>(i, law.part, H, T, j[0], j[1], j[2], ref),
                     e = h[o] - ice_feq<SS>(o, law.part, H, T, j[0], j[1], j[2], ref);
          out(p, i, b) = h[i] - Real(0.5) * (wp * (d + e) + wm * (d - e));
        }
        c(p, b) = T;
        water(p, b) = phi;
        if (salted && id != ice && finest) {
          if (turns)
            held(p, b) = M;
          else
            salinity(q, 0, b) = Real(M / (r - 1.0 + phi));
        }
        if (meets == 2 || (!finest && (meets > 0 || turns))) ++wrong;
        if (!finest || !turns) return;
        next(p, b) = id == ice ? kFluid : ice;
        ++n;
      },
      changed, bad);
  if (bad > 0)
    throw std::runtime_error("lattiflow::RefinedSolver: the surface of the ice is not on the finest level (" +
                             std::to_string(bad) + " cells of level " + std::to_string(L) +
                             "): refine the whole region where ice melts or water freezes; with "
                             "adaptive refinement look at the blocks more often (every)");
  ice_records(L, l.mom_new);
  if (changed > 0) ice_change();
  if (salty() && finest) fv_.copy_halo(L, salinity);  // the force and the level above read it
}

// New ids on the finest level: water that appears is at rest, with the mean density of the water beside it.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_change() {
  Level& l = levels_.back();
  const FView f = l.cur;
  const FlagView flags = l.flags, next = ice_.next;
  const NbrView nbr = l.nbr;
  const CellId ice = ice_.id;
  const bool salted = salty();
  const CView water = ice_.phi.back(), held = salted ? ice_.salt.back() : CView();
  const FView salinity = salted ? fv_.levels.back().sc.at(ice_.law.salt).now : FView();
  const FView was = salted ? fv_.levels.back().sc.at(ice_.law.salt).old : FView();
  const Policy cells(0, Shape::interior * index_t(l.nblocks));
  Kokkos::parallel_for(
      "lattiflow::refined_ice_opens", cells, KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        const int p = Shape::index(x, y, z);
        if (flags(p, b) != ice || next(p, b) == ice) return;
        double sum = 0;
        int n = 0;
        for (int i = 1; i < S::Q; ++i) {
          if (is_boundary(flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b))) continue;
          ++n;
          for (int k = 0; k < S::Q; ++k) sum += double(read_at<S, B, Real>(f, nbr, x, y, z, b, i, k));
        }
        const double rho = n > 0 ? sum / n : 1.0;
        for (int k = 0; k < S::Q; ++k) f(p, k, b) = Real(S::w(k) * rho);
        if (!salted) return;
        const int q = Weno::Shape::index(x, y, z);
        salinity(q, 0, b) = was(q, 0, b) = Real(held(p, b) / (rho - 1.0 + water(p, b)));
        held(p, b) = 0;
      });
  Kokkos::parallel_for(
      "lattiflow::refined_ice_ids", cells, KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
        flags(Shape::index(x, y, z), b) = next(Shape::index(x, y, z), b);
      });
  Kokkos::parallel_for(  // the halo cells, from the block beside
      "lattiflow::refined_ice_halo_ids", Policy(0, Shape::cells * index_t(l.nblocks)),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::cells, p = idx - b * index_t(Shape::cells);
        int c[3], d[3];
        Shape::place(p, c[0], c[1], c[2]);
        for (int a = 0; a < 3; ++a) d[a] = a >= D ? 0 : c[a] < 0 ? -1 : c[a] >= B ? 1 : 0;
        if (d[0] == 0 && d[1] == 0 && d[2] == 0) return;
        const int nb = nbr((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1), b);
        if (nb >= 0) flags(p, b) = flags(Shape::index(c[0] - d[0] * B, c[1] - d[1] * B, c[2] - d[2] * B), nb);
      });
  if (kOnCpu<Exec>) find_near(l);
  if (salted) ice_salt_ids();
  ice_.moved = true;
}

// The number of fluid cells, after cells have changed.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::count_ice() {
  for (Level& l : levels_) {
    const FlagView flags = l.flags;
    Kokkos::parallel_reduce(
        "lattiflow::refined_ice_count", Policy(0, Shape::interior * index_t(l.nblocks)),
        KOKKOS_LAMBDA(const index_t idx, long long& n) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - b * index_t(Shape::interior), x, y, z);
          n += !is_boundary(flags(Shape::index(x, y, z), b));
        },
        l.fluid);
  }
  ice_.moved = false;
}

// The temperature in the ice and the salt it holds, where the outputs have the value of a wall; s = -1: the share
// of water.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ice_values(int L, int s, const ValuesView& d) const {
  const Level& l = levels_[L];
  const bool water = s < 0;
  const CView v = water ? ice_.phi[L] : is_ice(s) ? l.sc[s].c : ice_.salt[L];
  const FlagView flags = l.flags;
  const CellId ice = ice_.id;
  Kokkos::parallel_for(
      "lattiflow::refined_ice_values", Policy(0, Shape::interior * index_t(l.nblocks)),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior, r = idx - b * index_t(Shape::interior);
        int x, y, z;
        Shape::coords(r, x, y, z);
        const int p = Shape::index(x, y, z);
        const CellId id = flags(p, b);
        if (id == ice || (water && !is_boundary(id)))
          d(b, r, 0) = double(v(p, b));
        else if (water)
          d(b, r, 0) = 1.0;
      });
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::liquid_fraction(int level) const {
  if (!ice_.on) throw std::logic_error("lattiflow::RefinedSolver::liquid_fraction: call add_ice() first");
  return sample(level, kWater);
}

}  // namespace lattiflow::detail
