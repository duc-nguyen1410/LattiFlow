// RefinedKokkosSolver: tracers and grains (particles.hpp).
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_tracers(bool grains) const {
  if (next_porous_ > kFirstPorousId || ibm_.any_porous())
    throw std::logic_error("lattiflow::RefinedSolver::add_particles: particles cannot be combined with porous "
                           "zones or porous shapes yet");
  if (brinkman_)
    throw std::logic_error("lattiflow::RefinedSolver::add_particles: particles cannot be combined with a "
                           "Brinkman field (set_brinkman)");
  if (grains && (two_.on || has_viscosity() || rotation_on() || sponge_w_[3] != 0.0 || sponge_w_[4] != 0.0 ||
                 sponge_w_[5] != 0.0))
    throw std::logic_error("lattiflow::RefinedSolver::add_particles: particles with a weight cannot be combined "
                           "with two fluids, a viscosity per cell or a rotation");
}

// What the tracers need of the blocks: the tree, the wall numbers, room for the velocity.
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_tracer_blocks() {
  tracer_blocks_known_ = true;
  BlockTree<D> tree(nb_);
  for (int L = 0; L < num_levels(); ++L)
    levels_[L].for_each_place([&](const std::array<int, 3>& c, int b) {
      tree.nodes[tree.make({L, c[0], c[1], c[2]})].block = b;
    });
  TracerSampler& U = tracer_sampler_;
  U = TracerSampler{};
  for (int a = 0; a < 3; ++a) U.nb[a] = nb_[a];
  U.tree = TreeView("lattiflow::tracer_tree", tree.nodes.size());
  const auto h = Kokkos::create_mirror_view(U.tree);
  for (std::size_t n = 0; n < tree.nodes.size(); ++n) h(n, 0) = tree.nodes[n].child, h(n, 1) = tree.nodes[n].block;
  Kokkos::deep_copy(U.tree, h);
  std::set<CellId> curved;
  for (const WallBody& w : wall_bodies_) curved.insert(w.id);
  const auto kinds = wall_kinds<DeviceT>(table_host_, curved);
  for (int L = 0; L < num_levels(); ++L) {
    const Level& l = levels_[L];
    U.old[L] = ValuesView("lattiflow::tracer_field", l.nblocks, Shape::interior, 3);
    U.now[L] = ValuesView("lattiflow::tracer_field", l.nblocks, Shape::interior, 3);
    if (!has_boundaries_) continue;
    U.wall[L] = TracerWalls("lattiflow::tracer_walls", l.nblocks, Shape::interior);
    const auto wall = U.wall[L];
    const FlagView flags = l.flags;
    const NbrView nbr = l.nbr;
    const BlockLinks<DeviceT> links = l.links;
    Kokkos::parallel_for(
        "lattiflow::tracer_walls", Policy(0, Shape::interior * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior, r = idx - b * Shape::interior;
          int x, y, z;
          Shape::coords(r, x, y, z);
          const int p = Shape::index(x, y, z);
          wall(b, r) = wall_number<S>(
              flags(p, b), kinds, [&](int i) { return links.frac(links.at(p, b), i); },
              [&](int i) {  // the cell at +c_i, in this block or the one beside it
                const int c[3] = {x + S::cx(i), y + S::cy(i), z + S::cz(i)};
                int d[3];
                for (int a = 0; a < 3; ++a) d[a] = a >= D ? 0 : c[a] < 0 ? -1 : c[a] >= B ? 1 : 0;
                const bool own = d[0] == 0 && d[1] == 0 && d[2] == 0;
                const int n = own ? b : nbr((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1), b);
                if (n < 0) return -1.0;
                return links.frac(links.at(Shape::index(c[0] - d[0] * B, c[1] - d[1] * B, c[2] - d[2] * B), n),
                                  S::opp(i));
              });
        });
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_tracer_field() {
  for (int s = 0; s < int(scalars_.size()); ++s)  // their buoyancy is part of the velocity
    for (int L = 0; scalars_[s].fv && L < num_levels(); ++L) fv_copy(L, s, false);
  for (int L = 0; L < num_levels(); ++L) values_on_device(L, 1, tracer_sampler_.now[L]);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::start_tracers() {
  check_tracers(tracers_.any_grains());
  if (!tracer_blocks_known_) find_tracer_blocks();
  fill_tracer_field();
  tracers_.start_run(tracer_sampler_);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::step_tracers() {
  std::swap(tracer_sampler_.old, tracer_sampler_.now);
  fill_tracer_field();
  tracers_.step(tracer_sampler_, gravity_, tracer_viscosity());
}

template <class S, class Exec, class Real, int B>
int RefinedKokkosSolver<S, Exec, Real, B>::add_particles(const std::vector<double>& start, double diameter,
                                                          double density) {
  require_built("add_particles");
  check_tracers(diameter != 0.0);
  if (!tracer_blocks_known_) find_tracer_blocks();
  return tracers_.add(start, diameter, density, [&](const auto& fn) {
    fill_tracer_field();
    fn(tracer_sampler_);
  });
}

}  // namespace lattiflow::detail
