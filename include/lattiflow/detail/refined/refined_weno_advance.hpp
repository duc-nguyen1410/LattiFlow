// The kernels of RefinedWeno (refined_weno.hpp): finite-volume scalars on a refined grid.
//   FvCopyHalo ..... halo cells from a neighbour block of the same level
//   FvFineMean, FvFromFine .. halo cells inside a finer region: mean of the
//                    2^dim fine cells, extrapolated in time to the RK stage
//   FvFromCoarse ... halo cells inside a coarser region: conservative
//                    quadratic interpolation in space, linear in time
//   FvBoundFine, FvBoundCoarse .. limits on both for limited face values
//   FvStage ........ one Runge-Kutta stage on the interior cells; on a GPU in a short form in the
//                    blocks without boundary cells
//   FvFirstFlux .... correction of the first stage beside a finer level (limited face values)
//   FvFaceMass, FvFaceFlux, FvReflux .. mass and fluxes through the faces between
//                    two levels, and the correction of the coarse cells there: both
//                    levels then exchange the same amount
// Compiled only by the units with the group `fv` of CMakeLists.txt, once per lattice,
// precision and block size: they do not depend on the collision model.
#pragma once

#include "lattiflow/detail/refined/refined_weno.hpp"

namespace lattiflow::detail {

// v(cell, component, block), as the populations of a level.
template <int Dim, int B, class FView, class ListView, class NbrView>
struct FvCopyHalo {
  using Shape = FvShape<Dim, B>;
  FView v;
  ListView halo;  // (k, 0 .. 2): block-local position, (k, 3): direction 0 .. 26
  NbrView nbr;
  int nh, nc;
  KOKKOS_FUNCTION void operator()(const int idx) const {
    const int b = idx / nh, k = idx - b * nh, dir = halo(k, 3), nb = nbr(dir, b);
    if (nb < 0) return;
    const int x = halo(k, 0), y = halo(k, 1), z = halo(k, 2);
    const int dx = dir % 3 - 1, dy = (dir / 3) % 3 - 1, dz = dir / 9 - 1;
    const int p = Shape::index(x, y, z), q = Shape::index(x - dx * B, y - dy * B, z - dz * B);
    for (int c = 0; c < nc; ++c) v(p, c, b) = v(q, c, nb);
  }
};

template <int Dim, int B, class FView, class LinkView, class MeanView>
struct FvFineMean {
  FView fine;
  LinkView links;
  MeanView mean;  // (component, link)
  int nc;
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvLink l = links(k);
    constexpr int n = 1 << Dim;
    for (int c = 0; c < nc; ++c) {
      double sum = 0;
      for (int i = 0; i < n; ++i) sum += double(fine(l.q + FvShape<Dim, B>::child(i), c, l.qb));
      mean(c, k) = sum / n;
    }
  }
};

// The fine level has not moved yet when the coarse one steps: its mean at
// t + theta dt is extrapolated from those at t and t - dt.
template <class Real, class FView, class LinkView, class MeanView>
struct FvFromFine {
  FView v;
  LinkView links;
  MeanView mean, last;
  double theta;
  int nc;
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvLink l = links(k);
    for (int c = 0; c < nc; ++c)
      v(l.p, c, l.b) = Real(mean(c, k) + theta * (mean(c, k) - last(c, k)));
  }
};

// Value beyond the wall e of a cell of value C at it, along axis ax: a ghost value of the
// stencil (fv_cell_fluxes). d: difference to the next cell away from the wall, D: diffusivity
// of the level (FvWall::rise).
template <class Entry>
KOKKOS_FUNCTION double fv_beyond(const Entry& e, int s, int ax, double C, double d, double D) {
  const double un = ax == 0 ? e.ux : (ax == 1 ? e.uy : e.uz);
  const FvWall<double> w = fv_wall<double>(e, s, 1.0, un);
  return w.value ? 2.0 * w.c - C : (w.slope ? C + w.rise(C, d, D, false) : C);
}

// Diffusivity in cell q of block b, per step: D, and the mean of the eddy diffusivity over the steps
// that `eddy` covers.
template <class Eddy>
KOKKOS_FORCEINLINE_FUNCTION double fv_cell_d(double D, const Eddy& eddy, int q, int b) {
  if constexpr (Eddy::on) D += double(eddy.share) * double(eddy.sum(q, 0, b));
  return D;
}

// Mean of the parabola through the cell and its neighbours over one half of the
// cell: c +- (c_+ - c_-) / 8 per axis (Taylor: third order), and the mixed
// second derivative. The 2^dim children sum up to the coarse cell exactly. A
// neighbour in a wall is the value beyond the wall, as in the stencil.
template <int Dim, int B, class Real, class FView, class LinkView, class FlagView, class TableView,
          class Eddy>
struct FvFromCoarse {
  using Shape = FvShape<Dim, B>;
  FView v, old, now;  // this level; the coarse one at t_c and t_c + dt_c
  LinkView links;
  FlagView flags;  // of the coarse level
  TableView table;
  double w;  // weight of `now`
  int s;     // scalar
  int nc;
  double D;  // diffusivity of the coarse level
  Eddy eddy;

  // Beyond the wall on side o of cell q along axis ax, for the value val at the wall.
  KOKKOS_FUNCTION double mirror(const FView& f, int q, int b, int c, int ax, int o, double val,
                                double Dq) const {
    const int st = o * Shape::stride(ax);
    const double d = is_boundary(flags(q - st, b)) ? 0.0 : double(f(q, c, b)) - double(f(q - st, c, b));
    return fv_beyond(table(flags(q + st, b)), s, ax, val, d, Dq);
  }
  KOKKOS_FUNCTION double at(const FView& f, int q, int b, int c, int ax, int o, double Dq) const {
    const int n = q + o * Shape::stride(ax);
    return is_boundary(flags(n, b)) ? mirror(f, q, b, c, ax, o, double(f(q, c, b)), Dq) : double(f(n, c, b));
  }
  KOKKOS_FUNCTION double child(const FView& f, const FvLink& l, int c) const {
    const double c0 = double(f(l.q, c, l.qb)), Dq = fv_cell_d(D, eddy, l.q, l.qb);
    double sum = c0;
    for (int a = 0; a < Dim; ++a) {
      const double sa = ((l.sub >> a) & 1) ? 1.0 : -1.0;
      sum += sa * 0.125 * (at(f, l.q, l.qb, c, a, 1, Dq) - at(f, l.q, l.qb, c, a, -1, Dq));
      for (int e = a + 1; e < Dim; ++e) {
        const double se = ((l.sub >> e) & 1) ? 1.0 : -1.0;
        double mixed = 0;
        for (int oa = -1; oa <= 1; oa += 2)
          for (int oe = -1; oe <= 1; oe += 2) {
            const int qa = l.q + oa * Shape::stride(a), qe = l.q + oe * Shape::stride(e);
            double d;
            if (!is_boundary(flags(qa, l.qb)))
              d = at(f, qa, l.qb, c, e, oe, Dq);
            else if (!is_boundary(flags(qe, l.qb)))
              d = at(f, qe, l.qb, c, a, oa, Dq);
            else
              d = mirror(f, l.q, l.qb, c, a, oa, mirror(f, l.q, l.qb, c, e, oe, c0, Dq), Dq);
            mixed += oa * oe * d;
          }
        sum += sa * se * mixed / 64.0;
      }
    }
    return sum;
  }
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvLink l = links(k);
    if (is_boundary(flags(l.q, l.qb))) {
      for (int c = 0; c < nc; ++c) v(l.p, c, l.b) = 0;
      return;
    }
    for (int c = 0; c < nc; ++c)
      v(l.p, c, l.b) = Real((1.0 - w) * child(old, l, c) + w * child(now, l, c));
  }
};

// Smallest and largest value of scalar s around cell (q, b), for limited face values: those of
// the fluid cells from `from` to `to` along every axis, and of the walls there with a fixed
// value or a Robin condition (C_inf). lo, hi: a value to start with. at(n): value in cell n.
// beyond = 1: a wall counts with the value beyond it, as far from the start value as a cell is.
template <int Dim, int B, class FlagView, class TableView, class At>
KOKKOS_FUNCTION void fv_range(const FlagView& flags, const TableView& table, int s, int q, int b,
                              int from, int to, const At& at, double& lo, double& hi,
                              double beyond = 0.0) {
  using Shape = FvShape<Dim, B>;
  const double c = lo;
  for (int z = Dim == 3 ? from : 0; z <= (Dim == 3 ? to : 0); ++z)
    for (int y = from; y <= to; ++y)
      for (int x = from; x <= to; ++x) {
        const int n = q + x + y * Shape::stride(1) + z * Shape::stride(2);
        const CellId id = flags(n, b);
        if (is_boundary(id)) {
          const auto& e = table(id);
          const bool robin = e.scalar_type[s] == kScRobin && e.scalar_transfer[s] > 0;
          if (e.scalar_type[s] != kScValue && !robin) continue;
        }
        double v = is_boundary(id) ? double(table(id).scalar_value[s]) : at(n);
        if (is_boundary(id)) v += beyond * (v - c);
        lo = Kokkos::fmin(lo, v);
        hi = Kokkos::fmax(hi, v);
      }
}

// Limited face values, after FvFromFine: the extrapolated mean stays in the range of the
// fine cells around.
template <int Dim, int B, class Real, class FView, class LinkView, class MeanView, class FlagView,
          class TableView>
struct FvBoundFine {
  FView v;
  LinkView links;
  MeanView mean;
  FView fine;  // values and ids of the finer level
  FlagView flags;
  TableView table;
  int s;  // scalar
  int nc;
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvLink l = links(k);
    for (int c = 0; c < nc; ++c) {
      double lo = mean(c, k), hi = lo;
      fv_range<Dim, B>(flags, table, s, l.q, l.qb, -1, 2,
                       [&](int n) { return double(fine(n, c, l.qb)); }, lo, hi);
      v(l.p, c, l.b) = Real(Kokkos::fmin(Kokkos::fmax(double(v(l.p, c, l.b)), lo), hi));
    }
  }
};

// Limited face values, after FvFromCoarse: a child differs from the value of its coarse cell by
// at most kChild times the distance of that value to the nearest bound of the cells around it.
// The fine cells beside the cell can then take no more out of it than its own scheme
// (kFvSlope), and it keeps the bounds. In a linear field a child differs by 1/4 of that
// distance, so that nothing is cut where the scalar is smooth, but at a maximum or minimum.
// The coarse value also moves within its window, with what the coarser level itself expects to
// come through the faces between the levels; the finer level can find another flux there. So what it
// takes is measured by the value C_0 at the start of the window, too, with the distance d of C_0
// to the nearest bound around: the child c beside the face is within near * d of C_0, and, in a second
// pass (`behind`), the child b behind it such that c + kFvUp (c - b), the largest value at the
// face, is within give * d of C_0. This cuts nothing in a linear field either, where c moves by up
// to 1/4 + (outflow of the cell) of d and the value at the face by 0.58.
// A wall with a fixed flux sets no bound: the value beyond it (fv_beyond) counts as one. The value of
// a wall that holds it is only half a cell away. For the first two limits it counts twice as far, or a
// straight line would be bent beside the wall; `give` is measured by the distance itself.
template <int Dim, int B, class Real, class FView, class LinkView, class FlagView, class TableView,
          class Eddy>
struct FvBoundCoarse {
  FView v, old, now;
  LinkView links;
  FlagView flags;  // ids of the coarser level
  TableView table;
  double w;  // weight of `now`
  int s;     // scalar
  int nc;
  double D;  // diffusivity of the coarser level
  double near, give;  // Field::near, give
  bool behind;
  Eddy eddy;
  static constexpr double kChild = 0.3;
  // mid: the coarse cell of link l at (1 - w1) old + w1 now; returns its distance to the nearest
  // bound of the cells around it. beyond: see fv_range.
  KOKKOS_FUNCTION double range(const FvLink& l, int c, double w1, double beyond, double& mid) const {
    const auto at = [&](int n) {
      return (1.0 - w1) * double(old(n, c, l.qb)) + w1 * double(now(n, c, l.qb));
    };
    mid = at(l.q);
    double lo = mid, hi = mid;
    fv_range<Dim, B>(flags, table, s, l.q, l.qb, -1, 1, at, lo, hi, beyond);
    for (int i = 0; i < 2 * Dim; ++i) {
      const int st = (i % 2 ? 1 : -1) * FvShape<Dim, B>::stride(i / 2);
      const CellId id = flags(l.q + st, l.qb);
      if (!is_boundary(id) || table(id).scalar_type[s] != kScFlux) continue;
      const double d = is_boundary(flags(l.q - st, l.qb)) ? 0.0 : mid - at(l.q - st);
      const double v = fv_beyond(table(id), s, i / 2, mid, d, fv_cell_d(D, eddy, l.q, l.qb));
      lo = Kokkos::fmin(lo, v);
      hi = Kokkos::fmax(hi, v);
    }
    return Kokkos::fmin(mid - lo, hi - mid);
  }
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvLink l = links(k);
    if (is_boundary(flags(l.q, l.qb))) return;
    int x[3], layer = 0, in = 0;  // layer of the halo cell (0: at an edge), step towards the block
    fv_coords<Dim, B>(l.p, x[0], x[1], x[2]);
    for (int a = 0, n = 0; a < Dim; ++a) {
      const int far = x[a] < 0 ? -x[a] : x[a] - B + 1;
      if (far <= 0) continue;
      layer = ++n == 1 ? far : 0;
      in = x[a] < 0 ? FvShape<Dim, B>::stride(a) : -FvShape<Dim, B>::stride(a);
    }
    for (int c = 0; c < nc; ++c) {
      Real& u = v(l.p, c, l.b);
      double mid, start;
      if (!behind) {
        const double most = kChild * range(l, c, w, 1.0, mid);
        u = Real(Kokkos::fmin(Kokkos::fmax(double(u), mid - most), mid + most));
        if (layer != 1) continue;
        const double d = Kokkos::fmin(near * range(l, c, 0.0, 1.0, start), give * range(l, c, 0.0, 0.0, start));
        u = Real(Kokkos::fmin(Kokkos::fmax(double(u), start - d), start + d));
      } else if (layer == 2) {
        const double d = give * range(l, c, 0.0, 0.0, start), next = double(v(l.p + in, c, l.b));
        u = Real(Kokkos::fmin(Kokkos::fmax(double(u), next - (start + d - next) / kFvUp),
                              next + (next - start + d) / kFvUp));
      }
    }
  }
};

// Values, walls and mass fluxes of fluid cell (x, y, z) of block b along axis ax, for
// the rules of weno_scalar.hpp. bc_u: inlet velocities (cell with the one-cell halo, a, block).
// dt: flow steps of the window; walls: the block has boundary cells; R: reach of the face values.
template <int Dim, int B, int R, class Real, class FView, class FlagView, class TableView>
KOKKOS_FUNCTION FvAxis<Real, R> fv_block_axis(const FView& c, const FView& js, const FView& bc_u,
                                              const FlagView& flags, const TableView& table, int s,
                                              Real dt, bool walls, int x, int y, int z, int b, int ax) {
  using Shape = FvShape<Dim, B>;
  using Block = BlockShape<Dim, B, Real>;
  const int p = Shape::index(x, y, z), st = Shape::stride(ax);
  FvAxis<Real, R> r;
  r.v[R] = c(p, 0, b);
  r.jlo = js(Block::index(x, y, z), ax, b);
  r.jhi = js(Block::index(x + (ax == 0), y + (ax == 1), z + (ax == 2)), ax, b);
  for (int side = -1; side <= 1; side += 2)
    for (int k = 1; k <= R; ++k) {
      const int q = p + side * k * st;
      const CellId id = walls ? flags(q, b) : kFluid;
      if (is_boundary(id)) {
        const auto& e = table(id);
        Real un = ax == 0 ? e.ux : (ax == 1 ? e.uy : e.uz);
        if (k == 1 && e.profile && bc_u.data() != nullptr)
          un = e.amp * bc_u(Block::index(x + (ax == 0) * side, y + (ax == 1) * side,
                                         z + (ax == 2) * side), ax, b);
        (side < 0 ? r.lo : r.hi) = k;
        (side < 0 ? r.wlo : r.whi) = fv_wall(e, s, dt, dt * un);
        break;
      }
      r.v[R + side * k] = c(q, 0, b);
    }
  return r;
}

// D dt for the fluxes of cell (p, b) along axis ax (x), D: that of the scalar times dt.
template <int Dim, int B, class Real, class Eddy, int R>
KOKKOS_FORCEINLINE_FUNCTION auto fv_block_d(Real D, const Eddy& eddy, int p, int b, int ax,
                                            const FvAxis<Real, R>& x) {
  if constexpr (Eddy::on)
    return fv_eddy_axis<R>(D, eddy.share, x.lo, x.hi, [&](int k) {
      return Real(eddy.sum(p + k * FvShape<Dim, B>::stride(ax), 0, b));
    });
  else
    return D;
}

// One RK stage on the interior cells of a level (ScalarStage of weno_scalar.hpp).
template <int Dim, int B, class Faces, class Real, class FView, class CView, class RView,
          class FlagView, class TableView, class Eddy>
struct FvStage {
  using Shape = FvShape<Dim, B>;
  static constexpr bool kEddy = Eddy::on, kParts = Faces::parts || kEddy;
  Faces faces;
  FView c0, c, out, js, bc_u;
  RView r0, r1;
  CView ex;
  FlagView flags;
  TableView table;
  Kokkos::View<bool*, typename FView::device_type> walls;
  CView sig, tf;  // sponge layer: rate per step, target field (or empty: target)
  Real target = 0;
  CView q;  // per-cell source (cell with the one-cell halo, block), or empty
  int s = 0;
  Real dt = 1, D = 0, rate = 0, g[3] = {0, 0, 0};
  FvPart part;  // of the window that the stage covers; dt: its flow steps
  FvRk<Real> rk;
  FView anti;       // Field::anti, for a step whose values limit() puts in the bounds, or empty
  Real weight = 1;  // of the stage (fv_weight)
  Eddy eddy;
  // D dt for the fluxes of cell (p, b): one number, or with an eddy diffusivity FvCellD.
  KOKKOS_FUNCTION auto diffusivity(int p, int b, const FvAxis<Real, Faces::reach> (&axis)[3]) const {
    if constexpr (Eddy::on) {
      FvCellD<Real> d;
      for (int ax = 0; ax < Dim; ++ax) d.axis[ax] = fv_block_d<Dim, B>(dt * D, eddy, p, b, ax, axis[ax]);
      return d;
    } else {
      return dt * D;
    }
  }
  // The new value of cell p from the sum of its fluxes; r: its index with the one-cell halo.
  KOKKOS_FORCEINLINE_FUNCTION void advance(int p, int r, int blk, Real cc, double rho0, double rho1,
                                           Real div, const Real (&flux)[3]) const {
    const Real Q = fv_source(Dim, dt, rate, q.data() != nullptr ? Real(q(r, blk)) : Real(0),
                             sig.data() != nullptr ? Real(sig(r, blk)) : Real(0),
                             tf.data() != nullptr ? Real(tf(r, blk)) : target, cc, g, flux);
    out(p, 0, blk) = rk.advance(Real(rho0), Real(rho1), c0(p, 0, blk), cc, Q - div);
  }
  KOKKOS_FORCEINLINE_FUNCTION void add(int p, int k, int blk, Real v) const {  // to the sums `anti`
    anti(p, k, blk) = rk.a == Real(0) ? v : anti(p, k, blk) + v;
  }
  // fv_cell_fluxes() and add_anti() along axis A in a block without boundary cells: every offset is
  // known to the compiler (why: weno_inner.hpp). last: the cell is the last one of its block along A.
  template <int A>
  KOKKOS_FORCEINLINE_FUNCTION void open_fluxes(int p, int r, int blk, bool last, Real cc, Real& div,
                                               Real (&flux)[3]) const {
    using Block = BlockShape<Dim, B, Real>;
    constexpr int R = Faces::reach, st = Shape::stride(A);
    constexpr int up = Block::index(A == 0, A == 1, A == 2) - Block::index(0, 0, 0);
    Real v[2 * R + 1];
    LATTIFLOW_UNROLL
    for (int k = -R; k <= R; ++k) v[R + k] = k == 0 ? cc : c(p + k * st, 0, blk);
    Real jlo = js(r, A, blk), jhi = js(r + up, A, blk);
    if constexpr (kParts) part.share(jlo, jhi);
    Real Dlo = dt * D, Dhi = Dlo;
    if constexpr (kEddy) {  // fv_eddy_axis()
      const Real nu = eddy.sum(p, 0, blk);
      Dhi += eddy.share * Real(0.5) * (nu + eddy.sum(p + st, 0, blk));
      Dlo += eddy.share * Real(0.5) * (nu + eddy.sum(p - st, 0, blk));
    }
    const Real fhi = fv_flux(faces, v + 1, jhi, Dhi), flo = fv_flux(faces, v, jlo, Dlo);
    if (anti.data() != nullptr) {
      const bool first = rk.a == Real(0);
      add(r, A, blk, fv_beyond_upwind(flo, jlo, v[R - 1], v[R], Dlo, weight, first));
      if (last) add(r + up, A, blk, fv_beyond_upwind(fhi, jhi, v[R], v[R + 1], Dhi, weight, first));
    }
    div += fhi - flo;
    flux[A] = Real(0.5) * (jlo + jhi);
  }
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    using Block = BlockShape<Dim, B, Real>;
    const int blk = idx / Block::interior;
    int x, y, z;
    Block::coords(idx - blk * Block::interior, x, y, z);
    const int p = Shape::index(x, y, z), r = Block::index(x, y, z);
    const Real cc = c(p, 0, blk);
    const bool wall = walls(blk);
    if constexpr (!kOnCpu<typename FView::execution_space>)
      if (!wall) {
        double rho0 = r0(r, blk), rho1 = r1(r, blk);
        Real div = 0, flux[3] = {0, 0, 0}, none = 0;
        if constexpr (kParts) part.density(rho0, rho1, none);
        open_fluxes<0>(p, r, blk, x == B - 1, cc, div, flux);
        open_fluxes<1>(p, r, blk, y == B - 1, cc, div, flux);
        if constexpr (Dim == 3) open_fluxes<2>(p, r, blk, z == B - 1, cc, div, flux);
        advance(p, r, blk, cc, rho0, rho1, div, flux);
        if (anti.data() != nullptr)
          add(r, Dim, blk, ((rk.a == Real(0) ? Real(1) : Real(0)) - weight) *
                               (sig.data() != nullptr ? dt * sig(r, blk) : Real(0)) * cc);
        return;
      }
    if (wall && is_boundary(flags(p, blk))) {
      out(p, 0, blk) = cc;
      return;
    }
    FvAxis<Real, Faces::reach> axis[3];
    for (int ax = 0; ax < Dim; ++ax) {
      axis[ax] = fv_block_axis<Dim, B, Faces::reach, Real>(c, js, bc_u, flags, table, s, dt, wall, x,
                                                           y, z, blk, ax);
      if constexpr (kParts) part.share(axis[ax].jlo, axis[ax].jhi);
    }
    double rho0 = r0(r, blk), rho1 = r1(r, blk);
    Real E = Real(ex(r, blk));
    if constexpr (kParts) part.density(rho0, rho1, E);
    Real flux[3] = {0, 0, 0};
    const auto d = diffusivity(p, blk, axis);
    const Real div = fv_divergence(faces, axis, Dim, E, d, flux);
    advance(p, r, blk, cc, rho0, rho1, div, flux);
    if (anti.data() != nullptr) add_anti(x, y, z, blk, axis, d);
  }
  // As ScalarStage::add_anti; a block has its upper faces too.
  template <int R, class Diffusivity>
  KOKKOS_FUNCTION void add_anti(int x, int y, int z, int blk, const FvAxis<Real, R> (&axis)[3],
                                const Diffusivity& d) const {
    using Block = BlockShape<Dim, B, Real>;
    fv_anti(
        Dim, axis, d, weight, rk.a == Real(0),
        sig.data() != nullptr ? dt * Real(sig(Block::index(x, y, z), blk)) : Real(0),
        [&](int ax) { return axis[ax].hi == 1 || (ax == 0 ? x : (ax == 1 ? y : z)) == B - 1; },
        [&](int ax, int side, Real v) {
          add(Block::index(x + (side == 1 && ax == 0), y + (side == 1 && ax == 1), z + (side == 1 && ax == 2)), ax, blk, v);
        });
  }
};

// Add the mass through the listed faces to the sums `reg`.
template <int Dim, int B, class FView, class FaceView, class SumView>
struct FvFaceMass {
  using Shape = BlockShape<Dim, B, typename FView::non_const_value_type>;
  FView js;
  FaceView faces;
  SumView reg;
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvFace f = faces(k);
    const int up = f.side > 0;
    int x, y, z;
    fv_coords<Dim, B>(f.p, x, y, z);
    reg(k) += double(js(Shape::index(x + up * (f.ax == 0), y + up * (f.ax == 1), z + up * (f.ax == 2)), f.ax, f.b));
  }
};

// Add weight * F of the listed faces to the sums `reg`.
template <int Dim, int B, class Faces, class Real, class FView, class FaceView, class FlagView,
          class TableView, class SumView, class Eddy>
struct FvFaceFlux {
  Faces scheme;
  FView c, js, bc_u;
  FaceView faces;
  FlagView flags;
  TableView table;
  SumView reg;
  int s;
  Real dt, D;
  FvPart part;
  double weight;
  Eddy eddy;
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvFace f = faces(k);
    int x, y, z;
    fv_coords<Dim, B>(f.p, x, y, z);
    FvAxis<Real, Faces::reach> a = fv_block_axis<Dim, B, Faces::reach, Real>(
        c, js, bc_u, flags, table, s, dt, true, x, y, z, f.b, f.ax);
    if constexpr (Faces::parts || Eddy::on) part.share(a.jlo, a.jhi);
    Real flo, fhi;
    fv_cell_fluxes(scheme, a, fv_block_d<Dim, B>(dt * D, eddy, f.p, f.b, f.ax, a), flo, fhi);
    reg(k) += weight * double(f.side < 0 ? flo : fhi);
  }
};

// The first stage of a coarse step with limited face values, in the cells beside the finer level:
// what goes through the face is what the fine cells give at the start of the window, not the flux
// from their means. A front between the first and the second row of them has not reached the coarse
// cell yet, and its value must not rise before (the finer level interpolates towards it).
template <int Dim, int B, class Faces, class Real, class FView, class RView, class FaceView,
          class FlagView, class TableView, class SumView, class Eddy>
struct FvFirstFlux {
  Faces scheme;
  FView c;                   // the values after the stage
  FView fine, js, bc_u;      // of the finer level, with
  FaceView faces, of_fine;   // 2^(dim-1) of its faces in a row per coarse face
  FlagView flags;
  TableView table;
  SumView mass, reg;  // through the coarse face: mass, and flux of the stage
  RView rho;
  int s;
  Real dt, D;  // on the finer level: flow steps of the window, diffusivity
  Eddy eddy;   // of the coarse level
  KOKKOS_FUNCTION void operator()(const int k) const {
    constexpr int n = 1 << (Dim - 1);
    const FvFace e = faces(k);
    Real d = dt * D;  // the finer level has twice the steps, and twice the eddy viscosity in its units
    if constexpr (Eddy::on) d += Real(4) * eddy.share * Real(eddy.sum(e.p, 0, e.b));
    int x, y, z;
    double sum = 0;
    for (int i = 0; i < n; ++i) {
      const FvFace f = of_fine(k * n + i);
      fv_coords<Dim, B>(f.p, x, y, z);
      FvAxis<Real, Faces::reach> a = fv_block_axis<Dim, B, Faces::reach, Real>(
          fine, js, bc_u, flags, table, s, dt, true, x, y, z, f.b, f.ax);
      (f.side < 0 ? a.jlo : a.jhi) = Real(2.0 * mass(k));
      Real flo, fhi;
      fv_cell_fluxes(scheme, a, d, flo, fhi);
      sum += double(f.side < 0 ? flo : fhi);
    }
    fv_coords<Dim, B>(e.p, x, y, z);
    const double flux = sum / (2 * n);
    Kokkos::atomic_add(&c(e.p, 0, e.b),
                       Real(e.side * (reg(k) - flux) / rho(BlockShape<Dim, B, Real>::index(x, y, z), e.b)));
    reg(k) = flux;
  }
};

// Coarse cells next to a finer level: what went through the face is what the
// fine cells lost or gained, the mean over their 2^(dim-1) faces and twice as many steps, mass and
// scalar alike: C = (rho C + sum dF) / (rho + sum dJ), so that a constant C stays.
// After a stage (rk) of a step over a `part` of the window that is
//   rho_e C = a rho_s c0 + b (rho_a c1 + R)
// with the densities of the coarser level. What the finer level found comes evenly over the window: at
// the time t of it (0 to 1) t sum dJ has to be added to the density.
// A cell can have more than one such face: its sums are kept at the first of them in the list
// (`first`), hence the passes: 0 clears them, 1 adds, 2 computes the new value.
template <int Dim, int B, class Real, class FView, class RView, class FaceView, class SumView,
          class IndexView, class PartView>
struct FvReflux {
  FView c, c0, c1;
  RView r0, r1;
  FaceView faces;
  IndexView first;
  SumView coarse, fine, jcoarse, jfine;  // fine: 2^(dim-1) faces in a row per coarse face
  PartView dc, dr;                       // sums of dF and dJ
  bool mass;                             // add up dJ too: the first correction of a window
  FvRk<double> rk;
  FvPart part;
  int pass;
  KOKKOS_FUNCTION double lost(const SumView& co, const SumView& fi, int k, double share) const {
    constexpr int n = 1 << (Dim - 1);
    double f = 0;
    for (int i = 0; i < n; ++i) f += fi(k * n + i);
    return co(k) - share * f / (2 * n);
  }
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvFace e = faces(k);
    if (pass == 0) {
      dc(k) = 0;
      if (mass) dr(k) = 0;
    } else if (pass == 1) {
      Kokkos::atomic_add(&dc(first(k)), Real(e.side * lost(coarse, fine, k, part.size)));
      if (mass) Kokkos::atomic_add(&dr(first(k)), Real(e.side * lost(jcoarse, jfine, k, 1.0)));
    } else if (first(k) == k) {
      int x, y, z;
      fv_coords<Dim, B>(e.p, x, y, z);
      const int p = BlockShape<Dim, B, Real>::index(x, y, z);
      const double at = part.from + part.size * rk.at, to = part.from + part.size * rk.to;
      const double r = to == 1.0 ? r1(p, e.b) : r0(p, e.b) + to * (r1(p, e.b) - r0(p, e.b));
      const double dj = double(dr(k));
      const double more = rk.b * (double(dc(k)) + double(c1(e.p, 0, e.b)) * (at * dj)) +
                          rk.a * double(c0(e.p, 0, e.b)) * (part.from * dj);
      c(e.p, 0, e.b) = Real((r * double(c(e.p, 0, e.b)) + more) / (r + to * dj));
    }
  }
};

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
template <class Stage>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::face_flux(
    const Stage& st, const FaceView& f, const SumView& reg, double weight) {
  if (f.extent(0) == 0 || weight == 0.0) return;
  using Faces = decltype(st.faces);
  using Eddy = decltype(st.eddy);
  Kokkos::parallel_for(
      "lattiflow::fv_face_flux", Range(0, f.extent(0)),
      FvFaceFlux<Dim, B, Faces, Real, FView, FaceView, FlagView, TableView, SumView, Eddy>{
          st.faces, st.c, st.js, st.bc_u, f, st.flags, st.table, reg, st.s, st.dt, st.D, st.part, weight,
          st.eddy});
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::copy_halo(int L, const FView& v) {
  const Level& l = levels[L];
  const int nh = int(halo_.extent(0)), nc = int(v.extent(1));
  Kokkos::parallel_for("lattiflow::fv_copy_halo", Range(0, index_t(nh) * l.nblocks),
                       FvCopyHalo<Dim, B, FView, ListView, NbrView>{v, halo_, l.nbr, nh, nc});
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::fill(
    int L, const FView& v, Field& f, const Field* coarse, double w, double theta, int s,
          const TableView& table) {
  Level& l = levels[L];
  const int nc = int(v.extent(1));
  copy_halo(L, v);
  if (l.fine.extent(0) > 0)
    Kokkos::parallel_for(
        "lattiflow::fv_from_fine", Range(0, l.fine.extent(0)),
        FvFromFine<Real, FView, LinkView, MeanView>{v, l.fine, f.mean, f.have_last ? f.last : f.mean,
                                                    theta, nc});
  if (l.fine.extent(0) > 0 && theta > 0.0 && fv_limited(f.faces)) {
    const Level& up = levels[L + 1];
    Kokkos::parallel_for(
        "lattiflow::fv_bound_fine", Range(0, l.fine.extent(0)),
        FvBoundFine<Dim, B, Real, FView, LinkView, MeanView, FlagView, TableView>{
            v, l.fine, f.mean, up.sc.at(s).now, up.flags, table, s, nc});
  }
  if (coarse != nullptr && !coarse->have_last && w > 1.0) w = 1.0;  // no earlier values
  if (coarse != nullptr) from_coarse(L, s, v, coarse->old, coarse->now, w, table);
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::from_coarse(
    int L, int s, const FView& v, const FView& old, const FView& now, double w, const TableView& table) {
  const LinkView links = levels[L].coarse;
  const FlagView flags = levels[L - 1].flags;
  const double D = levels[L - 1].sc[s].D;
  const int nc = int(v.extent(1));
  if (links.extent(0) == 0) return;
  with_eddy(L - 1, s, levels[L - 1].eddy_steps(), [&](const auto& eddy) {  // its mean over them
    using Eddy = std::decay_t<decltype(eddy)>;
    Kokkos::parallel_for("lattiflow::fv_from_coarse", Range(0, links.extent(0)),
                         FvFromCoarse<Dim, B, Real, FView, LinkView, FlagView, TableView, Eddy>{
                             v, old, now, links, flags, table, w, s, nc, D, eddy});
    if (!fv_limited(levels[L].sc[s].faces)) return;
    const Field& up = levels[L - 1].sc[s];
    for (const bool behind : {false, true})
      Kokkos::parallel_for("lattiflow::fv_bound_coarse", Range(0, links.extent(0)),
                           FvBoundCoarse<Dim, B, Real, FView, LinkView, FlagView, TableView, Eddy>{
                               v, up.have_last ? old : now, now, links, flags, table, w, s, nc, D,
                               up.near, up.give, behind, eddy});
  });
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::means(
    int L, Field& f, const FView& fine) {
  Level& l = levels[L];
  if (l.fine.extent(0) == 0) return;
  Kokkos::parallel_for("lattiflow::fv_fine_mean", Range(0, l.fine.extent(0)),
                       FvFineMean<Dim, B, FView, LinkView, MeanView>{fine, l.fine, f.mean,
                                                                     int(fine.extent(1))});
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::face_mass(int L) {
  Level& l = levels[L];
  Kokkos::deep_copy(Exec(), l.jout, 0.0);
  if (first_window(L)) Kokkos::deep_copy(Exec(), l.jin, 0.0);  // sums over the coarser level's window
  using Mass = FvFaceMass<Dim, B, FView, FaceView, SumView>;
  Kokkos::parallel_for("lattiflow::fv_face_mass", Range(0, l.to_fine.extent(0)),
                       Mass{l.js, l.to_fine, l.jout});
  Kokkos::parallel_for("lattiflow::fv_face_mass", Range(0, l.to_coarse.extent(0)),
                       Mass{l.js, l.to_coarse, l.jin});
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
double RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::outflow(int L) const {
  const Level& l = levels[L];
  const FView js = l.js;
  const MeanView r0 = l.r0, r1 = l.r1;
  const CView ex = l.ex;
  const FlagView flags = l.flags;
  double most = 0;
  Kokkos::parallel_reduce(
      "lattiflow::fv_outflow", Range(0, index_t(Block::interior) * l.nblocks),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        const int b = idx / Block::interior;
        int x, y, z;
        Block::coords(idx - b * Block::interior, x, y, z);
        if (is_boundary(flags(Shape::index(x, y, z), b))) return;
        const int p = Block::index(x, y, z);
        double out = Kokkos::fmax(double(ex(p, b)), 0.0);
        for (int a = 0; a < Dim; ++a)
          out += Kokkos::fmax(double(js(Block::index(x + (a == 0), y + (a == 1), z + (a == 2)), a, b)),
                              0.0) -
                 Kokkos::fmin(double(js(p, a, b)), 0.0);
        acc = Kokkos::fmax(acc, out / Kokkos::fmin(double(r0(p, b)), double(r1(p, b))));
      },
      Kokkos::Max<double>(most));
  return most;
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::close_eddy(int L) {
  Level& l = levels[L];
  if (l.nut.data() == nullptr) return;
  const FView nut = l.nut;
  const int nh = int(halo_.extent(0));
  Kokkos::parallel_for("lattiflow::fv_copy_halo", Range(0, index_t(nh) * l.nblocks),
                       FvCopyHalo<Dim, B, FView, ListView, NbrView>{nut, halo_, l.nbr, nh, 1});
  const FaceView to_fine = l.to_fine;
  Kokkos::parallel_for(
      "lattiflow::fv_eddy_to_fine", Range(0, to_fine.extent(0)), KOKKOS_LAMBDA(const int k) {
        const FvFace f = to_fine(k);
        for (int i = 1; i <= kFvHalo; ++i)
          nut(f.p + i * f.side * Shape::stride(f.ax), 0, f.b) = nut(f.p, 0, f.b);
      });
  double most = 0, most_coarse = 0;
  if (L > 0 && l.to_coarse.extent(0) > 0) {
    // The mean over the steps that the coarser level has made in its window, in units of this level
    // (twice as large), for the m steps of this one. The first halo cell gets what makes it the mean
    // of the two cells of the face.
    const Level& c = levels[L - 1];
    const FView coarse = c.nut;
    const FaceView of_coarse = c.to_fine, own = l.to_coarse;
    const Real scale = Real(2.0 * l.m / c.eddy_steps());
    constexpr int n = 1 << (Dim - 1);
    Kokkos::parallel_reduce(
        "lattiflow::fv_eddy_to_coarse", Range(0, own.extent(0)),
        KOKKOS_LAMBDA(const int k, double& acc) {
          const FvFace e = of_coarse(k / n), f = own(k);
          const Real v = scale * coarse(e.p, 0, e.b);
          const int st = f.side * Shape::stride(f.ax);
          nut(f.p + st, 0, f.b) = Real(2) * v - nut(f.p, 0, f.b);
          for (int i = 2; i <= kFvHalo; ++i) nut(f.p + i * st, 0, f.b) = v;
          acc = Kokkos::fmax(acc, double(v));
        },
        Kokkos::Max<double>(most_coarse));
  }
  Kokkos::parallel_reduce(
      "lattiflow::fv_largest_eddy", Range(0, index_t(Block::interior) * l.nblocks),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        const int b = idx / Block::interior;
        int x, y, z;
        Block::coords(idx - b * Block::interior, x, y, z);
        acc = Kokkos::fmax(acc, double(nut(Shape::index(x, y, z), 0, b)));
      },
      Kokkos::Max<double>(most));
  l.nut_max = std::max(most, most_coarse);
  l.eddy = std::max(l.eddy, l.nut_max / l.m);
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::step(
    int L, int s, double D, const Source& src, double out, const TableView& table) {
  Level& l = levels[L];
  Field& f = l.sc[s];
  f.D = D;
  f.src = src;
  const double rate = src.sig.data() ? src.rate_max : 0.0;
  const bool bounded = f.anti.data() != nullptr, keeps = fv_limited(f.scheme) || bounded;
  const bool eddies = f.prandtl > 0;
  if (eddies) D += l.nut_max / (l.m * f.prandtl);  // the largest
  const int parts = keeps || eddies ? fv_parts<Dim>(keeps ? out : 0.0, D, rate, l.m) : 1;
  // The limiter starts from one upwind step over the window: not if the flow sped up too much for it.
  f.faces = bounded && parts > 1 ? ScalarScheme::Muscl : f.scheme;
  // What the finer level may take (FvBoundCoarse, FvFaceBounds): a cell that gives away `out` of its mass
  // can lose (1 + give) out, and by diffusion 2 (1 + near) D m at a level face and D m at the opposite one.
  f.near = std::min(0.25 + out, kFvSlope);
  f.give = kFvSlope;  // limited face values take no more
  if (out > 0.0) {
    f.give = std::max(0.0, (1.0 - l.m * (rate + Dim * D * (3.0 + 2.0 * f.near))) / out - 1.0);
    if (!bounded) f.give = std::min(f.give, kFvSlope);
  }
  f.near = std::min(f.near, f.give);
  with_eddy(L, s, parts, [&](const auto& eddy) {
    if (f.faces == ScalarScheme::Weno5)
      step(WenoFaces{}, eddy, L, s, parts, table);
    else
      step(MusclFaces{f.faces}, eddy, L, s, parts, table);
  });
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::step_parts(
    int L, int s, double D, const Source& src, int parts, const TableView& table) {
  Field& f = levels[L].sc[s];
  f.D = D;
  f.src = src;
  step(FineWenoFaces{}, FvNoEddy{}, L, s, parts, table);
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::take(
    int L, int s, const FView& fine, int r, bool stepped, const TableView& table) {
  Level& l = levels[L];
  Field& f = l.sc[s];
  if (stepped) std::swap(f.now, f.old);
  const FView now = f.now;
  const CutMean<Dim, B, FView> mean{{r}, fine};
  Kokkos::parallel_for(
      "lattiflow::fv_mean_of_finer", Range(0, index_t(Block::interior) * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Block::interior;
        int x, y, z;
        Block::coords(idx - b * Block::interior, x, y, z);
        now(Shape::index(x, y, z), 0, b) = Real(mean(x, y, z, b));
      });
  if (L + 1 < int(levels.size())) means(L, f, levels[L + 1].sc[s].now);
  const double t = l.t_now + (stepped ? l.m * std::ldexp(1.0, -L) : 0.0);
  if (levels.size() > 1) halo(L, s, f.now, t, table);
  if (!stepped) return;
  std::swap(f.mean, f.last);
  f.have_last = true;
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
template <class Faces, class Eddy>
auto RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::new_stage(
    const Faces& faces, const Eddy& eddy, int L, int s, int parts, const TableView& table) const {
  const Level& l = levels[L];
  const Field& f = l.sc.at(s);
  FvStage<Dim, B, Faces, Real, FView, CView, MeanView, FlagView, TableView, Eddy> st;
  st.faces = faces;
  st.eddy = eddy;
  st.js = l.js;
  st.r0 = l.r0;
  st.r1 = l.r1;
  st.ex = l.ex;
  st.flags = l.flags;
  st.table = table;
  st.walls = l.walls;
  st.bc_u = l.bc_u;
  st.q = f.src.q;
  st.sig = f.src.sig;
  st.tf = f.src.tf;
  st.target = Real(f.src.target);
  st.s = s;
  st.dt = Real(double(l.m) / parts);
  st.D = Real(f.D);
  st.rate = Real(f.src.rate);
  for (int a = 0; a < 3; ++a) st.g[a] = Real(f.src.g[a]);
  st.part.size = 1.0 / parts;
  return st;
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
template <class Stage>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::run(
    const Stage& st, int L, double t, double to_fine, double to_coarse) {
  Level& l = levels[L];
  halo(L, st.s, st.c, t, st.table);
  face_flux(st, l.to_fine, l.out[st.s], to_fine);
  face_flux(st, l.to_coarse, l.in[st.s], to_coarse);
  Kokkos::parallel_for("lattiflow::fv_stage", Range(0, index_t(Block::interior) * l.nblocks), st);
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
template <class Faces, class Eddy>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::first_flux(
    const Faces& faces, const Eddy& eddy, int L, int s, const FView& c, const TableView& table) {
  Level& l = levels[L];
  Level& up = levels[L + 1];
  const Field& f = l.sc[s];
  from_coarse(L + 1, s, up.sc[s].now, f.now, f.now, 0.0, table);
  Kokkos::parallel_for(
      "lattiflow::fv_first_flux", Range(0, l.to_fine.extent(0)),
      FvFirstFlux<Dim, B, Faces, Real, FView, MeanView, FaceView, FlagView, TableView, SumView, Eddy>{
          faces, c, up.sc[s].now, up.js, up.bc_u, l.to_fine, up.to_coarse, up.flags, table, l.jout,
          l.out[s], l.r1, s, Real(2 * l.m), Real(2.0 * f.D), eddy});
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
template <class Faces, class Eddy>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::step(
    const Faces& faces, const Eddy& eddy, int L, int s, int parts, const TableView& table) {
  Level& l = levels[L];
  Field& f = l.sc[s];
  const bool finer = L + 1 < int(levels.size());
  if (finer) means(L, f, levels[L + 1].sc[s].now);
  Kokkos::deep_copy(Exec(), l.out[s], 0.0);
  if (first_window(L)) Kokkos::deep_copy(Exec(), l.in[s], 0.0);  // sums over the coarser level's window
  auto st = new_stage(faces, eddy, L, s, parts, table);
  const double length = l.m * std::ldexp(1.0, -L);
  const int stages = fv_stages(f.faces);
  if (to_limit(f)) st.anti = f.anti;
  const auto stage = [&](int k, const FView& c, const FView& out, double to_fine, double to_coarse) {
    st.rk = fv_rk<Real>(k, stages);
    st.weight = Real(fv_weight(k, stages));
    st.c = c;
    st.out = out;
    const double at = st.part.from + st.part.size * double(st.rk.at);  // within the window, 0 to 1
    if (f.open <= 1) record_walls(st, L, fv_weight(k, stages), table);  // else finish() makes the window again
    run(st, L, l.t_now + at * length, to_fine, to_coarse);
  };
  f.open = finer && fv_limited(f.faces) ? parts : 0;
  st.c0 = f.now;
  if (stages == 3) {
    for (int i = 0; i < parts; ++i) {  // more than one with an eddy diffusivity only
      const FView to = (parts - i) % 2 == 1 ? f.old : l.c1;  // the last part ends in f.old
      const FView from = st.c0;
      st.part.from = double(i) / parts;
      stage(0, from, to, 1.0 / 6.0, 1.0 / 6.0);
      stage(1, to, l.c2, 1.0 / 6.0, 1.0 / 6.0);
      stage(2, l.c2, to, 2.0 / 3.0, 2.0 / 3.0);
      st.c0 = to;
    }
  } else if (f.open == 1) {
    stage(0, f.now, f.old, 1.0, 0.5);
    if constexpr (Faces::parts && !std::is_base_of_v<WenoFaces, Faces>) first_flux(faces, eddy, L, s, f.old, table);
  } else {
    const double give = f.open ? 0.0 : 0.5;  // finish() makes an open step again
    for (int i = 0; i < parts; ++i) {  // f.now keeps the values at the start of the window
      const FView to = (parts - i) % 2 == 1 ? f.old : l.c2;  // the last part ends in f.old
      const FView from = st.c0;
      st.part.from = double(i) / parts;
      stage(0, from, l.c1, 0.5, give);
      stage(1, l.c1, to, 0.5, give);
      st.c0 = to;
    }
  }
  std::swap(f.now, f.old);
  if (to_limit(f) && !finer) limit(L, s);
  // The finer level interpolates between old and now, and the force in the
  // halo cells of the flow reads them.
  if (levels.size() > 1) halo(L, s, f.now, l.t_now + 1.0 * length, table);
  std::swap(f.mean, f.last);
  f.have_last = true;
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::finish(
    int L, const TableView& table) {
  if (L + 1 == int(levels.size())) return;
  Level& l = levels[L];
  Level& up = levels[L + 1];
  bool any = false;  // for finish_limit()
  for (auto& [s, f] : l.sc) {
    if (f.means) continue;
    // f.now: a closed step, or the first stage of two
    FvReflux<Dim, B, Real, FView, MeanView, FaceView, SumView, IndexView, PartView> r{
        f.now, f.old, f.old, l.r0, l.r1, l.to_fine, l.first, l.out[s], up.in[s], l.jout, up.jin,
        l.dc, l.dj, true, fv_rk<double>(0, 2), FvPart{}, 0};
    const auto correct = [&] {
      for (r.pass = 0; r.pass < 3; ++r.pass)
        Kokkos::parallel_for("lattiflow::fv_reflux", Range(0, l.to_fine.extent(0)), r);
      r.mass = false;
    };
    correct();
    means(L, f, up.sc[s].now);
    if (to_limit(f)) {
      any = true;
      continue;
    }
    if (f.open > 0) {  // the second stage; or, with parts, the window again
      with_eddy(L, s, f.open, [&, s = s, &f = f](const auto& eddy) {
        auto st = new_stage(MusclFaces{f.faces}, eddy, L, s, f.open, table);
        const auto stage = [&](int k, const FView& c, const FView& out) {
          st.rk = fv_rk<Real>(k, 2);
          st.c = r.c1 = c;
          st.out = r.c = out;
          r.rk = fv_rk<double>(k, 2);
          Kokkos::deep_copy(Exec(), l.out[s], 0.0);
          record_walls(st, L, fv_weight(k, 2), table);
          run(st, L, l.t_old + (st.part.from + st.part.size * double(st.rk.at)) * (l.t_now - l.t_old), 1.0,
              0.5);
          correct();
        };
        st.c0 = f.old;
        for (int i = 0; i < f.open; ++i) {
          const FView to = (f.open - i) % 2 == 1 ? l.c2 : f.now;  // the last part ends in l.c2
          st.part.from = double(i) / f.open;
          r.part = st.part;
          r.c0 = st.c0;
          if (f.open > 1) stage(0, st.c0, l.c1);
          stage(1, f.open > 1 ? l.c1 : f.now, to);
          st.c0 = to;
        }
      });
      std::swap(f.now, l.c2);
      f.open = 0;
    }
    halo(L, s, f.now, l.t_now, table);
  }
  if (any) finish_limit(L, table);
}

}  // namespace lattiflow::detail
