// The kernels of RefinedWeno (refined_weno.hpp): finite-volume scalars on a refined grid.
//   FvCopyHalo ..... halo cells from a neighbour block of the same level
//   FvFineMean, FvFromFine .. halo cells inside a finer region: mean of the
//                    2^dim fine cells, extrapolated in time to the RK stage
//   FvFromCoarse ... halo cells inside a coarser region: conservative
//                    quadratic interpolation in space, linear in time
//   FvStage ........ one Runge-Kutta stage on the interior cells
//   FvFaceMass, FvFaceFlux, FvReflux .. mass and fluxes through the faces between
//                    two levels, and the correction of the coarse cells there: both
//                    levels then exchange the same amount
// Compiled only by the units with the group `fv` of CMakeLists.txt, once per lattice,
// precision and block size: they do not depend on the collision model.
#pragma once

#include "lattiflow/detail/refined_weno.hpp"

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

// Mean of the parabola through the cell and its neighbours over one half of the
// cell: c +- (c_+ - c_-) / 8 per axis (Taylor: third order), and the mixed
// second derivative. The 2^dim children sum up to the coarse cell exactly. A
// neighbour in a wall is the value mirrored about the wall, as in the stencil.
template <int Dim, int B, class Real, class FView, class LinkView, class FlagView, class TableView>
struct FvFromCoarse {
  using Shape = FvShape<Dim, B>;
  FView v, old, now;  // this level; the coarse one at t_c and t_c + dt_c
  LinkView links;
  FlagView flags;  // of the coarse level
  TableView table;
  double w;  // weight of `now`
  int s;     // scalar
  int nc;

  KOKKOS_FUNCTION double mirror(int wall, int b, double val) const {
    const auto& e = table(flags(wall, b));
    return e.scalar_type[s] == kScValue ? 2.0 * double(e.scalar_value[s]) - val : val;
  }
  KOKKOS_FUNCTION double at(const FView& f, int q, int b, int c, int ax, int o) const {
    const int n = q + o * Shape::stride(ax);
    return is_boundary(flags(n, b)) ? mirror(n, b, double(f(q, c, b))) : double(f(n, c, b));
  }
  KOKKOS_FUNCTION double child(const FView& f, const FvLink& l, int c) const {
    const double c0 = double(f(l.q, c, l.qb));
    double sum = c0;
    for (int a = 0; a < Dim; ++a) {
      const double sa = ((l.sub >> a) & 1) ? 1.0 : -1.0;
      sum += sa * 0.125 * (at(f, l.q, l.qb, c, a, 1) - at(f, l.q, l.qb, c, a, -1));
      for (int e = a + 1; e < Dim; ++e) {
        const double se = ((l.sub >> e) & 1) ? 1.0 : -1.0;
        double mixed = 0;
        for (int oa = -1; oa <= 1; oa += 2)
          for (int oe = -1; oe <= 1; oe += 2) {
            const int qa = l.q + oa * Shape::stride(a), qe = l.q + oe * Shape::stride(e);
            double d;
            if (!is_boundary(flags(qa, l.qb)))
              d = at(f, qa, l.qb, c, e, oe);
            else if (!is_boundary(flags(qe, l.qb)))
              d = at(f, qe, l.qb, c, a, oa);
            else
              d = mirror(qa, l.qb, mirror(qe, l.qb, c0));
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

// Values, walls and mass fluxes of fluid cell (x, y, z) of block b along axis ax, for
// the rules of weno_scalar.hpp. bc_u: inlet velocities (cell with the one-cell halo, a, block).
// dt: flow steps of the window; walls: the block has boundary cells.
template <int Dim, int B, class Real, class FView, class FlagView, class TableView>
KOKKOS_FUNCTION FvAxis<Real> fv_block_axis(const FView& c, const FView& js, const FView& bc_u,
                                           const FlagView& flags, const TableView& table, int s,
                                           Real dt, bool walls, int x, int y, int z, int b, int ax) {
  using Shape = FvShape<Dim, B>;
  using Block = BlockShape<Dim, B>;
  const int p = Shape::index(x, y, z), st = Shape::stride(ax);
  FvAxis<Real> r;
  r.v[3] = c(p, 0, b);
  r.jlo = js(Block::index(x, y, z), ax, b);
  r.jhi = js(Block::index(x + (ax == 0), y + (ax == 1), z + (ax == 2)), ax, b);
  for (int side = -1; side <= 1; side += 2)
    for (int k = 1; k <= 3; ++k) {
      const int q = p + side * k * st;
      const CellId id = walls ? flags(q, b) : kFluid;
      if (is_boundary(id)) {
        const auto& e = table(id);
        Real un = ax == 0 ? e.ux : (ax == 1 ? e.uy : e.uz);
        if (k == 1 && e.profile && bc_u.data() != nullptr)
          un = e.amp * bc_u(Block::index(x + (ax == 0) * side, y + (ax == 1) * side,
                                         z + (ax == 2) * side), ax, b);
        (side < 0 ? r.lo : r.hi) = k;
        (side < 0 ? r.wlo : r.whi) = fv_wall(e, s, dt * un);
        break;
      }
      r.v[3 + side * k] = c(q, 0, b);
    }
  return r;
}

// One RK stage on the interior cells of a level (WenoStage of weno_scalar.hpp).
template <int Dim, int B, class Real, class FView, class CView, class RView, class FlagView,
          class TableView>
struct FvStage {
  using Shape = FvShape<Dim, B>;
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
  FvRk<Real> rk;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    using Block = BlockShape<Dim, B>;
    const int blk = idx / Block::interior;
    int x, y, z;
    Block::coords(idx - blk * Block::interior, x, y, z);
    const int p = Shape::index(x, y, z), r = Block::index(x, y, z);
    const Real cc = c(p, 0, blk);
    const bool wall = walls(blk);
    if (wall && is_boundary(flags(p, blk))) {
      out(p, 0, blk) = cc;
      return;
    }
    FvAxis<Real> axis[3];
    for (int ax = 0; ax < Dim; ++ax)
      axis[ax] = fv_block_axis<Dim, B, Real>(c, js, bc_u, flags, table, s, dt, wall, x, y, z, blk, ax);
    Real flux[3] = {0, 0, 0};
    const Real div = fv_divergence(axis, Dim, Real(ex(r, blk)), dt * D, flux);
    Real Q = dt * rate;
    for (int ax = 0; ax < Dim; ++ax) Q += g[ax] * flux[ax];
    if (q.data() != nullptr) Q += dt * q(r, blk);
    if (sig.data() != nullptr)
      Q += dt * sig(r, blk) * ((tf.data() != nullptr ? tf(r, blk) : target) - cc);
    out(p, 0, blk) = rk.advance(Real(r0(r, blk)), Real(r1(r, blk)), c0(p, 0, blk), cc, Q - div);
  }
};

// Block-local position of cell p of FvShape.
template <int Dim, int B>
KOKKOS_FORCEINLINE_FUNCTION void fv_coords(int p, int& x, int& y, int& z) {
  constexpr int P = FvShape<Dim, B>::p;
  x = p % P - kFvHalo;
  y = (p / P) % P - kFvHalo;
  z = Dim == 3 ? p / (P * P) - kFvHalo : 0;
}

// Add the mass through the listed faces to the sums `reg`.
template <int Dim, int B, class FView, class FaceView, class SumView>
struct FvFaceMass {
  FView js;
  FaceView faces;
  SumView reg;
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvFace f = faces(k);
    const int up = f.side > 0;
    int x, y, z;
    fv_coords<Dim, B>(f.p, x, y, z);
    reg(k) += double(js(BlockShape<Dim, B>::index(x + up * (f.ax == 0), y + up * (f.ax == 1),
                                                  z + up * (f.ax == 2)), f.ax, f.b));
  }
};

// Add weight * F of the listed faces to the sums `reg`.
template <int Dim, int B, class Real, class FView, class FaceView, class FlagView, class TableView,
          class SumView>
struct FvFaceFlux {
  FView c, js, bc_u;
  FaceView faces;
  FlagView flags;
  TableView table;
  SumView reg;
  int s;
  Real dt, D;
  double weight;
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvFace f = faces(k);
    int x, y, z;
    fv_coords<Dim, B>(f.p, x, y, z);
    FvAxis<Real> a =
        fv_block_axis<Dim, B, Real>(c, js, bc_u, flags, table, s, dt, true, x, y, z, f.b, f.ax);
    Real flo, fhi;
    fv_cell_fluxes(a, dt * D, flo, fhi);
    reg(k) += weight * double(f.side < 0 ? flo : fhi);
  }
};

// Coarse cells next to a finer level: what went through the face is what the
// fine cells lost or gained, the mean over their 2^(dim-1) faces and twice as many steps, mass and
// scalar alike: C = (rho C + sum dF) / (rho + sum dJ), so that a constant C stays.
// A cell can have two such faces, hence the passes: 0 clears its sums, 1 adds,
// 2 computes the new value (into `coarse`), 3 stores it.
template <int Dim, int B, class Real, class FView, class RView, class FaceView, class SumView>
struct FvReflux {
  FView c, dc, dr;  // values; sums of dF and dJ
  RView rho;
  FaceView faces;
  SumView coarse, fine, jcoarse, jfine;  // fine: 2^(dim-1) faces in a row per coarse face
  int pass;
  KOKKOS_FUNCTION double lost(const SumView& co, const SumView& fi, int k) const {
    constexpr int n = 1 << (Dim - 1);
    double f = 0;
    for (int i = 0; i < n; ++i) f += fi(k * n + i);
    return co(k) - f / (2 * n);
  }
  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvFace e = faces(k);
    if (pass == 0) {
      dc(e.p, 0, e.b) = dr(e.p, 0, e.b) = 0;
    } else if (pass == 1) {
      Kokkos::atomic_add(&dc(e.p, 0, e.b), Real(e.side * lost(coarse, fine, k)));
      Kokkos::atomic_add(&dr(e.p, 0, e.b), Real(e.side * lost(jcoarse, jfine, k)));
    } else if (pass == 2) {
      int x, y, z;
      fv_coords<Dim, B>(e.p, x, y, z);
      const double r = rho(BlockShape<Dim, B>::index(x, y, z), e.b);
      coarse(k) = (r * double(c(e.p, 0, e.b)) + double(dc(e.p, 0, e.b))) / (r + double(dr(e.p, 0, e.b)));
    } else {
      c(e.p, 0, e.b) = Real(coarse(k));
    }
  }
};

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::faces(
    const FaceView& f, const SumView& reg, const FView& c, const Level& l, int s, double D,
    double weight, const TableView& table) {
  if (f.extent(0) == 0) return;
  Kokkos::parallel_for(
      "lattiflow::fv_face_flux", Range(0, f.extent(0)),
      FvFaceFlux<Dim, B, Real, FView, FaceView, FlagView, TableView, SumView>{
          c, l.js, l.bc_u, f, l.flags, table, reg, s, Real(l.m), Real(D), weight});
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::fill(
    int L, const FView& v, Field& f, const Field* coarse, double w, double theta, int s,
          const TableView& table) {
  Level& l = levels[L];
  const int nh = int(halo_.extent(0)), nc = int(v.extent(1));
  Kokkos::parallel_for("lattiflow::fv_copy_halo", Range(0, index_t(nh) * l.nblocks),
                       FvCopyHalo<Dim, B, FView, ListView, NbrView>{v, halo_, l.nbr, nh, nc});
  if (l.fine.extent(0) > 0)
    Kokkos::parallel_for(
        "lattiflow::fv_from_fine", Range(0, l.fine.extent(0)),
        FvFromFine<Real, FView, LinkView, MeanView>{v, l.fine, f.mean, f.have_last ? f.last : f.mean,
                                                    theta, nc});
  if (coarse != nullptr && !coarse->have_last && w > 1.0) w = 1.0;  // no earlier values
  if (coarse != nullptr && l.coarse.extent(0) > 0)
    Kokkos::parallel_for("lattiflow::fv_from_coarse", Range(0, l.coarse.extent(0)),
                         FvFromCoarse<Dim, B, Real, FView, LinkView, FlagView, TableView>{
                             v, coarse->old, coarse->now, l.coarse, levels[L - 1].flags, table, w,
                             s, nc});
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
  Kokkos::deep_copy(l.jout, 0.0);
  if (first_window(L)) Kokkos::deep_copy(l.jin, 0.0);  // sums over the coarser level's window
  using Mass = FvFaceMass<Dim, B, FView, FaceView, SumView>;
  Kokkos::parallel_for("lattiflow::fv_face_mass", Range(0, l.to_fine.extent(0)),
                       Mass{l.js, l.to_fine, l.jout});
  Kokkos::parallel_for("lattiflow::fv_face_mass", Range(0, l.to_coarse.extent(0)),
                       Mass{l.js, l.to_coarse, l.jin});
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::step(
    int L, int s, double D, const Source& src, const TableView& table) {
  Level& l = levels[L];
  Field& f = l.sc[s];
  const Field* coarse = L > 0 ? &levels[L - 1].sc[s] : nullptr;
  if (L + 1 < int(levels.size())) means(L, f, levels[L + 1].sc[s].now);
  Kokkos::deep_copy(l.out[s], 0.0);
  if (first_window(L)) Kokkos::deep_copy(l.in[s], 0.0);  // sums over the coarser level's window
  FvStage<Dim, B, Real, FView, CView, MeanView, FlagView, TableView> st;
  st.c0 = f.now;
  st.js = l.js;
  st.r0 = l.r0;
  st.r1 = l.r1;
  st.ex = l.ex;
  st.flags = l.flags;
  st.table = table;
  st.walls = l.walls;
  st.bc_u = l.bc_u;
  st.q = src.q;
  st.sig = src.sig;
  st.tf = src.tf;
  st.target = Real(src.target);
  st.s = s;
  st.dt = Real(l.m);
  st.D = Real(D);
  st.rate = Real(src.rate);
  for (int a = 0; a < 3; ++a) st.g[a] = Real(src.g[a]);
  const double length = l.m * std::ldexp(1.0, -L);
  const double t_mean = L + 1 < int(levels.size()) ? levels[L + 1].t_now : 0.0;
  const auto halo = [&](const FView& v, double at) {  // at: time within the window, 0 to 1
    const double t = l.t_now + at * length;
    fill(L, v, f, coarse, weight(L, t), (t - t_mean) / (t_mean - l.t_last), s, table);
  };
  const auto stage = [&](int k, const FView& c, const FView& out, double weight) {
    st.rk = fv_rk<Real>(k);
    halo(c, double(st.rk.at));
    faces(l.to_fine, l.out[s], c, l, s, D, weight, table);
    faces(l.to_coarse, l.in[s], c, l, s, D, weight, table);
    st.c = c;
    st.out = out;
    Kokkos::parallel_for("lattiflow::fv_stage", Range(0, index_t(Block::interior) * l.nblocks), st);
  };
  stage(0, f.now, l.c1, 1.0 / 6.0);
  stage(1, l.c1, l.c2, 1.0 / 6.0);
  stage(2, l.c2, f.old, 2.0 / 3.0);
  std::swap(f.now, f.old);
  // The finer level interpolates between old and now, and the force in the
  // halo cells of the flow reads them.
  if (levels.size() > 1) halo(f.now, 1.0);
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
  for (auto& [s, f] : l.sc) {
    for (int pass = 0; pass < 4; ++pass)
      Kokkos::parallel_for("lattiflow::fv_reflux", Range(0, l.to_fine.extent(0)),
                           FvReflux<Dim, B, Real, FView, MeanView, FaceView, SumView>{
                               f.now, l.c1, l.c2, l.r1, l.to_fine, l.out[s], up.in[s], l.jout, up.jin,
                               pass});
    means(L, f, up.sc[s].now);
    fill(L, f.now, f, L > 0 ? &levels[L - 1].sc[s] : nullptr, weight(L, l.t_now), 0.0, s, table);
  }
}

}  // namespace lattiflow::detail
