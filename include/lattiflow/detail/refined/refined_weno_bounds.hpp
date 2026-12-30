// Bounds of a finite-volume scalar on a refined grid (scalar_bounds.hpp, flux-corrected transport):
// RefinedWeno::limit() and its kernels. Level by level, the finest first:
//   FvFaceBounds .... the faces to the coarser level. Its cells cannot say yet what they have room for, so
//                     that the flux of the window through such a face is held in what the coarse cell
//                     can give away, or take, with its value at the start of its window, as in FvBoundCoarse.
//                     After the limiter the sums that the coarse cells get (Level::in) take over what it
//                     held back.
//   FvLevelBounds ... the room in every cell and the limited values.
// Through the faces to the finer level goes what the fine cells took (FvReflux): nothing is left to limit there.
#pragma once

#include "lattiflow/detail/refined/refined_weno_advance.hpp"
#include "lattiflow/detail/cell/scalar_bounds.hpp"

namespace lattiflow::detail {

template <int Dim, int B, class Real, class FView, class RView, class FaceView, class SumView, class Eddy>
struct FvFaceBounds {
  using Shape = FvShape<Dim, B>;
  using Block = BlockShape<Dim, B, Real>;
  enum What { kToFine, kToCoarse, kAfter };
  What what;
  FaceView faces;  // to_fine or to_coarse of the level
  FView anti, js;  // A and the mass of the window: at the lower faces
  FView c, old;    // values: with the free fluxes, and at the start
  FView down, up;  // shares
  RView rho;       // at the end of the window
  SumView reg;     // Level::in
  FaceView above;  // to_fine of the coarser level: one face for 2^(dim-1) in a row of this one
  FView start;     // its values at the start of its window
  double D;        // diffusivity times window
  double lo, hi, near, give;  // bounds; Field::near and give of the coarser level
  int axis;                   // kToCoarse: only the faces along it, for a cell in a corner has one along each
  Eddy eddy;

  KOKKOS_FUNCTION void operator()(const int k) const {
    const FvFace f = faces(k);
    if (what == kToCoarse && f.ax != axis) return;
    const int upper = f.side > 0;
    int x, y, z;
    fv_coords<Dim, B>(f.p, x, y, z);
    const int q = Block::index(x + upper * (f.ax == 0), y + upper * (f.ax == 1), z + upper * (f.ax == 2));
    Real& a = anti(q, f.ax, f.b);
    if (what == kToFine) {
      a = 0;
      return;
    }
    const int other = f.p + f.side * Shape::stride(f.ax), p0 = upper ? f.p : other, p1 = upper ? other : f.p;
    if (what == kAfter) {
      reg(k) -= fv_held(a, down(p0, 0, f.b), up(p0, 0, f.b), down(p1, 0, f.b), up(p1, 0, f.b));
      return;
    }
    // u: value of the halo cell. Fluxes and mass from the coarse to the fine cell are counted as positive.
    const FvFace e = above(k >> (Dim - 1));
    const double c0 = start(e.p, 0, e.b), fine = old(f.p, 0, f.b), u = old(other, 0, f.b);
    const double mass = -f.side * double(js(q, f.ax, f.b));
    double d = D;  // of the face
    if constexpr (Eddy::on)
      d += double(eddy.share) * 0.5 * (double(eddy.sum(f.p, 0, f.b)) + double(eddy.sum(other, 0, f.b)));
    const auto upwind = [&](double v) { return mass * (mass > 0 ? v : fine) + d * (v - fine); };
    double held = u, flux = -f.side * double(a) + upwind(u);
    const double before = flux, most = (1 + give) * Kokkos::fmax(mass, 0.0) + (1 + near) * d;
    if (Kokkos::isfinite(lo)) {
      const double room = Kokkos::fmax(c0 - lo, 0.0);
      held = Kokkos::fmin(held, c0 + near * room);
      flux = Kokkos::fmin(flux, lo * mass + most * room);
    }
    if (Kokkos::isfinite(hi)) {
      const double room = Kokkos::fmax(hi - c0, 0.0);
      held = Kokkos::fmax(held, c0 - near * room);
      flux = Kokkos::fmax(flux, hi * mass - most * room);
    }
    held = Kokkos::fmax(Kokkos::fmin(held, Kokkos::fmax(hi, c0)), Kokkos::fmin(lo, c0));
    if (flux != before) {
      c(f.p, 0, f.b) += Real((flux - before) / double(rho(Block::index(x, y, z), f.b)));
      reg(k) -= f.side * (flux - before);
    }
    if (flux != before || held != u) a = Real(-f.side * (flux - upwind(held)));
  }
};

template <int Dim, int B, class Real, class FView, class RView, class FlagView>
struct FvLevelBounds {
  using Shape = FvShape<Dim, B>;
  using Block = BlockShape<Dim, B, Real>;
  FView c, anti, down, up;
  RView rho;
  FlagView flags;
  double lo, hi;
  bool mix;
  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    const int b = idx / Block::interior;
    int x, y, z;
    Block::coords(idx - b * Block::interior, x, y, z);
    const int p = Shape::index(x, y, z), q = Block::index(x, y, z);
    if (is_boundary(flags(p, b))) return;
    const auto a = [&](int ax, int side) {
      return Real(anti(ax == Dim ? q : Block::index(x + side * (ax == 0), y + side * (ax == 1),
                                                    z + side * (ax == 2)), ax, b));
    };
    if (mix)
      c(p, 0, b) = fv_mix(a, [&](int ax, int o) { return Real(down(p + o * Shape::stride(ax), 0, b)); },
                          [&](int ax, int o) { return Real(up(p + o * Shape::stride(ax), 0, b)); }, Dim,
                          Real(c(p, 0, b)), double(rho(q, b)));
    else
      fv_room(a, Dim, double(c(p, 0, b)), double(rho(q, b)), lo, hi, down(p, 0, b), up(p, 0, b));
  }
};

// The mass that the finer level gave to the cells beside it (FvReflux), added to their density.
template <int Dim, int B, class Real, class RView, class FaceView, class IndexView, class PartView>
struct FvMassFix {
  FaceView faces;
  IndexView first;
  PartView dr;
  RView rho;
  KOKKOS_FUNCTION void operator()(const int k) const {
    if (first(k) != k) return;
    int x, y, z;
    fv_coords<Dim, B>(faces(k).p, x, y, z);
    rho(BlockShape<Dim, B, Real>::index(x, y, z), faces(k).b) += double(dr(k));
  }
};

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::limit(int L, int s) {
  with_eddy(L, s, 1, [&](const auto& eddy) { limit(eddy, L, s); });
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
template <class Eddy>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::limit(const Eddy& eddy, int L,
                                                                             int s) {
  Level& l = levels[L];
  const Field& f = l.sc[s];
  using Faces = FvFaceBounds<Dim, B, Real, FView, MeanView, FaceView, SumView, Eddy>;
  Faces face{Faces::kToFine, l.to_fine, f.anti, l.js,        f.now,    f.old, l.c1, l.c2, l.r1,
             l.in[s],        l.to_fine, f.old,  l.m * f.D,   f.lo,     f.hi,  0,    0,    0,
             eddy};
  const auto each_face = [&](typename Faces::What what, const FaceView& faces) {
    face.what = what;
    face.faces = faces;
    for (face.axis = 0; face.axis < (what == Faces::kToCoarse ? Dim : 1); ++face.axis)
      Kokkos::parallel_for("lattiflow::fv_face_bounds", Range(0, faces.extent(0)), face);
  };
  each_face(Faces::kToFine, l.to_fine);
  if (L > 0) {
    const Level& c = levels[L - 1];
    face.above = c.to_fine;
    face.start = c.sc.at(s).old;
    face.near = c.sc.at(s).near;
    face.give = c.sc.at(s).give;
    each_face(Faces::kToCoarse, l.to_coarse);
  }
  const Range cells(0, index_t(Block::interior) * l.nblocks);
  FvLevelBounds<Dim, B, Real, FView, MeanView, FlagView> k{f.now, f.anti, l.c1, l.c2, l.r1,
                                                           l.flags, f.lo,   f.hi, false};
  Kokkos::deep_copy(Exec(), l.c1, Real(1));  // beside a wall or another level
  Kokkos::deep_copy(Exec(), l.c2, Real(1));
  Kokkos::parallel_for("lattiflow::fv_bounds", cells, k);
  const int nh = int(halo_.extent(0));
  const FView shares[2] = {l.c1, l.c2};  // (nvcc 12.4 does not take the braces in the loop)
  for (const FView& v : shares)
    Kokkos::parallel_for("lattiflow::fv_copy_halo", Range(0, index_t(nh) * l.nblocks),
                         FvCopyHalo<Dim, B, FView, ListView, NbrView>{v, halo_, l.nbr, nh, 1});
  k.mix = true;
  Kokkos::parallel_for("lattiflow::fv_bounds", cells, k);
  if (L > 0) each_face(Faces::kAfter, l.to_coarse);
  record->add(true, s, [&](const FluxRecord::Entry& e) { return std::ldexp(wall_held(L, e.id, s), -Dim * L); });
}

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
void RefinedWeno<Dim, B, Real, Exec, FView, CView, NbrView, TableView>::finish_limit(
    int L, const TableView& table) {
  Level& l = levels[L];
  Kokkos::parallel_for("lattiflow::fv_mass_fix", Range(0, l.to_fine.extent(0)),
                       FvMassFix<Dim, B, Real, MeanView, FaceView, IndexView, PartView>{l.to_fine, l.first, l.dj,
                                                                                  l.r1});
  for (auto& [s, f] : l.sc) {
    if (!to_limit(f)) continue;
    limit(L, s);
    halo(L, s, f.now, l.t_now, table);
  }
}

}  // namespace lattiflow::detail
