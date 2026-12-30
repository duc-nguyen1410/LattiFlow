// Porous shapes that move on a refined grid (internal): the kernels of
// porous_motion.hpp for the blocks of one level. A moving porous shape is a body
// of RefinedIbm without markers (refined_ibm.hpp): it lies on one level, its
// blocks must cover it with the margin of an immersed body, and its drag goes
// into the force field of that level.
//
// Per step of the level, after the moments and the forces of the markers
// (RefinedIbm::forcing()):
//   BlockPorousMoments  v = u0 + (F_ib + C + P) / (2 rho) from the moments u0 of
//                       BlockIbmMoments, phi; the sums for a body on springs
//   BlockPorousApply    drag D, C and P into the force field; force and torque
// and after the collision of the level (RefinedIbm::advect()):
//   BlockPorousFlux     the momentum flux of the pores into the populations.
// The cells that BlockPorousFlux changes are covered cells: at least 3 cells of the
// level from a block of another level (RefinedIbm::check_region(), every step of
// the level). A halo cell of a coarser block is filled from the 2 fine cells next
// to the interface, a halo cell of a finer block from coarse cells that hold no
// body, so no exchange between levels reads a changed cell before the next
// collision has relaxed it like any other.
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/bodies/porous_motion.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"

namespace lattiflow::detail {

// As PorousBodyMoments. mom(p, 0 .. 3, b): rho and u0 = (j + F_0 / 2) / rho with the
// body force, the buoyancy and the force per cell (src) F_0; f0, f1, f2: the force field
// with the forces of the markers of this step.
template <class S, class Loc, class MomV, class CV, class ScalarsT, class Src, class BufView,
          class CovView>
struct BlockPorousMoments {
  using value_type = double[];
  using size_type = int;
  int value_count = 4;
  MomV mom;
  CV f0, f1, f2;
  ScalarsT sc;
  double fx, fy, fz;
  Src src;
  Loc loc;
  BufView buf;
  CovView cov;
  PorousBodyData b;
  PorousBox box;

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < 4; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < 4; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const int idx, value_type acc) const {
    int x, y, z, blk, p;
    double r[3];
    box.cell(idx, b.c, x, y, z, r);
    loc.find(x, y, z, blk, p);
    buf(idx, 0) = 0;
    if (blk == loc.nvoid) return;
    const double rho = double(mom(p, 0, blk));
    if (!(rho == rho)) {  // not a number: the caller stops the run
      acc[3] += rho;
      return;
    }
    if (!(rho > 0.0)) return;  // a wall
    const double phi = porous_coverage(b, cov, r, S::dim);
    if (!(phi > 0.0)) return;
    double F[3] = {fx, fy, fz};
    if (sc.n_buoyant > 0) {
      for (int a = 0; a < 3; ++a) F[a] = sc.buoy.f0[a];
      for (int s = 0; s < sc.n_buoyant; ++s) {
        const double c = sc.c[s](p, blk);
        for (int a = 0; a < 3; ++a) F[a] += sc.buoy.b[s][a] * c;
      }
    }
    src.sponge.add_field(p, blk, 0, F[0], F[1], F[2]);
    const double ib[3] = {double(f0(p, blk)), double(f1(p, blk)), double(f2(p, blk))};
    double wxr[3], wwr[3], v[3], P[3];
    porous_pressure<S>(b, phi, rho, [&](int i) {
      int bn, pn;
      loc.find(wrap(x + S::cx(i), box.nx), wrap(y + S::cy(i), box.ny),
               S::dim == 3 ? wrap(z + S::cz(i), box.nz) : 0, bn, pn);
      return double(mom(pn, 0, bn));
    }, P);
    cross3(b.W, r, wxr);
    cross3(b.W, wxr, wwr);
    double speed = 0;
    for (int a = 0; a < 3; ++a) {
      const double corr = phi * (1.0 - b.eps) * (rho * (b.A[a] + wwr[a]) - F[a] - ib[a]);
      v[a] = double(mom(p, 1 + a, blk)) + 0.5 * (ib[a] + corr + P[a]) / rho;
      buf(idx, 1 + a) = v[a];
      buf(idx, 5 + a) = corr;
      buf(idx, 8 + a) = P[a];
      const double vr = v[a] - wxr[a] - b.V[a];
      speed += vr * vr;
    }
    buf(idx, 0) = rho;
    buf(idx, 4) = phi;
    speed = Kokkos::sqrt(speed);
    const double s = porous_relative(b, phi, speed);
    const double d = rho * phi * b.eps * (b.nuk + b.fe * s * speed) * s;
    for (int a = 0; a < 3; ++a) acc[a] += d * (v[a] - wxr[a]) - P[a];
    acc[3] += d;
  }
};

// As PorousBodyApply.
template <int Dim, class Real, class Loc, class FlagView, class CV, class BufView>
struct BlockPorousApply {
  using value_type = double[];
  using size_type = int;
  int value_count = 7;
  FlagView flags;
  CV f0, f1, f2;
  Loc loc;
  BufView buf;
  PorousBodyData b;
  PorousBox box;

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < 7; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < 7; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const int idx, value_type acc) const {
    const double rho = buf(idx, 0);
    if (!(rho > 0.0)) return;
    int x, y, z, blk, p;
    double r[3], wxr[3], w[3], D[3], T[3];
    box.cell(idx, b.c, x, y, z, r);
    loc.find(x, y, z, blk, p);
    cross3(b.W, r, wxr);
    const double phi = buf(idx, 4);
    double speed = 0;
    for (int a = 0; a < 3; ++a) {
      w[a] = buf(idx, 1 + a) - wxr[a] - b.V[a];
      speed += w[a] * w[a];
    }
    speed = Kokkos::sqrt(speed);
    const double s = porous_relative(b, phi, speed);
    const double d = rho * phi * b.eps * (b.nuk + b.fe * s * speed) * s;
    for (int a = 0; a < 3; ++a) {
      D[a] = buf(idx, 8 + a) - d * w[a];
      acc[a] -= D[a];
      buf(idx, 1 + a) = s * w[a];
    }
    f0(p, blk) += Real(D[0] + buf(idx, 5));
    f1(p, blk) += Real(D[1] + buf(idx, 6));
    f2(p, blk) += Real(D[2] + buf(idx, 7));
    cross3(r, D, T);
    for (int a = 0; a < 3; ++a) acc[3 + a] -= T[a];
    if (flags(p, blk) >= kFirstPorousId) acc[6] += 1;
  }
};

// As PorousBodyFlux. g(p, i, b): the populations of the level after its collision.
template <class S, class Real, class Loc, class FView, class BufView>
struct BlockPorousFlux {
  FView g;
  Loc loc;
  BufView buf;
  PorousBodyData b;
  PorousBox box;
  double omega;
  KOKKOS_FUNCTION void operator()(const int idx) const {
    const double rho = buf(idx, 0);
    if (!(rho > 0.0)) return;
    int x, y, z, blk, p;
    double r[3];
    box.cell(idx, b.c, x, y, z, r);
    loc.find(x, y, z, blk, p);
    const double w[3] = {buf(idx, 1), buf(idx, 2), buf(idx, 3)};
    const double k = omega * rho * buf(idx, 4) * (1.0 / b.eps - 1.0);
    const double ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    for (int i = 0; i < S::Q; ++i) {
      const double cw = S::cx(i) * w[0] + S::cy(i) * w[1] + S::cz(i) * w[2];
      g(p, i, blk) += Real(k * S::w(i) * (4.5 * cw * cw - 1.5 * ww));
    }
  }
};

}  // namespace lattiflow::detail
