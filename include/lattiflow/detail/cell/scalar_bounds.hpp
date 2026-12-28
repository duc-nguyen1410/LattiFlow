// Bounds lo <= C <= hi of a finite-volume scalar whose face values do not keep them (all schemes
// but those of fv_limited()): flux-corrected transport over a whole window (Boris & Book 1973,
// Zalesak 1979), with the given bounds in place of the values around a cell
// (docs/algorithms/weno_scalar.md, "Bounds for the other schemes").
//
// The Runge-Kutta stages run as they do without bounds and give H. On the way they add up
//   A = sum_k w_k F(C_k) - F_up(C_0)
// for every face: what the scheme carries through it beyond the first-order upwind flux of the
// values at the start of the window (w_k: weight of stage k in the window, fv_weight(); ScalarStage and
// FvStage do it with fv_beyond_upwind()). Without the A the window is one upwind step, C_up, which stays
// in the bounds as long as fv_parts() is 1.
//   FvRoom .... shares of what the A take out of a cell (`down`) and bring to it (`up`) that C_up has
//               room for, 0 to 1
//   FvMix ..... of every A only the smaller share of its two cells: C = H - sum (1 - share) A / rho
// The two cells of a face use the same number, so that the total stays; where nothing is held back
// C is H, bit for bit. A limit in every stage would be simpler, but costs WENO5 its order where a
// smooth wave touches a bound.
//
// Sources are in H and in C_up alike. The limiter moves the scalar and makes or destroys none: what a
// source, a wall or the start puts outside the bounds is not cut off.
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

#include "lattiflow/detail/cell/weno_scalar.hpp"

namespace lattiflow::detail {

inline void fv_check_bounds(double lower, double upper) {
  if (!(lower < upper))
    throw std::invalid_argument("lattiflow::set_scalar_bounds: the lower bound must be below the upper "
                                "one, got " + std::to_string(lower) + " and " + std::to_string(upper));
}

// Whether a scalar needs the limiter: the values of its scheme do not keep the bounds by themselves.
inline bool fv_bounded(ScalarScheme scheme, double lo, double hi) {
  return scheme != ScalarScheme::Lattice && !fv_limited(scheme) && (std::isfinite(lo) || std::isfinite(hi));
}

// Shares of a cell of value h (H) and density rho. a(ax, side): A at its faces, a(dim, 0): what it gets
// from itself (sponge layer, mass that leaves with its value).
template <class Real, class Anti>
KOKKOS_FORCEINLINE_FUNCTION void fv_room(const Anti& a, int dim, double h, double rho, double lo,
                                         double hi, Real& down, Real& up) {
  double in = 0, out = 0;
  const auto add = [&](double v) { (v > 0 ? in : out) += Kokkos::fabs(v); };
  for (int ax = 0; ax < dim; ++ax) {
    add(a(ax, 0));
    add(-a(ax, 1));
  }
  add(a(dim, 0));
  const double low = rho * h - in + out;  // rho C_up
  const auto share = [](double room, double need) {
    return need > 0 ? Real(Kokkos::fmin(Kokkos::fmax(room / need, 0.0), 1.0)) : Real(1);
  };
  down = share(low - rho * lo, out);
  up = share(rho * hi - low, in);
}

// The part of A that is held back at the face between cell 0 and cell 1 (A > 0: from 0 to 1).
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION double fv_held(Real a, Real down0, Real up0, Real down1, Real up1) {
  return double(1 - (a > 0 ? Kokkos::fmin(down0, up1) : Kokkos::fmin(down1, up0))) * double(a);
}

// The value of the cell. down(ax, o), up(ax, o): the shares of the cell at distance o along the axis.
template <class Real, class Anti, class Down, class Up>
KOKKOS_FORCEINLINE_FUNCTION Real fv_mix(const Anti& a, const Down& down, const Up& up, int dim, Real h,
                                        double rho) {
  const Real d = down(0, 0), u = up(0, 0), own = a(dim, 0);
  double more = -double(1 - (own > 0 ? u : d)) * double(own);
  for (int ax = 0; ax < dim; ++ax)
    more += fv_held(a(ax, 1), d, u, down(ax, 1), up(ax, 1)) -
            fv_held(a(ax, 0), down(ax, -1), up(ax, -1), d, u);
  return more == 0 ? h : Real(double(h) + more / rho);
}

// Both steps on the regular grid. A: (x, y, z, axis) at the lower faces, (x, y, z, dim) of the cell;
// the slot of a boundary cell holds the upper face of the fluid cell below it.
template <class Real, class CView, class UView, class RView, class FlagView>
struct FvBounds {
  CView c;  // H, then the values in the bounds
  UView anti;
  RView rho;  // at the end of the window
  FlagView flags;
  CView down, up;
  double lo, hi;
  int n[3], dim;
  bool mix;  // the second step

  template <class View>
  KOKKOS_FORCEINLINE_FUNCTION Real at(const View& v, int x, int y, int z, int ax, int o) const {
    int p[3] = {x, y, z};
    p[ax] = fv_wrap(p[ax] + o, n[ax]);
    if constexpr (View::rank() == 4)
      return v(p[0], p[1], p[2], ax);
    else
      return v(p[0], p[1], p[2]);
  }
  KOKKOS_FUNCTION void operator()(const int x, const int y, const int z) const {
    const bool fluid = !is_boundary(flags(x, y, z));
    const auto a = [&](int ax, int side) {
      return ax == dim ? Real(anti(x, y, z, dim)) : at(anti, x, y, z, ax, side);
    };
    if (mix && fluid) {
      c(x, y, z) = fv_mix(a, [&](int ax, int o) { return at(down, x, y, z, ax, o); },
                          [&](int ax, int o) { return at(up, x, y, z, ax, o); }, dim, Real(c(x, y, z)),
                          double(rho(x, y, z)));
    } else if (!mix) {
      Real d = 1, u = 1;
      if (fluid) fv_room(a, dim, double(c(x, y, z)), double(rho(x, y, z)), lo, hi, d, u);
      down(x, y, z) = d;
      up(x, y, z) = u;
    }
  }
};

}  // namespace lattiflow::detail
