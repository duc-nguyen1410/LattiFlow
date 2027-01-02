// Bodies on springs and free bodies in the immersed boundary method (internal): the new
// velocity of a body and the marker forces at that velocity, solved together.
// Used by the uniform and the refined solver at the end of the IBM forcing.
//
// The force of the fluid around a body in one step is
//   F_h = F_ibm + S + J,     F_ibm = -sum_m F_m w_m,
// where S + J is the change of the momentum of the fluid inside the body: S from
// the marker forces that act inside, J from streaming and the other forces
// (IbmMoments::change). F_ibm and S are linear in the velocity of the body:
//   F_h(v') = F_h(v) - (R - S_R) (v' - v),
// R and S_R: the marker force and its part inside for the velocity 1 in a fluid at
// rest. The same holds for the torque and the angular momentum about the centre when the
// flow turns the body: v is then (velocity, angular velocity), R and S_R are matrices.
// So, one kernel or loop per line (2. and 3. for each way to move):
//   1. IbmBodyForce, IbmInnerSum    F_h(v), v = velocity before the step
//   2. IbmInterpolate, IbmSpread    the marker forces for the velocity 1
//   3. IbmBodyForce, IbmInnerSum    R, S_R
//   4. SpringBody::step()           v'
//   5. IbmAddResponse, IbmSpread    F_m += (v' - v) times the forces of 2.
// The markers include some deep inside (add_inner_markers()); their forces are in
// F_ibm and, with the other sign, in S, so F_h does not hold them.
// Taking F_ibm at v, or the fluid inside as rigid, makes light bodies unstable:
// docs/methods.md §13.1.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/bodies/ibm.hpp"
#include "lattiflow/detail/bodies/spring.hpp"

namespace lattiflow::detail {

// The moments of IbmMoments with the same density and the velocity 0.
template <class MomView>
struct IbmAtRest {
  MomView mom;
  KOKKOS_FORCEINLINE_FUNCTION double operator()(int x, int y, int z, int c) const {
    return c == 0 ? double(mom(x, y, z, 0)) : 0.0;
  }
};

// Momentum that the fluid inside a body gains in the step: the sum over the points
// inside (one per cell, fixed in the frame of the body) of the field f and, with
// `change`, of the components 4..6 of IbmMoments, both interpolated with delta. The
// points move with the body: the momentum j* that a cell had after the step before is
// taken at the points of that step. With all of it at the points of today, a stream
// through the smooth edge would count as a force on the body.
// Moments as in IbmBodyForce, all about the centre of today: so the angular momentum of body
// and fluid about a fixed point is kept.
template <int Dim, class MomView, class CView, class MView>
struct IbmInnerSum {
  using value_type = double[];
  MomView mom;
  CView fx, fy, fz;
  MView r0;     // from the centre, when the body was added
  BodyState s;  // c: centre, R: rotation since then; V, W: the last step of the body
  bool change;
  int nx, ny, nz;
  unsigned value_count = 12;

  KOKKOS_FUNCTION void operator()(const int p, value_type sum) const {
    double X[3];
    for (int a = 0; a < 3; ++a)
      X[a] = s.c[a] + s.R[a][0] * r0(p, 0) + s.R[a][1] * r0(p, 1) + s.R[a][2] * r0(p, 2);
    add(X, false, sum);
    if (!change) return;
    const double d[3] = {X[0] - s.c[0], X[1] - s.c[1], X[2] - s.c[2]};
    X[0] -= s.V[0] + s.W[1] * d[2] - s.W[2] * d[1];
    X[1] -= s.V[1] + s.W[2] * d[0] - s.W[0] * d[2];
    X[2] -= s.V[2] + s.W[0] * d[1] - s.W[1] * d[0];
    add(X, true, sum);
  }
  KOKKOS_FUNCTION void add(const double* X, const bool before, value_type sum) const {
    const DeltaStencil<Dim> st(X);
    for (int dk = 0; dk < st.nz; ++dk)
      for (int dj = 0; dj < 4; ++dj)
        for (int di = 0; di < 4; ++di) {
          const double d = st.w[0][di] * st.w[1][dj] * st.w[2][dk];
          if (d == 0) continue;
          const int x = wrap_far(st.i0[0] + di, nx), y = wrap_far(st.i0[1] + dj, ny);
          const int z = Dim == 3 ? wrap_far(st.i0[2] + dk, nz) : 0;
          if (mom(x, y, z, 0) == 0) continue;  // boundary cell
          if (change)  // j* = rho u0 - change, but for a constant (half of the other forces)
            for (int a = 0; a < Dim; ++a) {
              const double gain = mom(x, y, z, 4 + a), j = double(mom(x, y, z, 0)) * mom(x, y, z, 1 + a);
              put(a, d * (before ? gain - j : j), X, sum);
            }
          if (before) continue;
          put(0, d * fx(x, y, z), X, sum);
          put(1, d * fy(x, y, z), X, sum);
          if constexpr (Dim == 3) put(2, d * fz(x, y, z), X, sum);
        }
  }
  KOKKOS_FUNCTION void put(const int a, const double F, const double* X, value_type sum) const {
    sum[a] += F;
    for (int k = 0; k < Dim; ++k) sum[3 + 3 * a + k] += F * (X[k] - s.c[k]);
  }
  KOKKOS_FUNCTION void init(value_type sum) const {
    for (int a = 0; a < 12; ++a) sum[a] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int a = 0; a < 12; ++a) dst[a] += src[a];
  }
};

// F_m += dV times the marker force for the velocity 1 and dW times that for the angular
// velocity 1 (state: V = dV and W = dW of each body).
template <class MView, class IView, class BView>
struct IbmAddResponse {
  Kokkos::Array<MView, 4> unit;  // velocity, then angular velocity about x, y, z
  MView force, dforce;
  IView body;
  BView state;
  KOKKOS_FUNCTION void operator()(const int m) const {
    const BodyState& s = state(body(m));
    for (int a = 0; a < 3; ++a) {
      dforce(m, a) = s.V[a] != 0 ? s.V[a] * unit[0](m, a) : 0.0;
      for (int k = 0; k < 3; ++k)
        if (s.W[k] != 0) dforce(m, a) += s.W[k] * unit[1 + k](m, a);
      force(m, a) += dforce(m, a);
    }
  }
};

// The force and the torque (F, T) from the 12 sums of IbmBodyForce or IbmInnerSum; with
// `only` >= 0 those of the component `only` of the force alone.
inline void force_torque(const double (&sum)[12], double (&out)[6], int only = -1) {
  const auto G = [&](int a, int b) { return only < 0 || a == only ? sum[3 + 3 * a + b] : 0.0; };
  for (int a = 0; a < 3; ++a) {
    out[a] = only < 0 || a == only ? sum[a] : 0.0;
    const int i = (a + 1) % 3, j = (a + 2) % 3;
    out[3 + a] = G(j, i) - G(i, j);  // T = r x F
  }
}

// Markers of body b whose delta function reaches a boundary cell.
template <int Dim, class MomView, class MView, class IView>
struct IbmAtWall {
  MomView mom;
  MView pos;
  IView body;
  int b, nx, ny, nz;
  KOKKOS_FUNCTION void operator()(const int m, int& n) const {
    if (body(m) != b) return;
    const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
    const DeltaStencil<Dim> st(X);
    for (int dk = 0; dk < st.nz; ++dk)
      for (int dj = 0; dj < 4; ++dj)
        for (int di = 0; di < 4; ++di)
          if (st.w[0][di] * st.w[1][dj] * st.w[2][dk] != 0 &&
              mom(wrap_far(st.i0[0] + di, nx), wrap_far(st.i0[1] + dj, ny),
                  Dim == 3 ? wrap_far(st.i0[2] + dk, nz) : 0, 0) == 0) {
            ++n;
            return;
          }
  }
};

// Smallest squared distance between the markers of bodies b and o (periodic box n).
template <int Dim, class MView, class IView>
struct IbmGap {
  MView pos;
  IView body;
  int b, o;
  double n[3];
  KOKKOS_FUNCTION void operator()(const int m, double& least) const {
    if (body(m) != b) return;
    for (int k = 0; k < int(pos.extent(0)); ++k) {
      if (body(k) != o) continue;
      double d2 = 0;
      for (int a = 0; a < Dim; ++a) {
        double d = pos(m, a) - pos(k, a);
        d -= n[a] * Kokkos::round(d / n[a]);
        d2 += d * d;
      }
      if (d2 < least) least = d2;
    }
  }
};

inline constexpr double kFreeBodyGap = 3.0;  // smallest distance of the markers of two bodies (cells)

// One body of the call below, moved by the flow or not.
struct IbmReach {
  int id;
  double c[3], radius;
};

// One spring-mounted or free body in the call below.
template <class MView>
struct SpringInStep {
  int body;  // index in `state`
  SpringBody* dyn;
  BodyState now;  // centre and velocity
  MView inside;   // the points inside, from the centre
  // results, forces and then torques about the centre: F_ibm, displacement and angle, S + J
  double F[6] = {}, dx[6] = {}, inertia[6] = {};
  double R[6][6] = {}, SR[6][6] = {};  // [i][j]: the force i for the velocity 1 along j
};

// Fields f and unit (force of the markers and that for the velocity 1): callable (x, y, z);
// mom: (x, y, z, 7) from IbmMoments. clear_unit() sets unit to 0. unit_force: made here when it
// is needed. state: overwritten. g: gravity, for the free bodies; all: every body, by its index in state.
template <int Dim, class Exec, class Real, class MomView, class CView, class Clear, class MView, class WView,
          class IView, class BView>
void spring_coupling(const MomView& mom, const CView (&f)[3], const CView (&unit)[3], const Clear& clear_unit,
                     const MView& pos, const MView& force, const MView& dforce,
                     Kokkos::Array<MView, 4>& unit_force, const WView& w,
                     const IView& body, const BView& state,
                     const typename BView::host_mirror_type& state_host, const int (&n)[3],
                     const std::array<double, 3>& g, const std::vector<IbmReach>& all,
                     std::vector<SpringInStep<MView>>& bodies) {
  using Rest = IbmAtRest<MomView>;
  using Force = IbmBodyForce<MView, WView, IView>;
  using Inner = IbmInnerSum<Dim, MomView, CView, MView>;
  using Spread = IbmSpread<Dim, Real, MView, WView, CView>;
  const Kokkos::RangePolicy<Exec> markers(0, int(pos.extent(0)));
  for (const auto& s : bodies) {  // no contact model: a free body stays away from walls and other bodies
    if (!s.dyn->loose) continue;
    const auto stop = [&](const std::string& what) {
      throw std::runtime_error("lattiflow::run: the free body with id " + std::to_string(all[s.body].id) +
                               " came within about two cells of " + what +
                               ". There is no model for the contact: end the run before that, or start the "
                               "body further away");
    };
    int touching = 0;
    Kokkos::parallel_reduce("lattiflow::free_body_wall", markers,
                            IbmAtWall<Dim, MomView, MView, IView>{mom, pos, body, s.body, n[0], n[1], n[2]},
                            touching);
    if (touching > 0) stop("a wall");
    for (int o = 0; o < int(all.size()); ++o) {
      const IbmReach &p = all[s.body], &q = all[o];
      double d2 = 0;
      for (int a = 0; a < Dim; ++a) {
        const double d = p.c[a] - q.c[a], near = d - n[a] * std::round(d / n[a]);
        d2 += near * near;
      }
      if (o == s.body || std::sqrt(d2) > p.radius + q.radius + kFreeBodyGap) continue;
      double least = 1e30;
      Kokkos::parallel_reduce("lattiflow::free_body_gap", markers,
                              IbmGap<Dim, MView, IView>{pos, body, s.body, o,
                                                        {double(n[0]), double(n[1]), double(n[2])}},
                              Kokkos::Min<double>(least));
      if (least < kFreeBodyGap * kFreeBodyGap) stop("the body with id " + std::to_string(q.id));
    }
  }
  // The sums over the markers of body s and over the fluid inside it, for the forces F_m with the field g.
  const auto sums = [&](const SpringInStep<MView>& s, const MView& F_m, const CView (&g)[3], bool change,
                        double (&F)[12], double (&S)[12]) {
    BodyState frame = s.now;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) frame.R[i][j] = s.dyn->Q[i][j];
    Kokkos::parallel_reduce("lattiflow::spring_force", markers,
                            Force{F_m, pos, w, body, s.body, {s.now.c[0], s.now.c[1], s.now.c[2]}}, F);
    Kokkos::parallel_reduce("lattiflow::spring_inside", Kokkos::RangePolicy<Exec>(0, int(s.inside.extent(0))),
                            Inner{mom, g[0], g[1], g[2], s.inside, frame, change, n[0], n[1], n[2]}, S);
  };
  double F[12], S[12];
  for (auto& s : bodies) {
    sums(s, force, f, true, F, S);
    force_torque(F, s.F);
    force_torque(S, s.inertia);
  }
  // Way 0: the velocity 1 along every free axis; the components of the marker force do not act on
  // one another, so one pass gives the response to each. Ways 1 to 3: turning about x, y, z.
  for (int way = 0; way < 4; ++way) {
    const auto moves = [&](const SpringInStep<MView>& s) {
      return way == 0 ? s.dyn->free[0] || s.dyn->free[1] || s.dyn->free[2] : s.dyn->free[2 + way];
    };
    bool any = false;
    for (std::size_t b = 0; b < state_host.extent(0); ++b) state_host(b) = BodyState{};
    for (const auto& s : bodies) {
      if (!moves(s)) continue;
      any = true;
      BodyState& one = state_host(s.body);
      for (int a = 0; a < 3; ++a) {
        one.c[a] = s.now.c[a];
        one.V[a] = way == 0 && s.dyn->free[a];
        one.W[a] = way == a + 1;
      }
    }
    if (!any) continue;
    MView& F_m = unit_force[way];
    if (F_m.extent(0) != pos.extent(0)) F_m = MView("lattiflow::spring_unit_force", pos.extent(0));
    Kokkos::deep_copy(Exec(), F_m, 0.0);
    clear_unit();
    Kokkos::deep_copy(state, state_host);
    for (int it = 0; it < kIbmIterations; ++it) {
      Kokkos::parallel_for("lattiflow::spring_interpolate", markers,
                           IbmInterpolate<Dim, Rest, CView, MView, IView, BView>{
                               Rest{mom}, unit[0], unit[1], unit[2], pos, body, state, F_m, dforce,
                               n[0], n[1], n[2]});
      Kokkos::parallel_for("lattiflow::spring_spread", markers,
                           Spread{pos, dforce, w, unit[0], unit[1], unit[2], n[0], n[1], n[2]});
    }
    for (auto& s : bodies) {
      if (!moves(s)) continue;
      sums(s, F_m, unit, false, F, S);
      for (int j = way == 0 ? 0 : 2 + way; j < (way == 0 ? 3 : 3 + way); ++j) {
        double r[6], sr[6];
        force_torque(F, r, way == 0 ? j : -1);
        force_torque(S, sr, way == 0 ? j : -1);
        for (int i = 0; i < 6; ++i) s.R[i][j] = r[i], s.SR[i][j] = sr[i];
      }
    }
  }
  for (std::size_t b = 0; b < state_host.extent(0); ++b) state_host(b) = BodyState{};
  for (auto& s : bodies) {
    double Fh[6], A[6][6];
    for (int i = 0; i < 6; ++i) {
      Fh[i] = s.F[i] + s.inertia[i];
      for (int j = 0; j < 6; ++j) A[i][j] = -s.R[i][j] - s.SR[i][j];
    }
    for (int a = 0; a < 3; ++a) Fh[a] += s.dyn->weight * g[a];
    s.dyn->step(Fh, 1.0, s.dx, A);
    for (int j = 0; j < 6; ++j) {
      if (!s.dyn->free[j]) continue;
      const double dq = j < 3 ? s.dyn->v[j] - s.now.V[j] : s.dyn->w[j - 3] - s.now.W[j - 3];
      for (int i = 0; i < 6; ++i) {
        s.F[i] += s.R[i][j] * dq;
        s.inertia[i] += s.SR[i][j] * dq;
      }
      (j < 3 ? state_host(s.body).V[j] : state_host(s.body).W[j - 3]) = dq;
    }
    double way[3], Q[3][3];
    for (int a = 0; a < 3; ++a) {
      way[a] = s.dyn->free[3 + a] ? s.dx[3 + a] : s.now.W[a];
      if (!s.dyn->free[3 + a]) s.dyn->turn[a] += s.now.W[a];
    }
    s.dyn->rotate(way, Q);
    std::copy(&Q[0][0], &Q[0][0] + 9, &s.dyn->Q[0][0]);
  }
  Kokkos::deep_copy(state, state_host);
  Kokkos::parallel_for("lattiflow::spring_response", markers,
                       IbmAddResponse<MView, IView, BView>{unit_force, force, dforce, body, state});
  Kokkos::parallel_for("lattiflow::spring_spread", markers,
                       Spread{pos, dforce, w, f[0], f[1], f[2], n[0], n[1], n[2]});
}

}  // namespace lattiflow::detail
