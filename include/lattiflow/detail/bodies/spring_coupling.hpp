// Spring-mounted bodies in the immersed boundary method (internal): the new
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
// rest. So, one kernel or loop per line:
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
template <int Dim, class MomView, class CView, class MView>
struct IbmInnerSum {
  using value_type = double[];
  MomView mom;
  CView fx, fy, fz;
  MView r0;     // from the centre, when the body was added
  BodyState s;  // c: centre, R: rotation since then; V, W: the last step of the body
  bool change;
  int nx, ny, nz;
  unsigned value_count = 3;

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
              sum[a] += d * (before ? gain - j : j);
            }
          if (before) continue;
          sum[0] += d * fx(x, y, z);
          sum[1] += d * fy(x, y, z);
          if constexpr (Dim == 3) sum[2] += d * fz(x, y, z);
        }
  }
  KOKKOS_FUNCTION void init(value_type sum) const {
    for (int a = 0; a < 3; ++a) sum[a] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int a = 0; a < 3; ++a) dst[a] += src[a];
  }
};

// F_m += dV times the marker force for the velocity 1 (state: V = dV of each body).
template <class MView, class IView, class BView>
struct IbmAddResponse {
  MView unit, force, dforce;
  IView body;
  BView state;
  KOKKOS_FUNCTION void operator()(const int m) const {
    for (int a = 0; a < 3; ++a) {
      dforce(m, a) = state(body(m)).V[a] * unit(m, a);
      force(m, a) += dforce(m, a);
    }
  }
};

// One spring-mounted body in the call below.
template <class MView>
struct SpringInStep {
  int body;  // index in `state`
  SpringBody* dyn;
  BodyState now;  // centre and velocity
  MView inside;   // the points inside, from the centre
  double F[3] = {0, 0, 0}, dx[3] = {0, 0, 0}, inertia[3] = {0, 0, 0};  // results: F_ibm, displacement, S + J
};

// Fields f and unit (force of the markers and that for the velocity 1): callable (x, y, z);
// mom: (x, y, z, 7) from IbmMoments. unit and unit_force come in as zeros. state: overwritten.
template <int Dim, class Exec, class Real, class MomView, class CView, class MView, class WView,
          class IView, class BView>
void spring_coupling(const MomView& mom, const CView (&f)[3], const CView (&unit)[3], const MView& pos,
                     const MView& force, const MView& dforce, const MView& unit_force, const WView& w,
                     const IView& body, const BView& state,
                     const typename BView::host_mirror_type& state_host, const int (&n)[3],
                     std::vector<SpringInStep<MView>>& bodies) {
  using Rest = IbmAtRest<MomView>;
  using Force = IbmBodyForce<MView, WView, IView>;
  using Inner = IbmInnerSum<Dim, MomView, CView, MView>;
  using Spread = IbmSpread<Dim, Real, MView, WView, CView>;
  const Kokkos::RangePolicy<Exec> markers(0, int(pos.extent(0)));
  for (std::size_t b = 0; b < state_host.extent(0); ++b) state_host(b) = BodyState{};
  for (const auto& s : bodies)
    for (int a = 0; a < 3; ++a) state_host(s.body).V[a] = s.dyn->free[a];
  Kokkos::deep_copy(state, state_host);
  for (int it = 0; it < kIbmIterations; ++it) {
    Kokkos::parallel_for("lattiflow::spring_interpolate", markers,
                         IbmInterpolate<Dim, Rest, CView, MView, IView, BView>{
                             Rest{mom}, unit[0], unit[1], unit[2], pos, body, state, unit_force, dforce,
                             n[0], n[1], n[2]});
    Kokkos::parallel_for("lattiflow::spring_spread", markers,
                         Spread{pos, dforce, w, unit[0], unit[1], unit[2], n[0], n[1], n[2]});
  }
  for (auto& s : bodies) {
    BodyState frame = s.now;
    for (int a = 0; a < 3; ++a) frame.W[a] = s.dyn->turn[a];
    step_rotation(frame);
    for (int a = 0; a < 3; ++a) frame.W[a] = s.now.W[a];
    const Kokkos::RangePolicy<Exec> points(0, int(s.inside.extent(0)));
    double R[3] = {0, 0, 0}, SR[3] = {0, 0, 0}, F[3], Fh[3], r[3];
    Kokkos::parallel_reduce("lattiflow::spring_force", markers, Force{force, w, body, s.body}, s.F);
    Kokkos::parallel_reduce("lattiflow::spring_force", markers, Force{unit_force, w, body, s.body}, R);
    Kokkos::parallel_reduce("lattiflow::spring_inside", points,
                            Inner{mom, f[0], f[1], f[2], s.inside, frame, true, n[0], n[1], n[2]}, s.inertia);
    Kokkos::parallel_reduce("lattiflow::spring_inside", points,
                            Inner{mom, unit[0], unit[1], unit[2], s.inside, frame, false, n[0], n[1], n[2]}, SR);
    for (int a = 0; a < 3; ++a) {
      F[a] = s.F[a] + s.inertia[a];
      r[a] = -R[a] - SR[a];
    }
    s.dyn->step(F, 1.0, s.dx, Fh, r);
    for (int a = 0; a < 3; ++a) {
      const double dv = s.dyn->free[a] ? s.dyn->v[a] - s.now.V[a] : 0.0;
      s.F[a] += R[a] * dv;
      s.inertia[a] += SR[a] * dv;
      state_host(s.body).V[a] = dv;
      s.dyn->turn[a] += s.now.W[a];
    }
  }
  Kokkos::deep_copy(state, state_host);
  Kokkos::parallel_for("lattiflow::spring_response", markers,
                       IbmAddResponse<MView, IView, BView>{unit_force, force, dforce, body, state});
  Kokkos::parallel_for("lattiflow::spring_spread", markers,
                       Spread{pos, dforce, w, f[0], f[1], f[2], n[0], n[1], n[2]});
}

}  // namespace lattiflow::detail
