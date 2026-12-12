// Spring-mounted rigid body (internal, host): the body dynamics of
// fluid-structure interaction, independent of the grid. Per free axis
//   m x'' + c x' + k x = F_h,     c = 2 zeta sqrt(k m),
// with x the displacement of the body centre from its rest position and F_h
// the hydrodynamic force. Details: docs/algorithms/ibm.md, docs/methods.md §13.1.
//
// F_h comes from the immersed boundary method as F_h = F_ibm + m_f x'', where
// F_ibm = -sum_m F_m w_m and m_f x'' is the momentum change of the fluid
// inside the body, which moves with it (Uhlmann 2005). Both terms are
// explicit: F_ibm of the step just taken and m_f times the acceleration of
// the previous step. (Moving m_f x'' to the left side, (m - m_f) x'' = ...,
// is unstable for m* below about 2.5 with multi-direct forcing: see
// docs/methods.md §13.1.)
//
// Integrator: Newmark average acceleration (beta = 1/4, gamma = 1/2) with the
// force constant over the step, i.e. the trapezoidal rule
//   m (v' - v) = dt (F_h - c (v + v') / 2 - k (x + x') / 2),
//   x' = x + dt (v + v') / 2,
// second order, unconditionally stable, no numerical damping.
#pragma once

namespace lattiflow::detail {

struct SpringBody {
  double m = 1;        // body mass
  double m_fluid = 0;  // mass of the fluid inside the body (moves with it)
  double c = 0, k = 0;  // damping coefficient and stiffness (same on each free axis)
  bool free[3] = {false, true, false};
  double x[3] = {0, 0, 0};  // displacement from the rest position
  double v[3] = {0, 0, 0};  // velocity
  double a[3] = {0, 0, 0};  // acceleration over the last step, (v' - v) / dt

  // Advance x and v over dt on the free axes under the force F_ibm (constant
  // over the step); returns the displacement over the step in dx and the
  // hydrodynamic force F_h = F_ibm + m_f a used (0 on the other axes).
  void step(const double F[3], double dt, double dx[3], double Fh[3]) {
    for (int i = 0; i < 3; ++i) {
      dx[i] = Fh[i] = 0;
      if (!free[i]) continue;
      Fh[i] = F[i] + m_fluid * a[i];
      const double h = 0.5 * c * dt + 0.25 * k * dt * dt;
      const double vn = ((m - h) * v[i] + dt * (Fh[i] - k * x[i])) / (m + h);
      dx[i] = 0.5 * dt * (v[i] + vn);
      x[i] += dx[i];
      a[i] = (vn - v[i]) / dt;
      v[i] = vn;
    }
  }
};

}  // namespace lattiflow::detail
