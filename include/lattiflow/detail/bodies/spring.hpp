// Spring-mounted rigid body (internal, host): the body dynamics of
// fluid-structure interaction, independent of the grid. Per free axis
//   m x'' + c x' + k x = F_h,     c = 2 zeta sqrt(k m),
// with x the displacement of the body centre from its rest position and F_h
// the hydrodynamic force. Details: docs/algorithms/ibm.md, docs/methods.md §13.1.
//
// F_h comes from the immersed boundary method and depends on the new velocity,
// F_h = F - r (v' - v): spring_coupling.hpp.
//
// Integrator: Newmark average acceleration (beta = 1/4, gamma = 1/2) i.e. the
// trapezoidal rule
//   m (v' - v) = dt (F_h - c (v + v') / 2 - k (x + x') / 2),
//   x' = x + dt (v + v') / 2,
// second order, unconditionally stable, no numerical damping.
#pragma once

namespace lattiflow::detail {

struct SpringBody {
  double m = 1;        // body mass
  double c = 0, k = 0;  // damping coefficient and stiffness (same on each free axis)
  bool free[3] = {false, true, false};
  double x[3] = {0, 0, 0};  // displacement from the rest position
  double v[3] = {0, 0, 0};  // velocity
  // Angle turned since the body was added (rotation vector; rotation is prescribed). In 3D
  // it is the sum over the steps, exact while the axis stays the same.
  double turn[3] = {0, 0, 0};
  double a[3] = {0, 0, 0};  // porous shapes only: acceleration of the last step

  // Advance x and v over dt on the free axes under the force F - r (v' - v)
  // (r = 0 without `r`); returns the displacement over the step in dx and the
  // force used in Fh (0 on the other axes).
  void step(const double F[3], double dt, double dx[3], double Fh[3], const double* r = nullptr) {
    for (int i = 0; i < 3; ++i) {
      dx[i] = Fh[i] = 0;
      if (!free[i]) continue;
      const double h = 0.5 * c * dt + 0.25 * k * dt * dt, q = r ? r[i] * dt : 0.0;
      const double vn = ((m - h + q) * v[i] + dt * (F[i] - k * x[i])) / (m + h + q);
      Fh[i] = F[i] - (r ? r[i] : 0.0) * (vn - v[i]);
      dx[i] = 0.5 * dt * (v[i] + vn);
      x[i] += dx[i];
      v[i] = vn;
    }
  }
};

}  // namespace lattiflow::detail
