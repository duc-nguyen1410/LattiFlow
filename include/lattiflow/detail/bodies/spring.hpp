// Spring-mounted rigid body (internal, host): the body dynamics of
// fluid-structure interaction, independent of the grid. Per free axis
//   m x'' + c x' + k x = F_h,     c = 2 zeta sqrt(k m),
// with x the displacement of the body centre from its rest position and F_h
// the hydrodynamic force; turning about the centre is one more axis, with the
// moment of inertia for m, the angle for x and the torque for F_h.
// Details: docs/algorithms/ibm.md, docs/methods.md §13.1.
//
// F_h comes from the immersed boundary method and depends on the new velocity,
// F_h = F - A (q' - q), q = (v, w): spring_coupling.hpp.
//
// Integrator: Newmark average acceleration (beta = 1/4, gamma = 1/2) i.e. the
// trapezoidal rule
//   m (v' - v) = dt (F_h - c (v + v') / 2 - k (x + x') / 2),
//   x' = x + dt (v + v') / 2,
// second order, unconditionally stable, no numerical damping.
#pragma once

#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

inline void check_porous_spring(const SpringMount& sp, int dim) {
  check_spring(sp, dim);
  if (sp.inertia > 0)
    throw std::invalid_argument("lattiflow::add_geometry: a porous shape on a spring does not turn with the flow "
                                "(inertia); give angular_velocity for a turning one");
}

struct SpringBody {
  double m = 1;        // body mass
  double c = 0, k = 0;  // damping coefficient and stiffness (same on each free axis)
  double inertia = 1;   // moment of inertia about the centre (2D: about z)
  double ct = 0, kt = 0;  // damping coefficient and stiffness against turning
  bool free[6] = {false, true, false, false, false, false};  // along x, y, z, turning about x, y, z
  double x[3] = {0, 0, 0};  // displacement from the rest position
  double v[3] = {0, 0, 0};  // velocity
  // Angle turned since the body was added (rotation vector). In 3D it is the sum over the
  // steps, exact while the axis stays the same.
  double turn[3] = {0, 0, 0};
  double w[3] = {0, 0, 0};  // angular velocity (free axes)
  double a[3] = {0, 0, 0};  // porous shapes only: acceleration of the last step

  // Advance x, v, turn and w over dt on the free axes under the force and torque F - A (q' - q),
  // q = (v, w) (A = 0 without `A`); returns the displacement and the angle of the step in dx (0
  // on the other axes).
  void step(const double (&F)[6], double dt, double (&dx)[6], const double (*A)[6] = nullptr) {
    int n = 0, at[6];
    for (int i = 0; i < 6; ++i) {
      dx[i] = 0;
      if (free[i]) at[n++] = i;
    }
    // (mass + h + dt A) q' = (mass - h + dt A) q + dt (F - k x), h = c dt / 2 + k dt^2 / 4
    double M[6][6], q[6];
    for (int r = 0; r < n; ++r) {
      const int i = at[r];
      const bool turns = i >= 3;
      const double mass = turns ? inertia : m, stiff = turns ? kt : k;
      const double h = 0.5 * (turns ? ct : c) * dt + 0.25 * stiff * dt * dt;
      q[r] = dt * (F[i] - stiff * (turns ? turn[i - 3] : x[i]));
      for (int s = 0; s < n; ++s) {
        const double a = A ? A[i][at[s]] * dt : 0.0;
        q[r] += ((r == s ? mass - h : 0.0) + a) * speed(at[s]);
        M[r][s] = (r == s ? mass + h : 0.0) + a;
      }
    }
    for (int p = 0; p < n; ++p)  // elimination; the diagonal is the largest: no pivoting
      for (int r = p + 1; r < n; ++r) {
        const double f = M[r][p] / M[p][p];
        for (int s = p; s < n; ++s) M[r][s] -= f * M[p][s];
        q[r] -= f * q[p];
      }
    for (int r = n - 1; r >= 0; --r) {
      for (int s = r + 1; s < n; ++s) q[r] -= M[r][s] * q[s];
      q[r] /= M[r][r];
    }
    for (int r = 0; r < n; ++r) {
      const int i = at[r];
      dx[i] = 0.5 * dt * (speed(i) + q[r]);
      (i < 3 ? x[i] : turn[i - 3]) += dx[i];
      speed(i) = q[r];
    }
  }
  double& speed(int i) { return i < 3 ? v[i] : w[i - 3]; }
};

}  // namespace lattiflow::detail
