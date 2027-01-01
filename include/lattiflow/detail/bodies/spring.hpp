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
// A free body (density) has no spring; its weight is added to F_h. In 3D its moment of inertia
// turns with it, I(t) = Q I Q^T: I' w' - I w = dt T, with I' found by repetition, keeps the
// angular momentum.
#pragma once

#include "lattiflow/detail/bodies/ibm_markers.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

inline void check_porous_spring(const GeometryOptions& o, int dim) {
  check_spring(o, dim);
  if (o.density > 0)
    throw std::invalid_argument("lattiflow::add_geometry: a porous shape does not fall or rise freely (density)");
  if (o.spring.inertia > 0)
    throw std::invalid_argument("lattiflow::add_geometry: a porous shape on a spring does not turn with the flow "
                                "(inertia); give angular_velocity for a turning one");
}

struct SpringBody {
  double m = 1;        // body mass
  double c = 0, k = 0;  // damping coefficient and stiffness (same on each free axis)
  double I[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // moment of inertia about the centre, unturned
  double weight = 0;    // free body: its mass less that of the fluid it displaces; times gravity
  double ct = 0, kt = 0;  // damping coefficient and stiffness against turning
  bool free[6] = {false, true, false, false, false, false};  // along x, y, z, turning about x, y, z
  bool loose = false;   // a free body: no spring, and it must not touch anything

  // The free body of density rho and shape s; on a level with cells 1 / f as large as those of s.
  void set_free(double rho, const ShapeMass& s, int dim, double f) {
    const double cells = std::pow(f, dim);
    loose = true;
    m = rho * s.volume * cells;
    weight = (rho - 1) * s.volume * cells;
    c = k = ct = kt = 0;
    for (int a = 0; a < 3; ++a) {
      free[a] = a < dim;
      free[3 + a] = dim == 3 || a == 2;
      for (int b = 0; b < 3; ++b) I[a][b] = rho * s.I[a][b] * cells * f * f;
    }
  }
  double x[3] = {0, 0, 0};  // displacement from the rest position
  double v[3] = {0, 0, 0};  // velocity
  // Angle turned since the body was added: the sum over the steps (3D: only for a fixed axis), and
  // the rotation itself.
  double turn[3] = {0, 0, 0};
  double Q[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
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
    // (mass' + h + dt A) q' = (mass - h + dt A) q + dt (F - k x), h = c dt / 2 + k dt^2 / 4;
    // mass' = mass but for the moment of inertia in 3D, I' after the rotation of the step.
    double M[6][6], q[6], I0[3][3], I1[3][3];
    turned(Q, I0);
    turned(Q, I1);
    for (int it = 0; it < (free[3] ? 4 : 1); ++it) {
      for (int r = 0; r < n; ++r) {
        const int i = at[r];
        const bool turns = i >= 3;
        const double stiff = turns ? kt : k;
        const double h = 0.5 * (turns ? ct : c) * dt + 0.25 * stiff * dt * dt;
        q[r] = dt * (F[i] - stiff * (turns ? turn[i - 3] : x[i]));
        for (int s = 0; s < n; ++s) {
          const int j = at[s];
          const bool both = turns && j >= 3;
          const double a = A ? A[i][j] * dt : 0.0;
          q[r] += ((both ? I0[i - 3][j - 3] : r == s ? m : 0.0) - (r == s ? h : 0.0) + a) * speed(j);
          M[r][s] = (both ? I1[i - 3][j - 3] : r == s ? m : 0.0) + (r == s ? h : 0.0) + a;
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
      if (!free[3]) break;
      double way[3], next[3][3];
      for (int a = 0; a < 3; ++a) way[a] = 0.5 * dt * (w[a] + q[n - 3 + a]);
      rotate(way, next);
      turned(next, I1);
    }
    for (int r = 0; r < n; ++r) {
      const int i = at[r];
      dx[i] = 0.5 * dt * (speed(i) + q[r]);
      (i < 3 ? x[i] : turn[i - 3]) += dx[i];
      speed(i) = q[r];
    }
  }
  double& speed(int i) { return i < 3 ? v[i] : w[i - 3]; }
  // out = Q turned further by the rotation vector `way`.
  void rotate(const double (&way)[3], double (&out)[3][3]) const {
    BodyState s{};
    for (int a = 0; a < 3; ++a) s.W[a] = way[a];
    step_rotation(s);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) out[i][j] = s.R[i][0] * Q[0][j] + s.R[i][1] * Q[1][j] + s.R[i][2] * Q[2][j];
  }
  // The moment of inertia of the body turned by q: q I q^T.
  void turned(const double (&q)[3][3], double (&out)[3][3]) const {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        out[i][j] = 0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) out[i][j] += q[i][a] * I[a][b] * q[j][b];
      }
  }
  // Angle for the record: `turn` in 2D; in 3D axis times angle of Q, the angle from 0 to pi.
  void angle(int dim, std::array<double, 3>& out) const {
    out = {turn[0], turn[1], turn[2]};
    if (dim == 2) return;
    const double u[3] = {Q[2][1] - Q[1][2], Q[0][2] - Q[2][0], Q[1][0] - Q[0][1]};  // 2 sin(angle) axis
    const double s = 0.5 * std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const double co = 0.5 * (Q[0][0] + Q[1][1] + Q[2][2] - 1), al = std::atan2(s, co);
    if (co > 0 || s > 1e-6) {
      for (int a = 0; a < 3; ++a) out[a] = 0.5 * u[a] * (s > 1e-9 ? al / s : 1.0);
      return;
    }
    int k = 0;  // half a turn: the axis from Q + 1 = 2 axis axis^T
    for (int a = 1; a < 3; ++a)
      if (Q[a][a] > Q[k][k]) k = a;
    const double len = std::sqrt(2 * (Q[k][k] + 1));
    for (int a = 0; a < 3; ++a) out[a] = al * (Q[a][k] + (a == k)) / len;
  }
};

}  // namespace lattiflow::detail
