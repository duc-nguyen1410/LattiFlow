// Discrete adjoint, the kernels (docs/algorithms/adjoint.md). One time step of
// the uniform solver with a Brinkman field is
//
//   f*_new = C(P(f*), alpha),   P = streaming + boundaries,  C = collision,
//
// so its transpose is P^T (C^T lambda): first the adjoint collision, local to
// each cell (AdjointCollide), then the adjoint streaming (AdjointStream):
// populations travel against c_i (pull with -c_i), bounce-back maps to
// bounce-back, anti-bounce-back adds a local term of the outlet velocity.
//
//   BrinkmanStep ... the forward step (mode Step), or P alone (Pull), or C
//                    alone (Collide); templated on the number type so that
//                    Dual runs it as its own tangent
//   AdjointCollide . nu = (dC/df)^T lambda + g_pre,  g_alpha = (dC/dalpha)^T lambda
//   AdjointStream .. lambda_new = P^T nu + g_post  (+ dJ/d boundary values)
//   ObjectiveSum ... J of a steady state;  ObjectiveSeed ... dJ/df, dJ/dalpha
#pragma once

#include <Kokkos_Core.hpp>

#include "lattiflow/detail/adjoint/adjoint_cell.hpp"
#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/detail/uniform/time_step.hpp"

namespace lattiflow::detail {

enum class StepPart { Step, Pull, Collide };

// Forward step of every fluid cell (boundary cells are not touched).
template <class S, class R, class FIn, class FOut, class FlagView, class TableView, class AView>
struct BrinkmanStep {
  using Layout = typename FIn::array_layout;
  FIn f_in;     // f* at t (Collide: the pre-collision f)
  FOut f_out;   // f* at t + 1 (Pull: the pre-collision f)
  FlagView flags;
  TableView table;  // BcEntry<R>
  AView alpha;      // per-cell Brinkman coefficient
  double fb[3];     // uniform body force
  Rates rates;
  StepPart part;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    R f[S::Q];
    if (part == StepPart::Collide) {
      for (int i = 0; i < S::Q; ++i) f[i] = R(f_in(x, y, z, i));
    } else {
      const auto up = [&](int i, int& xs, int& ys, int& zs) {
        xs = wrap(x - S::cx(i), nx);
        ys = wrap(y - S::cy(i), ny);
        zs = S::dim == 3 ? wrap(z - S::cz(i), nz) : 0;
      };
      pull_cell<S, R, true>(
          table,
          [&](int i) {
            int xs, ys, zs;
            up(i, xs, ys, zs);
            return flags(xs, ys, zs);
          },
          [&](int i) {
            int xs, ys, zs;
            up(i, xs, ys, zs);
            return R(f_in(xs, ys, zs, i));
          },
          [&](int i) { return R(f_in(x, y, z, i)); }, f);
      if (part == StepPart::Pull) {
        for (int i = 0; i < S::Q; ++i) f_out(x, y, z, i) = f[i];
        return;
      }
    }
    const R Fb[3] = {R(fb[0]), R(fb[1]), R(fb[2])};
    const R a = R(alpha(x, y, z));
    R out[S::Q];
    brinkman_collide<S, R>(f, Fb, a, rates, out);
    for (int i = 0; i < S::Q; ++i) f_out(x, y, z, i) = out[i];
  }
};

// nu = (dC/df)^T lambda + g_pre and g_alpha = (dC/dalpha)^T lambda, cell by cell.
template <class S, class DView, class FlagView, class AView>
struct AdjointCollide {
  using Layout = typename DView::array_layout;
  DView fpre;    // pre-collision f of the forward state
  DView lambda;  // adjoint of f* (post-collision)
  DView gpre;    // dJ/df_pre of the objective (or empty)
  DView nu;      // out: adjoint of f_pre
  AView alpha;
  AView galpha;  // out: (dC/dalpha)^T lambda (or empty)
  FlagView flags;
  double fb[3];
  Rates rates;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) {
      for (int i = 0; i < S::Q; ++i) nu(x, y, z, i) = 0;
      if (galpha.data()) galpha(x, y, z) = 0;
      return;
    }
    double f[S::Q], mu[S::Q], fbar[S::Q], abar;
    for (int i = 0; i < S::Q; ++i) {
      f[i] = fpre(x, y, z, i);
      mu[i] = lambda(x, y, z, i);
    }
    brinkman_collide_adjoint<S>(f, fb, alpha(x, y, z), rates, mu, fbar, abar);
    for (int i = 0; i < S::Q; ++i)
      nu(x, y, z, i) = fbar[i] + (gpre.data() ? gpre(x, y, z, i) : 0.0);
    if (galpha.data()) galpha(x, y, z) = abar;
  }
};

// lambda_new = P^T nu + g_post: the transpose of streaming and boundaries.
// f*_k(y) is read by the fluid cell y + c_k (streaming) or, if that is a
// boundary cell, by y itself as the bounced-back population opp(k).
// bgrad (if given): dJ/d(u_x, u_y, u_z, rho) of each boundary id, (256, 4).
template <class S, class DView, class FView, class FlagView, class TableView, class BView>
struct AdjointStream {
  using Layout = typename DView::array_layout;
  DView nu;
  DView gpost;   // dJ/df* of the objective (or empty)
  DView out;     // lambda_new
  FView f;       // forward state f* (anti-bounce-back needs its velocity)
  FlagView flags;
  TableView table;  // BcEntry<double>
  BView bgrad;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) {
      for (int k = 0; k < S::Q; ++k) out(x, y, z, k) = 0;
      return;
    }
    double lam[S::Q];
    unsigned abb = 0;  // bit i: link i is filled by anti-bounce-back
    // Moving walls with balanced links use the local density rho(x) = sum_j f*_j(x)
    // in their momentum term (boundary.hpp): each such link adds 6 w_i c_i.u_w * nu_i
    // to every lambda_j (lsum), and its u_w gradient takes rho(x).
    const bool balanced = moving_links_balanced<S>(table, [&](int i) {
      return flags(wrap(x - S::cx(i), nx), wrap(y - S::cy(i), ny),
                   S::dim == 3 ? wrap(z - S::cz(i), nz) : 0);
    });
    double lsum = 0, rho_x = -1;  // rho_x < 0: not computed yet
    for (int k = 0; k < S::Q; ++k) {
      const int xn = wrap(x + S::cx(k), nx), yn = wrap(y + S::cy(k), ny);
      const int zn = S::dim == 3 ? wrap(z + S::cz(k), nz) : 0;
      const CellId id = flags(xn, yn, zn);
      if (!is_boundary(id)) {
        lam[k] = nu(xn, yn, zn, k);
        continue;
      }
      const int i = S::opp(k);
      const BcEntry<double> b = table(id);
      const double n = nu(x, y, z, i);
      const double w = S::w(i), ci[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
      if (b.type == kBcBounceBack && b.local_rho && balanced) {  // rho_w = rho(x)
        lam[k] = n;
        const double cu = ci[0] * b.ux + ci[1] * b.uy + ci[2] * b.uz;
        lsum += n * 6.0 * w * cu;
        if (bgrad.data()) {
          if (rho_x < 0) {
            rho_x = 0;
            for (int j = 0; j < S::Q; ++j) rho_x += f(x, y, z, j);
          }
          for (int a = 0; a < 3; ++a) Kokkos::atomic_add(&bgrad(id, a), n * 6.0 * w * rho_x * ci[a]);
        }
      } else if (b.type == kBcBounceBack) {  // f_i = f*_k + 6 w_i rho_w c_i.u_w
        lam[k] = n;
        if (bgrad.data()) {
          for (int a = 0; a < 3; ++a) Kokkos::atomic_add(&bgrad(id, a), n * 6.0 * w * b.rho * ci[a]);
          Kokkos::atomic_add(&bgrad(id, 3),
                             n * 6.0 * w * (ci[0] * b.ux + ci[1] * b.uy + ci[2] * b.uz));
        }
      } else {  // f_i = -f*_k + 2 w_i rho_w (1 + 4.5 (c_i.v)^2 - 1.5 v.v)
        lam[k] = -n;
        abb |= (1u << i);
      }
    }
    if (lsum != 0)
      for (int j = 0; j < S::Q; ++j) lam[j] += lsum;
    if (abb) {
      double rho = 0, v[3] = {0, 0, 0};
      for (int i = 0; i < S::Q; ++i) {
        const double fi = f(x, y, z, i);
        rho += fi;
        v[0] += fi * S::cx(i);
        v[1] += fi * S::cy(i);
        v[2] += fi * S::cz(i);
      }
      for (int a = 0; a < 3; ++a) v[a] /= rho;
      const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      double vb[3] = {0, 0, 0};
      for (int i = 0; i < S::Q; ++i) {
        if (!(abb & (1u << i))) continue;
        const double ci[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
        const double cv = ci[0] * v[0] + ci[1] * v[1] + ci[2] * v[2];
        const int xs = wrap(x - S::cx(i), nx), ys = wrap(y - S::cy(i), ny);
        const int zs = S::dim == 3 ? wrap(z - S::cz(i), nz) : 0;
        const CellId id = flags(xs, ys, zs);
        const double rw = table(id).rho, n = nu(x, y, z, i), w = S::w(i);
        for (int a = 0; a < 3; ++a) vb[a] += n * 2.0 * w * rw * (9.0 * cv * ci[a] - 3.0 * v[a]);
        if (bgrad.data())
          Kokkos::atomic_add(&bgrad(id, 3), n * 2.0 * w * (1.0 + 4.5 * cv * cv - 1.5 * vv));
      }
      double rb = 0, jb[3];
      for (int a = 0; a < 3; ++a) {
        rb -= vb[a] * v[a] / rho;
        jb[a] = vb[a] / rho;
      }
      for (int k = 0; k < S::Q; ++k) lam[k] += rb + S::cx(k) * jb[0] + S::cy(k) * jb[1] + S::cz(k) * jb[2];
    }
    for (int k = 0; k < S::Q; ++k) out(x, y, z, k) = lam[k] + (gpost.data() ? gpost(x, y, z, k) : 0.0);
  }
};

// Per-cell objective weights on the device (empty views: term absent).
template <class DeviceT>
struct ObjectiveViews {
  using S3 = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;
  using S4 = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;  // (dim, nx, ny, nz)
  S3 a, c;
  S4 b, ut;
  double d = 0;
  CellId force_id = 0;  // 0: no force term
  double force_dir[3] = {0, 0, 0};

  // Without the terms per cell gpre of ObjectiveSeed is zero, without the force gpost: the adjoint
  // steps then take an empty view and do not read it.
  bool cell_terms() const { return a.data() || b.data() || c.data() || d != 0; }
  bool force_term() const { return force_id != 0; }

  KOKKOS_INLINE_FUNCTION CellWeights at(int x, int y, int z, int dim) const {
    CellWeights w;
    if (a.data()) w.a = a(x, y, z);
    if (c.data()) w.c = c(x, y, z);
    for (int k = 0; k < dim; ++k) {
      if (b.data()) w.b[k] = b(k, x, y, z);
      if (ut.data()) w.ut[k] = ut(k, x, y, z);
    }
    w.d = d;
    return w;
  }
};

// J of a steady state: per-cell terms at the pre-collision f, plus
// force_dir . F of the momentum exchange on wall force_id (as boundary_force()).
template <class S, class DView, class FView, class FlagView, class TableView, class AView, class Obj>
struct ObjectiveSum {
  using Layout = typename DView::array_layout;
  DView fpre;
  FView f;
  FlagView flags;
  TableView table;  // BcEntry<double>
  AView alpha;
  Obj obj;
  double fb[3];
  double omega;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx, double& J) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    double fp[S::Q];
    for (int i = 0; i < S::Q; ++i) fp[i] = fpre(x, y, z, i);
    J += objective_cell<S>(fp, fb, alpha(x, y, z), omega, obj.at(x, y, z, S::dim));
    if (obj.force_id == 0) return;
    // the wall density as in MomentumExchange: rho(x) for a moving wall with balanced links
    double rho_w = table(obj.force_id).rho;
    if (table(obj.force_id).local_rho && moving_links_balanced<S>(table, [&](int i) {
          return flags(wrap(x - S::cx(i), nx), wrap(y - S::cy(i), ny),
                       S::dim == 3 ? wrap(z - S::cz(i), nz) : 0);
        })) {
      rho_w = 0;
      for (int j = 0; j < S::Q; ++j) rho_w += f(x, y, z, j);
    }
    for (int k = 1; k < S::Q; ++k) {
      const int xn = wrap(x + S::cx(k), nx), yn = wrap(y + S::cy(k), ny);
      const int zn = S::dim == 3 ? wrap(z + S::cz(k), nz) : 0;
      if (flags(xn, yn, zn) != obj.force_id) continue;
      const double fk = f(x, y, z, k);
      const double m = fk + bounce_back<S>(S::opp(k), fk, table(obj.force_id), rho_w);
      J += m * (obj.force_dir[0] * S::cx(k) + obj.force_dir[1] * S::cy(k) +
                obj.force_dir[2] * S::cz(k));
    }
  }
};

// Seeds of the adjoint: gpre = dJ/df_pre, gpost = dJ/df*,
// galpha = dJ/dalpha (explicit), bgrad += dJ/d boundary values (force term).
template <class S, class DView, class FView, class FlagView, class TableView, class AView, class BView,
          class Obj>
struct ObjectiveSeed {
  using Layout = typename DView::array_layout;
  DView fpre, gpre, gpost;
  FView f;  // the state f* (moving-wall density of the force term, as ObjectiveSum)
  FlagView flags;
  TableView table;
  AView alpha, galpha;
  BView bgrad;
  Obj obj;
  double fb[3];
  double omega;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    for (int i = 0; i < S::Q; ++i) gpre(x, y, z, i) = gpost(x, y, z, i) = 0;
    galpha(x, y, z) = 0;
    if (is_boundary(flags(x, y, z))) return;
    double fp[S::Q], g[S::Q], ab;
    for (int i = 0; i < S::Q; ++i) fp[i] = fpre(x, y, z, i);
    objective_cell_adjoint<S>(fp, fb, alpha(x, y, z), omega, obj.at(x, y, z, S::dim), g, ab);
    for (int i = 0; i < S::Q; ++i) gpre(x, y, z, i) = g[i];
    galpha(x, y, z) = ab;
    if (obj.force_id == 0) return;
    const BcEntry<double> b = table(obj.force_id);
    // a moving wall with balanced links: rho_w = rho(x) = sum_j f*_j (see ObjectiveSum)
    const bool local = b.local_rho && moving_links_balanced<S>(table, [&](int i) {
      return flags(wrap(x - S::cx(i), nx), wrap(y - S::cy(i), ny),
                   S::dim == 3 ? wrap(z - S::cz(i), nz) : 0);
    });
    double rho_w = b.rho;
    if (local) {
      rho_w = 0;
      for (int j = 0; j < S::Q; ++j) rho_w += f(x, y, z, j);
    }
    for (int k = 1; k < S::Q; ++k) {
      const int xn = wrap(x + S::cx(k), nx), yn = wrap(y + S::cy(k), ny);
      const int zn = S::dim == 3 ? wrap(z + S::cz(k), nz) : 0;
      if (flags(xn, yn, zn) != obj.force_id) continue;
      const double dc = obj.force_dir[0] * S::cx(k) + obj.force_dir[1] * S::cy(k) +
                        obj.force_dir[2] * S::cz(k);
      gpost(x, y, z, k) += 2.0 * dc;  // m = 2 f*_k + 6 w_i rho_w c_i.u_w
      const int i = S::opp(k);
      const double w = S::w(i), ci[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
      const double cu = ci[0] * b.ux + ci[1] * b.uy + ci[2] * b.uz;
      for (int a = 0; a < 3; ++a) Kokkos::atomic_add(&bgrad(obj.force_id, a), dc * 6.0 * w * rho_w * ci[a]);
      if (local) {  // d rho_w / d f*_j = 1
        for (int j = 0; j < S::Q; ++j) gpost(x, y, z, j) += dc * 6.0 * w * cu;
      } else {
        Kokkos::atomic_add(&bgrad(obj.force_id, 3), dc * 6.0 * w * cu);
      }
    }
  }
};

}  // namespace lattiflow::detail
