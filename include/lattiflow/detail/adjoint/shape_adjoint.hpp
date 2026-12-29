// Shape sensitivities (docs/adjoint-guide.md "Shape sensitivities",
// docs/algorithms/adjoint.md). Owned by KokkosSolver next to AdjointEngine.
//
// A body whose shape is a design variable enters the step in one of two ways,
// both set explicitly so that the step is a smooth function of the shape:
//
//   markers (IBM)  Lagrangian markers X_m with weights w_m (Solver::
//                  set_shape_markers): multi-direct forcing with Peskin's
//                  4-point delta, the formulas of ibm.hpp, inside the step:
//                    rho, u0 = (j + Fb/2)/rho        at the box cells (marker stencils)
//                    g^0 = 0; for k < K:  u_m = sum_x d_m(x) (u0 + g^k / (2 rho))
//                                         dF^k_m = 2 rho_m (U - u_m),  rho_m = sum_x d_m rho
//                                         g^{k+1} = g^k + sum_m w_m dF^k_m d_m(x)
//                    collision with the force Fb + g^K
//                  marker force F_m = sum_k dF^k_m; force on the body -sum_m w_m F_m
//   links (IBB)    interpolated bounce-back (Bouzidi 2001, boundary.hpp) on
//                  given links (cell, direction k, fraction q) into static walls
//                  (Solver::set_shape_links)
//
// One step f*_new = C(P(f*, q), Fb + g(P(f*, q), X, w)). The adjoint is the
// exact transpose, kernel by kernel:
//   AdjointCollide (adjoint_step.hpp, uniform force), redone with the cell
//   force at the box cells, which also gives the adjoint of the cell force
//   (forward-mode Dual through brinkman_collide); the IBM in reverse order
//   (ibm_reverse); AdjointStream (plain bounce-back) and a correction on the
//   links. The parameter adjoints: dJ/dX_m, dJ/dw_m, dJ/dq_l.
//
// The delta function phi(r) of Peskin (2002) is C1 (phi and phi' continuous,
// phi'' jumps at |r| = 1 and 2), so the step is continuously differentiable
// in X; the IBB step is continuous in q with a kink at q = 1/2 (the two
// Bouzidi branches have different slopes) and switches to plain bounce-back
// when the far cell is not fluid.
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/adjoint/adjoint_solver.hpp"
#include "lattiflow/detail/bodies/ibm.hpp"

namespace lattiflow::detail {

// ---- the delta function, any number type ------------------------------------------
KOKKOS_INLINE_FUNCTION double shape_sqrt(double a) { return Kokkos::sqrt(a); }
KOKKOS_INLINE_FUNCTION Dual shape_sqrt(const Dual& a) {
  const double s = Kokkos::sqrt(a.v);
  return Dual(s, 0.5 * a.d / s);
}

// peskin4() of ibm.hpp for double and Dual
template <class R>
KOKKOS_INLINE_FUNCTION R shape_phi(R r) {
  if (double(r) < 0) r = -r;
  const double a = double(r);
  if (a < 1) return R(0.125) * (R(3) - R(2) * r + shape_sqrt(R(1) + R(4) * r - R(4) * r * r));
  if (a < 2) return R(0.125) * (R(5) - R(2) * r - shape_sqrt(R(-7) + R(12) * r - R(4) * r * r));
  return R(0);
}

// d phi / dr
KOKKOS_INLINE_FUNCTION double shape_dphi(double r) {
  const double s = r < 0 ? -1.0 : 1.0, a = r < 0 ? -r : r;
  if (a < 1) return s * 0.125 * (-2.0 + (2.0 - 4.0 * a) / Kokkos::sqrt(1.0 + 4.0 * a - 4.0 * a * a));
  if (a < 2) return s * 0.125 * (-2.0 - (6.0 - 4.0 * a) / Kokkos::sqrt(-7.0 + 12.0 * a - 4.0 * a * a));
  return 0.0;
}

// First cell of the 4^Dim stencil of a marker (as DeltaStencil in ibm.hpp).
KOKKOS_INLINE_FUNCTION int shape_i0(double X) { return int(Kokkos::floor(X - 0.5)) - 1; }

// Weight of stencil slot s (di = s % 4, dj = s / 4 % 4, dk = s / 16).
template <int Dim, class R>
KOKKOS_INLINE_FUNCTION R shape_weight(const R* X, const int* i0, int s) {
  const int dd[3] = {s % 4, (s / 4) % 4, s / 16};
  R d = R(1);
  for (int a = 0; a < Dim; ++a) d *= shape_phi(X[a] - R(i0[a] + dd[a] + 0.5));
  return d;
}

// Weight and its gradient with respect to X.
template <int Dim>
KOKKOS_INLINE_FUNCTION double shape_weight_grad(const double* X, const int* i0, int s, double* g) {
  const int dd[3] = {s % 4, (s / 4) % 4, s / 16};
  double p[3] = {1, 1, 1}, dp[3] = {0, 0, 0};
  for (int a = 0; a < Dim; ++a) {
    const double r = X[a] - (i0[a] + dd[a] + 0.5);
    p[a] = shape_phi(r);
    dp[a] = shape_dphi(r);
  }
  for (int a = 0; a < 3; ++a) {
    g[a] = 0;
    if (a >= Dim) continue;
    double t = dp[a];
    for (int b = 0; b < Dim; ++b)
      if (b != a) t *= p[b];
    g[a] = t;
  }
  return p[0] * p[1] * p[2];
}

// objective_cell() of adjoint_cell.hpp for any number type (used with Dual
// for the derivative with respect to the cell force).
template <class S, class R>
KOKKOS_INLINE_FUNCTION R shape_objective_cell(const R* f, const R* Fb, const R& alpha, double omega,
                                              const CellWeights& w) {
  R rho, v[3], s, u[3], F[3];
  brinkman_moments<S>(f, Fb, alpha, rho, v, s, u, F);
  R J = R(w.a) * rho, usq = R(0), e2 = R(0);
  for (int a = 0; a < 3; ++a) {
    J += R(w.b[a]) * rho * u[a];
    usq += u[a] * u[a];
    e2 += (u[a] - R(w.ut[a])) * (u[a] - R(w.ut[a]));
  }
  J += R(0.5 * w.c) * e2;
  if (w.d != 0) {
    R P[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) P[a][b] = R(0);
    for (int i = 0; i < S::Q; ++i) {
      const double c[3] = {double(S::cx(i)), double(S::cy(i)), double(S::cz(i))};
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) P[a][b] += R(c[a] * c[b]) * f[i];
    }
    for (int a = 0; a < S::dim; ++a)
      for (int b = 0; b < S::dim; ++b)
        P[a][b] += -(a == b ? rho / R(3) : R(0)) - rho * u[a] * u[b] +
                   R(0.5) * (F[a] * u[b] + u[a] * F[b]);
    R PP = R(0);
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) PP += P[a][b] * P[a][b];
    const double k = 1.0 - 0.5 * omega, nu = (1.0 / omega - 0.5) / 3.0;
    J += R(w.d) * (R(k * k) * PP / (R(2.0 * nu) * rho) + alpha * rho * usq);
  }
  return J;
}

template <class S, class Exec, class Real>
class ShapeEngine {
 public:
  using Adj = AdjointEngine<S, Exec, Real>;
  using Mem = typename Exec::memory_space;
  using Layout = typename Exec::array_layout;
  using DeviceT = Kokkos::Device<Exec, Mem>;
  using DView = typename Adj::DView;
  using AView = typename Adj::AView;
  using BView = typename Adj::BView;
  using TableD = typename Adj::TableD;
  using TableX = typename Adj::TableX;
  using Obj = typename Adj::Obj;
  static constexpr int Dim = S::dim;
  static constexpr int NS = Dim == 3 ? 64 : 16;  // stencil slots per marker
  static constexpr int K = kIbmIterations;
  template <class T>
  using V1 = Kokkos::View<T*, DeviceT>;
  template <class T>
  using V2 = Kokkos::View<T**, DeviceT>;
  template <class T>
  using V3 = Kokkos::View<T***, DeviceT>;
  template <class T>
  using P4 = Kokkos::View<T****, Layout, DeviceT>;
  using CellInt = Kokkos::View<int***, Layout, DeviceT>;

  // forward intermediates of the IBM (number type R)
  template <class R>
  struct Work {
    P4<R> fpre;          // pre-collision populations
    V2<R> pos;           // (M, 3) marker positions
    V1<R> w;             // (M) weights
    V2<R> lq;            // (rows, Q) link fractions (-1: none)
    V1<R> rho, rm;       // (nb) density, (M) rho_m
    V2<R> u0, fm;        // (nb, 3) u0, (M, 3) F_m
    V3<R> G, um, df;     // (K+1, nb, 3) g^k, (K, M, 3) u_m, dF_m
  };

  bool active() const { return !hpos_.empty() || !hlq_.empty(); }
  int num_markers() const { return int(hw_.size()); }
  int num_links() const { return int(hlq_.size()); }

  // ---- definition (host) -------------------------------------------------------------
  void set_markers(const std::vector<double>& pos, const std::vector<double>& w,
                   std::array<double, 3> velocity) {
    if (pos.size() != 3 * w.size())
      throw std::invalid_argument("lattiflow::set_shape_markers: positions must have 3 values per "
                                  "marker (weights: one)");
    for (double v : pos)
      if (!std::isfinite(v)) throw std::invalid_argument("lattiflow::set_shape_markers: non-finite position");
    for (double v : w)
      if (!(v >= 0) || !std::isfinite(v))
        throw std::invalid_argument("lattiflow::set_shape_markers: weights must be finite and >= 0");
    hpos_ = pos;
    hw_ = w;
    for (int a = 0; a < 3; ++a) U_[a] = a < Dim ? velocity[a] : 0.0;
    dirty_ = true;
  }

  void set_links(const std::vector<int>& cells, const std::vector<int>& dirs,
                 const std::vector<double>& q) {
    if (cells.size() != 3 * q.size() || dirs.size() != q.size())
      throw std::invalid_argument("lattiflow::set_shape_links: need 3 cell indices and one "
                                  "direction per link fraction");
    for (std::size_t l = 0; l < q.size(); ++l) {
      if (!(q[l] > 0.0 && q[l] <= 1.0))
        throw std::invalid_argument("lattiflow::set_shape_links: fractions must be in (0, 1]");
      if (dirs[l] < 1 || dirs[l] >= S::Q)
        throw std::invalid_argument("lattiflow::set_shape_links: direction out of range");
    }
    hlcell_ = cells;
    hldir_ = dirs;
    hlq_ = q;
    dirty_ = true;
  }

  // update_boundary(): the walls at the ends of the links are checked again.
  void boundary_changed() { dirty_ = true; }

  void clear() {
    hpos_.clear();
    hw_.clear();
    hlcell_.clear();
    hldir_.clear();
    hlq_.clear();
    dirty_ = true;
    M_ = nb_ = L_ = rows_ = 0;
  }

  // ---- forward ---------------------------------------------------------------------
  // run(): prepare once, then forward_step() per time step.
  template <class Flow>
  TableD prepare_run(const Adj& adj, const Flow& fl) {
    prepare(adj, fl);
    return Adj::table_double(fl);
  }
  template <class Flow, class FView>
  void forward_step(const Adj& adj, const Flow& fl, const TableD& td, const FView& in,
                    const FView& out) const {
    step<double>(adj, fl, td, in, out, base_, true);
  }

  // J at the current state (force direction e of the marker force -sum w_m F_m).
  template <class Flow>
  double objective(const Adj& adj, const Flow& fl, const Objective& o, std::array<double, 3> e) {
    prepare(adj, fl);
    const Obj obj = adj.upload_objective(fl, o);
    base_state(adj, fl);
    return objective_value(adj, fl, obj, e);
  }

  // ---- steady adjoint ----------------------------------------------------------------
  template <class Flow>
  ShapeResult adjoint(const Adj& adj, const Flow& fl, const Objective& o, std::array<double, 3> e,
                      const AdjointOptions& opt) {
    if (opt.check_every < 1 || opt.max_steps < 0 || !(opt.tolerance > 0))
      throw std::invalid_argument("lattiflow::shape_adjoint: need check_every >= 1, max_steps >= 0, "
                                  "tolerance > 0");
    prepare(adj, fl);
    const Config& c = fl.cfg;
    const Obj obj = adj.upload_objective(fl, o);
    base_state(adj, fl);
    ShapeResult res;
    res.objective = objective_value(adj, fl, obj, e);

    DView gpre = Adj::dview("sgpre", c), gpost = Adj::dview("sgpost", c), nu = Adj::dview("snu", c);
    DView lam = Adj::dview("slambda", c), lam2 = Adj::dview("slambda2", c);
    AView galpha("lattiflow::shape_galpha", c.nx, c.ny, c.nz);
    BView bgrad("lattiflow::shape_bgrad", kMaxBoundaryIds, 4);
    Seeds sd = seed(adj, fl, obj, e, gpre, gpost, galpha, bgrad);
    if (!obj.cell_terms()) gpre = DView();
    if (!obj.force_term()) gpost = DView();
    res.mass_mode = !Adj::has_pressure(fl);
    const double nq = double(Adj::fluid_cells(fl)) * S::Q;
    Grad gr = grad_views();
    const TableD td = Adj::table_double(fl);
    for (int st = 1; st <= opt.max_steps; ++st) {
      adjoint_one(adj, fl, td, lam, gpre, gpost, sd, nu, lam2, gr, false);
      res.steps = st;
      if (st % opt.check_every == 0 || st == opt.max_steps) {
        const double m_new = Adj::sum(fl, lam2) / nq, m_old = Adj::sum(fl, lam) / nq;
        const double d = res.mass_mode ? m_new - m_old : 0.0;
        const double sh = res.mass_mode ? m_new : 0.0;
        const double diff = Adj::max_diff(fl, lam2, lam, d), size = Adj::max_diff(fl, lam2, DView(), sh);
        if (res.mass_mode) Adj::shift(fl, lam2, -m_new);
        res.residual = size == 0 ? 0.0 : diff / size;
        std::swap(lam, lam2);
        if (res.residual <= opt.tolerance) {
          res.converged = true;
          break;
        }
      } else {
        std::swap(lam, lam2);
      }
    }
    adjoint_one(adj, fl, td, lam, gpre, gpost, sd, nu, lam2, gr, true);
    download_grad(gr, sd, res.positions, res.weights, res.fractions);
    return res;
  }

  // ---- one linearized step -------------------------------------------------------------
  template <class Flow>
  std::vector<double> tangent(const Adj& adj, const Flow& fl, const std::vector<double>& v,
                              const std::vector<double>& dpos, const std::vector<double>& dw,
                              const std::vector<double>& dq) {
    prepare(adj, fl);
    const Config& c = fl.cfg;
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    if (v.size() != n * S::Q)
      throw std::invalid_argument("lattiflow::shape_tangent_step: v must have nx*ny*nz*q values");
    if (!dpos.empty() && dpos.size() != std::size_t(3 * M_))
      throw std::invalid_argument("lattiflow::shape_tangent_step: dpositions must have 3 values per marker");
    if (!dw.empty() && dw.size() != std::size_t(M_))
      throw std::invalid_argument("lattiflow::shape_tangent_step: dweights must have one value per marker");
    if (!dq.empty() && dq.size() != std::size_t(L_))
      throw std::invalid_argument("lattiflow::shape_tangent_step: dfractions must have one value per link");
    using XView = P4<Dual>;
    const DView base = Adj::dview("stan_base", c);
    copy_populations<Exec>(base, fl.f);
    const DView dv = Adj::upload_pops(v, c);
    XView in("lattiflow::stan_in", c.nx, c.ny, c.nz, S::Q), out("lattiflow::stan_out", c.nx, c.ny, c.nz, S::Q);
    Kokkos::parallel_for(
        "lattiflow::stan_pack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          for (int i = 0; i < S::Q; ++i) in(x, y, z, i) = Dual(base(x, y, z, i), dv(x, y, z, i));
        });
    Work<Dual> wk = alloc<Dual>(c);
    {  // marker and link parameters with their perturbations
      auto hp = Kokkos::create_mirror_view(wk.pos);
      auto hw = Kokkos::create_mirror_view(wk.w);
      for (int m = 0; m < M_; ++m) {
        for (int a = 0; a < 3; ++a) hp(m, a) = Dual(hpos_[3 * m + a], dpos.empty() ? 0.0 : dpos[3 * m + a]);
        hw(m) = Dual(hw_[m], dw.empty() ? 0.0 : dw[m]);
      }
      Kokkos::deep_copy(wk.pos, hp);
      Kokkos::deep_copy(wk.w, hw);
      auto hq = Kokkos::create_mirror_view(wk.lq);
      for (int r = 0; r < rows_; ++r)
        for (int i = 0; i < S::Q; ++i) hq(r, i) = Dual(-1.0);
      for (int l = 0; l < L_; ++l)
        hq(hlrow_[l], hldir_[l]) = Dual(hlq_[l], dq.empty() ? 0.0 : dq[l]);
      Kokkos::deep_copy(wk.lq, hq);
    }
    const TableX tx = Adj::table_dual(fl, {});
    step<Dual>(adj, fl, tx, in, out, wk, true);
    DView res = Adj::dview("stan_res", c);
    Kokkos::parallel_for(
        "lattiflow::stan_unpack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          for (int i = 0; i < S::Q; ++i) res(x, y, z, i) = out(x, y, z, i).d;
        });
    return Adj::download_pops(res, c);
  }

  template <class Flow>
  ShapeStep adjoint_step(const Adj& adj, const Flow& fl, const std::vector<double>& w) {
    prepare(adj, fl);
    const Config& c = fl.cfg;
    if (w.size() != std::size_t(c.nx) * c.ny * c.nz * S::Q)
      throw std::invalid_argument("lattiflow::shape_adjoint_step: w must have nx*ny*nz*q values");
    base_state(adj, fl);
    const DView lam = Adj::upload_pops(w, c);
    DView nu = Adj::dview("sastep_nu", c), out = Adj::dview("sastep_out", c);
    Seeds sd = empty_seeds();
    Grad gr = grad_views();
    adjoint_one(adj, fl, Adj::table_double(fl), lam, DView(), DView(), sd, nu, out, gr, true);
    ShapeStep r;
    r.populations = Adj::download_pops(out, c);
    download_grad(gr, sd, r.positions, r.weights, r.fractions);
    return r;
  }

  // ==== implementation (public: CUDA extended lambdas) ==================================
  struct Seeds {
    V2<double> fmbar;  // (M, 3) adjoint seed of F_m (marker force term)
    V2<double> gfobj;  // (nb, 3) dJ/d(cell force) at the box cells
    std::vector<double> wobj;  // dJ/dw_m explicit (host)
    V1<double> qobj;   // (L) dJ/dq explicit (force term on links)
  };
  struct Grad {
    V2<double> xb;  // (M, 3)
    V1<double> wb;  // (M)
    V1<double> qb;  // (L)
  };

  template <class R>
  Work<R> alloc(const Config& c) const {
    Work<R> w;
    w.fpre = P4<R>("lattiflow::shape_fpre", c.nx, c.ny, c.nz, S::Q);
    w.pos = V2<R>("lattiflow::shape_pos", M_, 3);
    w.w = V1<R>("lattiflow::shape_w", M_);
    w.lq = V2<R>("lattiflow::shape_lq", rows_, S::Q);
    w.rho = V1<R>("lattiflow::shape_rho", nb_);
    w.rm = V1<R>("lattiflow::shape_rm", M_);
    w.u0 = V2<R>("lattiflow::shape_u0", nb_, 3);
    w.fm = V2<R>("lattiflow::shape_fm", M_, 3);
    w.G = V3<R>("lattiflow::shape_G", K + 1, nb_, 3);
    w.um = V3<R>("lattiflow::shape_um", K, M_, 3);
    w.df = V3<R>("lattiflow::shape_df", K, M_, 3);
    return w;
  }

  // Build the device data from the host definition (markers' stencils and box
  // cells, link table) when it or the geometry changed.
  template <class Flow>
  void prepare(const Adj& adj, const Flow& fl) {
    if (!fl.unsupported.empty())
      throw std::logic_error("lattiflow: shape sensitivities do not support " + fl.unsupported);
    if (adj.active())
      throw std::logic_error("lattiflow: shape sensitivities cannot be combined with set_brinkman()");
    const Config& c = fl.cfg;
    if (!dirty_ && *fl.ids == ids_) return;
    ids_ = *fl.ids;
    dirty_ = false;
    const auto id_at = [&](int x, int y, int z) -> CellId {
      return ids_.empty() ? kFluid : ids_[(std::size_t(x) * c.ny + y) * c.nz + z];
    };
    // markers
    M_ = int(hw_.size());
    std::vector<int> mcell(std::size_t(M_) * NS, -1);
    std::map<std::array<int, 3>, int> box;
    std::vector<std::array<int, 3>> bcell;
    std::vector<std::vector<int>> bent;
    const int n[3] = {c.nx, c.ny, c.nz};
    for (int m = 0; m < M_; ++m) {
      int i0[3];
      for (int a = 0; a < 3; ++a) i0[a] = int(std::floor(hpos_[3 * m + a] - 0.5)) - 1;
      for (int s = 0; s < NS; ++s) {
        const int dd[3] = {s % 4, (s / 4) % 4, s / 16};
        std::array<int, 3> cc{0, 0, 0};
        for (int a = 0; a < Dim; ++a) cc[a] = ((i0[a] + dd[a]) % n[a] + n[a]) % n[a];
        if (is_boundary(id_at(cc[0], cc[1], cc[2]))) continue;
        auto [it, added] = box.try_emplace(cc, int(bcell.size()));
        if (added) {
          bcell.push_back(cc);
          bent.emplace_back();
        }
        mcell[std::size_t(m) * NS + s] = it->second;
        bent[it->second].push_back(m * NS + s);
      }
    }
    nb_ = int(bcell.size());
    mcell_ = V2<int>("lattiflow::shape_mcell", M_, NS);
    bcell_ = V2<int>("lattiflow::shape_bcell", nb_, 3);
    bptr_ = V1<int>("lattiflow::shape_bptr", nb_ + 1);
    std::size_t ne = 0;
    for (const auto& e : bent) ne += e.size();
    bent_ = V1<int>("lattiflow::shape_bent", ne);
    boxidx_ = CellInt("lattiflow::shape_boxidx", c.nx, c.ny, c.nz);
    {
      auto hm = Kokkos::create_mirror_view(mcell_);
      for (int m = 0; m < M_; ++m)
        for (int s = 0; s < NS; ++s) hm(m, s) = mcell[std::size_t(m) * NS + s];
      Kokkos::deep_copy(mcell_, hm);
      auto hb = Kokkos::create_mirror_view(bcell_);
      auto hp = Kokkos::create_mirror_view(bptr_);
      auto he = Kokkos::create_mirror_view(bent_);
      std::size_t k = 0;
      for (int b = 0; b < nb_; ++b) {
        for (int a = 0; a < 3; ++a) hb(b, a) = bcell[b][a];
        hp(b) = int(k);
        for (int e : bent[b]) he(k++) = e;
      }
      hp(nb_) = int(k);
      Kokkos::deep_copy(bcell_, hb);
      Kokkos::deep_copy(bptr_, hp);
      Kokkos::deep_copy(bent_, he);
      Kokkos::View<int***, Kokkos::LayoutRight, Kokkos::HostSpace> hx("lattiflow::shape_boxidx_h", c.nx,
                                                                         c.ny, c.nz);
      Kokkos::deep_copy(hx, -1);
      for (int b = 0; b < nb_; ++b) hx(bcell[b][0], bcell[b][1], bcell[b][2]) = b;
      auto dx = Kokkos::create_mirror_view_and_copy(Mem(), hx);
      copy_cells<Exec>(boxidx_, dx);
    }
    // links
    L_ = int(hlq_.size());
    std::map<std::array<int, 3>, int> rowmap;
    hlrow_.assign(L_, 0);
    hlwall_.assign(L_, 0);
    for (int l = 0; l < L_; ++l) {
      const int x = hlcell_[3 * l], y = hlcell_[3 * l + 1], z = hlcell_[3 * l + 2], k = hldir_[l];
      if (x < 0 || x >= c.nx || y < 0 || y >= c.ny || z < 0 || z >= c.nz || (Dim == 2 && z != 0))
        throw std::invalid_argument("lattiflow::set_shape_links: cell out of the grid");
      if (Dim == 2 && S::cz(k) != 0) throw std::invalid_argument("lattiflow::set_shape_links: bad direction");
      if (is_boundary(id_at(x, y, z)))
        throw std::invalid_argument("lattiflow::set_shape_links: a link starts in a boundary cell");
      const int xn = wrap_far(x + S::cx(k), c.nx), yn = wrap_far(y + S::cy(k), c.ny),
                zn = Dim == 3 ? wrap_far(z + S::cz(k), c.nz) : 0;
      const CellId wid = id_at(xn, yn, zn);
      const auto& e = fl.table_host(wid);
      if (!is_boundary(wid) || e.type != kBcBounceBack || e.local_rho || double(e.ux) != 0.0 ||
          double(e.uy) != 0.0 || double(e.uz) != 0.0)
        throw std::invalid_argument("lattiflow::set_shape_links: every link must end in a static wall "
                                    "cell (call set_geometry() first)");
      hlwall_[l] = wid;
      auto [it, added] = rowmap.try_emplace({x, y, z}, int(rowmap.size()));
      hlrow_[l] = it->second;
    }
    rows_ = int(rowmap.size());
    lrow_ = CellInt("lattiflow::shape_lrow", c.nx, c.ny, c.nz);
    lcell_ = V2<int>("lattiflow::shape_lcell", L_, 5);  // x, y, z, k, wall id
    {
      Kokkos::View<int***, Kokkos::LayoutRight, Kokkos::HostSpace> hr("lattiflow::shape_lrow_h", c.nx, c.ny,
                                                                         c.nz);
      Kokkos::deep_copy(hr, -1);
      for (const auto& [cc, r] : rowmap) hr(cc[0], cc[1], cc[2]) = r;
      auto dr = Kokkos::create_mirror_view_and_copy(Mem(), hr);
      copy_cells<Exec>(lrow_, dr);
      auto hl = Kokkos::create_mirror_view(lcell_);
      for (int l = 0; l < L_; ++l) {
        for (int a = 0; a < 3; ++a) hl(l, a) = hlcell_[3 * l + a];
        hl(l, 3) = hldir_[l];
        hl(l, 4) = hlwall_[l];
      }
      Kokkos::deep_copy(lcell_, hl);
    }
    // base (double) parameters, work arrays and scratch
    base_ = alloc<double>(c);
    gbar_ = V2<double>("lattiflow::shape_gbar", nb_, 3);
    ub0_ = V2<double>("lattiflow::shape_ub0", nb_, 3);
    ubm_ = V2<double>("lattiflow::shape_ubm", M_, 3);
    abar_ = V1<double>("lattiflow::shape_abar", nb_);
    rbm_ = V1<double>("lattiflow::shape_rbm", M_);
    {
      auto hp = Kokkos::create_mirror_view(base_.pos);
      auto hw = Kokkos::create_mirror_view(base_.w);
      for (int m = 0; m < M_; ++m) {
        for (int a = 0; a < 3; ++a) hp(m, a) = hpos_[3 * m + a];
        hw(m) = hw_[m];
      }
      Kokkos::deep_copy(base_.pos, hp);
      Kokkos::deep_copy(base_.w, hw);
      auto hq = Kokkos::create_mirror_view(base_.lq);
      Kokkos::deep_copy(hq, -1.0);
      for (int l = 0; l < L_; ++l) hq(hlrow_[l], hldir_[l]) = hlq_[l];
      Kokkos::deep_copy(base_.lq, hq);
      lqv_ = V1<double>("lattiflow::shape_lqv", L_);
      auto hv = Kokkos::create_mirror_view(lqv_);
      for (int l = 0; l < L_; ++l) hv(l) = hlq_[l];
      Kokkos::deep_copy(lqv_, hv);
    }
  }

  // One step in = f*(t) -> out = f*(t + 1) with number type R. The IBM
  // intermediates are left in wk (wk.fpre: the pre-collision populations).
  // collide = false stops after the IBM (the adjoint's base state).
  template <class R, class Flow, class Table, class FIn, class FOut>
  void step(const Adj& adj, const Flow& fl, const Table& table, const FIn& in, const FOut& out,
            const Work<R>& wk, bool collide) const {
    const Config& c = fl.cfg;
    const int nx = c.nx, ny = c.ny, nz = c.nz;
    const auto flags = fl.flags;
    const auto lrow = lrow_;
    const auto lq = wk.lq;
    const auto fpre = wk.fpre;
    const AView alpha = adj.alpha_view(c);
    const Rates rates = Adj::rates(c);
    const double fb[3] = {fl.force[0], fl.force[1], fl.force[2]};
    const bool fused = M_ == 0 && collide;
    // 1. streaming and boundaries (links: interpolated bounce-back)
    Kokkos::parallel_for(
        "lattiflow::shape_pull", Adj::range(c), KOKKOS_LAMBDA(const index_t idx) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          if (is_boundary(flags(x, y, z))) return;
          const auto up = [&](int i, int& xs, int& ys, int& zs) {
            xs = wrap(x - S::cx(i), nx);
            ys = wrap(y - S::cy(i), ny);
            zs = S::dim == 3 ? wrap(z - S::cz(i), nz) : 0;
          };
          const int row = lrow(x, y, z);
          const auto links = make_link_fns(
              [&](int k) { return row >= 0 ? R(lq(row, k)) : R(-1.0); },
              [&](int k) {
                int xs, ys, zs;
                up(k, xs, ys, zs);
                return R(in(xs, ys, zs, k));
              },
              [&](int k) {
                int xs, ys, zs;
                up(k, xs, ys, zs);
                return !is_boundary(flags(xs, ys, zs));
              });
          R f[S::Q];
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
                return R(in(xs, ys, zs, i));
              },
              [&](int i) { return R(in(x, y, z, i)); }, f, links);
          if (!fused) {
            for (int i = 0; i < S::Q; ++i) fpre(x, y, z, i) = f[i];
            return;
          }
          const R Fb[3] = {R(fb[0]), R(fb[1]), R(fb[2])};
          R o[S::Q];
          brinkman_collide<S, R>(f, Fb, R(alpha(x, y, z)), rates, o);
          for (int i = 0; i < S::Q; ++i) out(x, y, z, i) = o[i];
        });
    if (fused) return;
    // 2. IBM: moments at the box cells, then K direct-forcing iterations
    if (M_ > 0) {
      const auto bcell = bcell_;
      const auto bptr = bptr_;
      const auto bent = bent_;
      const auto mcell = mcell_;
      const auto pos = wk.pos;
      const auto wgt = wk.w;
      const auto rho = wk.rho, rm = wk.rm;
      const auto u0 = wk.u0, fm = wk.fm;
      const auto G = wk.G, um = wk.um, df = wk.df;
      const double U[3] = {U_[0], U_[1], U_[2]};
      Kokkos::parallel_for(
          "lattiflow::shape_ibm_moments", Kokkos::RangePolicy<Exec>(0, nb_), KOKKOS_LAMBDA(const int b) {
            const int x = bcell(b, 0), y = bcell(b, 1), z = bcell(b, 2);
            R r = R(0), j[3] = {R(0), R(0), R(0)};
            for (int i = 0; i < S::Q; ++i) {
              const R fi = fpre(x, y, z, i);
              r += fi;
              j[0] += fi * R(S::cx(i));
              j[1] += fi * R(S::cy(i));
              j[2] += fi * R(S::cz(i));
            }
            rho(b) = r;
            for (int a = 0; a < 3; ++a) {
              u0(b, a) = (j[a] + R(0.5 * fb[a])) / r;
              G(0, b, a) = R(0);
            }
          });
      for (int k = 0; k < K; ++k) {
        Kokkos::parallel_for(
            "lattiflow::shape_ibm_interpolate", Kokkos::RangePolicy<Exec>(0, M_), KOKKOS_LAMBDA(const int m) {
              const R X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
              int i0[3];
              for (int a = 0; a < 3; ++a) i0[a] = shape_i0(double(X[a]));
              R r = R(0), u[3] = {R(0), R(0), R(0)};
              for (int s = 0; s < NS; ++s) {
                const int b = mcell(m, s);
                if (b < 0) continue;
                const R d = shape_weight<Dim>(X, i0, s);
                if (k == 0) r += d * rho(b);
                const R h = R(0.5) / rho(b);
                for (int a = 0; a < Dim; ++a) u[a] += d * (u0(b, a) + h * G(k, b, a));
              }
              if (k == 0)
                rm(m) = r;
              else
                r = rm(m);
              for (int a = 0; a < 3; ++a) {
                const R dF = a < Dim ? R(2) * r * (R(U[a]) - u[a]) : R(0);
                um(k, m, a) = u[a];
                df(k, m, a) = dF;
                fm(m, a) = (k == 0 ? R(0) : fm(m, a)) + dF;
              }
            });
        Kokkos::parallel_for(
            "lattiflow::shape_ibm_spread", Kokkos::RangePolicy<Exec>(0, nb_), KOKKOS_LAMBDA(const int b) {
              R acc[3] = {R(0), R(0), R(0)};
              for (int e = bptr(b); e < bptr(b + 1); ++e) {
                const int m = bent(e) / NS, s = bent(e) % NS;
                const R X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
                int i0[3];
                for (int a = 0; a < 3; ++a) i0[a] = shape_i0(double(X[a]));
                const R d = shape_weight<Dim>(X, i0, s) * wgt(m);
                for (int a = 0; a < Dim; ++a) acc[a] += d * df(k, m, a);
              }
              for (int a = 0; a < 3; ++a) G(k + 1, b, a) = G(k, b, a) + acc[a];
            });
      }
    }
    if (!collide) return;
    // 3. collision with the cell force Fb + g
    const auto boxidx = boxidx_;
    const auto G = wk.G;
    Kokkos::parallel_for(
        "lattiflow::shape_collide", Adj::range(c), KOKKOS_LAMBDA(const index_t idx) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          if (is_boundary(flags(x, y, z))) return;
          R f[S::Q], o[S::Q];
          for (int i = 0; i < S::Q; ++i) f[i] = fpre(x, y, z, i);
          R Fb[3] = {R(fb[0]), R(fb[1]), R(fb[2])};
          const int b = boxidx(x, y, z);
          if (b >= 0)
            for (int a = 0; a < 3; ++a) Fb[a] += G(K, b, a);
          brinkman_collide<S, R>(f, Fb, R(alpha(x, y, z)), rates, o);
          for (int i = 0; i < S::Q; ++i) out(x, y, z, i) = o[i];
        });
  }

  // The forward intermediates at the current state (double).
  template <class Flow>
  void base_state(const Adj& adj, const Flow& fl) {
    const TableD td = Adj::table_double(fl);
    step<double>(adj, fl, td, fl.f, fl.f, base_, false);
  }

  // J: the cell terms with the cell force, the wall force term (interpolated
  // on the links) and the marker force term e . (-sum_m w_m F_m).
  template <class Flow>
  double objective_value(const Adj& adj, const Flow& fl, const Obj& obj, std::array<double, 3> ea) const {
    const Config& c = fl.cfg;
    const double e[3] = {ea[0], ea[1], ea[2]};
    const DView fpre = base_.fpre;
    const AView alpha = adj.alpha_view(c);
    double J = adj.objective_value(fl, obj, fpre);  // uniform force everywhere
    const double fb[3] = {fl.force[0], fl.force[1], fl.force[2]};
    const double omega = 1.0 / c.tau;
    if (M_ > 0) {  // box cells: the cell force; marker force
      const auto bcell = bcell_;
      const auto G = base_.G;
      double dJ = 0;
      Kokkos::parallel_reduce(
          "lattiflow::shape_objective_box", Kokkos::RangePolicy<Exec>(0, nb_),
          KOKKOS_LAMBDA(const int b, double& acc) {
            const int x = bcell(b, 0), y = bcell(b, 1), z = bcell(b, 2);
            double f[S::Q], F[3];
            for (int i = 0; i < S::Q; ++i) f[i] = fpre(x, y, z, i);
            for (int a = 0; a < 3; ++a) F[a] = fb[a] + G(K, b, a);
            const CellWeights w = obj.at(x, y, z, S::dim);
            acc += objective_cell<S>(f, F, alpha(x, y, z), omega, w) -
                   objective_cell<S>(f, fb, alpha(x, y, z), omega, w);
          },
          dJ);
      J += dJ;
      if (e[0] != 0 || e[1] != 0 || e[2] != 0) {
        const auto fm = base_.fm;
        const auto wgt = base_.w;
        double Jm = 0;
        Kokkos::parallel_reduce(
            "lattiflow::shape_objective_markers", Kokkos::RangePolicy<Exec>(0, M_),
            KOKKOS_LAMBDA(const int m, double& acc) {
              for (int a = 0; a < Dim; ++a) acc -= e[a] * wgt(m) * fm(m, a);
            },
            Jm);
        J += Jm;
      }
    }
    if (L_ > 0 && obj.force_id != 0) {  // wall force on links: interpolated instead of plain
      const auto lcell = lcell_;
      const auto lqv = lqv_;
      const auto f = fl.f;
      const auto flags = fl.flags;
      const int nx = c.nx, ny = c.ny, nz = c.nz;
      double dJ = 0;
      Kokkos::parallel_reduce(
          "lattiflow::shape_objective_links", Kokkos::RangePolicy<Exec>(0, L_),
          KOKKOS_LAMBDA(const int l, double& acc) {
            if (lcell(l, 4) != obj.force_id) return;
            const int x = lcell(l, 0), y = lcell(l, 1), z = lcell(l, 2), k = lcell(l, 3), i = S::opp(k);
            const double q = lqv(l), fk = f(x, y, z, k), fi = f(x, y, z, i);
            const int xf = wrap(x - S::cx(k), nx), yf = wrap(y - S::cy(k), ny),
                      zf = S::dim == 3 ? wrap(z - S::cz(k), nz) : 0;
            const double dc = obj.force_dir[0] * S::cx(k) + obj.force_dir[1] * S::cy(k) +
                              obj.force_dir[2] * S::cz(k);
            double back = fk;
            if (q >= 0.5)
              back = fk / (2 * q) + (2 * q - 1) / (2 * q) * fi;
            else if (!is_boundary(flags(xf, yf, zf)))
              back = 2 * q * fk + (1 - 2 * q) * double(f(xf, yf, zf, k));
            acc += dc * (back - fk);
          },
          dJ);
      J += dJ;
    }
    return J;
  }

  Seeds empty_seeds() const {
    Seeds sd;
    sd.fmbar = V2<double>("lattiflow::shape_fmbar", M_, 3);
    sd.gfobj = V2<double>("lattiflow::shape_gfobj", nb_, 3);
    sd.wobj.assign(M_, 0.0);
    sd.qobj = V1<double>("lattiflow::shape_qobj", L_);
    return sd;
  }

  Grad grad_views() const {
    return {V2<double>("lattiflow::shape_xb", M_, 3), V1<double>("lattiflow::shape_wb", M_),
            V1<double>("lattiflow::shape_qb", L_)};
  }

  // Seeds of the objective: gpre, gpost, galpha, bgrad as ObjectiveSeed, with
  // the cell force at the box cells and the interpolated links; the adjoints
  // of F_m and of the cell force, and the explicit dJ/dw, dJ/dq.
  template <class Flow>
  Seeds seed(const Adj& adj, const Flow& fl, const Obj& obj, std::array<double, 3> ea, const DView& gpre,
             const DView& gpost, const AView& galpha, const BView& bgrad) const {
    const Config& c = fl.cfg;
    const double e[3] = {ea[0], ea[1], ea[2]};
    const TableD td = Adj::table_double(fl);
    const DView fpre = base_.fpre;
    const AView alpha = adj.alpha_view(c);
    using Seed = ObjectiveSeed<S, DView, decltype(fl.f), decltype(fl.flags), TableD, AView, BView, Obj>;
    Kokkos::parallel_for("lattiflow::shape_seed", Adj::range(c),
                         Seed{fpre, gpre, gpost, fl.f, fl.flags, td, alpha, galpha, bgrad, obj,
                              {fl.force[0], fl.force[1], fl.force[2]}, 1.0 / c.tau, c.nx, c.ny, c.nz});
    Seeds sd = empty_seeds();
    const double fb[3] = {fl.force[0], fl.force[1], fl.force[2]};
    const double omega = 1.0 / c.tau;
    if (M_ > 0) {
      const auto bcell = bcell_;
      const auto G = base_.G;
      const auto gf = sd.gfobj;
      Kokkos::parallel_for(
          "lattiflow::shape_seed_box", Kokkos::RangePolicy<Exec>(0, nb_), KOKKOS_LAMBDA(const int b) {
            const int x = bcell(b, 0), y = bcell(b, 1), z = bcell(b, 2);
            double f[S::Q], F[3], g1[S::Q], g0[S::Q], a1, a0;
            for (int i = 0; i < S::Q; ++i) f[i] = fpre(x, y, z, i);
            for (int a = 0; a < 3; ++a) F[a] = fb[a] + G(K, b, a);
            const CellWeights w = obj.at(x, y, z, S::dim);
            const double al = alpha(x, y, z);
            objective_cell_adjoint<S>(f, F, al, omega, w, g1, a1);
            objective_cell_adjoint<S>(f, fb, al, omega, w, g0, a0);
            for (int i = 0; i < S::Q; ++i) gpre(x, y, z, i) += g1[i] - g0[i];
            galpha(x, y, z) += a1 - a0;
            Dual fd[S::Q];
            for (int i = 0; i < S::Q; ++i) fd[i] = Dual(f[i]);
            for (int a = 0; a < 3; ++a) {
              gf(b, a) = 0;
              if (a >= Dim) continue;
              Dual Fd[3] = {Dual(F[0]), Dual(F[1]), Dual(F[2])};
              Fd[a].d = 1;
              gf(b, a) = shape_objective_cell<S, Dual>(fd, Fd, Dual(al), omega, w).d;
            }
          });
      if (e[0] != 0 || e[1] != 0 || e[2] != 0) {  // J_m = -e . sum_m w_m F_m
        const auto wgt = base_.w;
        const auto fmb = sd.fmbar;
        Kokkos::parallel_for(
            "lattiflow::shape_seed_markers", Kokkos::RangePolicy<Exec>(0, M_), KOKKOS_LAMBDA(const int m) {
              for (int a = 0; a < 3; ++a) fmb(m, a) = a < Dim ? -e[a] * wgt(m) : 0.0;
            });
        auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), base_.fm);
        for (int m = 0; m < M_; ++m)
          for (int a = 0; a < Dim; ++a) sd.wobj[m] -= e[a] * hf(m, a);
      }
    }
    if (L_ > 0 && obj.force_id != 0) {  // wall force through interpolated links
      const auto lcell = lcell_;
      const auto lqv = lqv_;
      const auto f = fl.f;
      const auto flags = fl.flags;
      const auto qo = sd.qobj;
      const int nx = c.nx, ny = c.ny, nz = c.nz;
      Kokkos::parallel_for(
          "lattiflow::shape_seed_links", Kokkos::RangePolicy<Exec>(0, L_), KOKKOS_LAMBDA(const int l) {
            if (lcell(l, 4) != obj.force_id) return;
            const int x = lcell(l, 0), y = lcell(l, 1), z = lcell(l, 2), k = lcell(l, 3), i = S::opp(k);
            const double q = lqv(l), fk = f(x, y, z, k), fi = f(x, y, z, i);
            const int xf = wrap(x - S::cx(k), nx), yf = wrap(y - S::cy(k), ny),
                      zf = S::dim == 3 ? wrap(z - S::cz(k), nz) : 0;
            const double dc = obj.force_dir[0] * S::cx(k) + obj.force_dir[1] * S::cy(k) +
                              obj.force_dir[2] * S::cz(k);
            if (q >= 0.5) {  // back = fk / (2q) + (2q - 1) / (2q) fi
              Kokkos::atomic_add(&gpost(x, y, z, k), dc * (0.5 / q - 1.0));
              Kokkos::atomic_add(&gpost(x, y, z, i), dc * (2 * q - 1) / (2 * q));
              qo(l) = dc * (fi - fk) / (2 * q * q);
            } else if (!is_boundary(flags(xf, yf, zf))) {  // back = 2q fk + (1 - 2q) f_far
              Kokkos::atomic_add(&gpost(x, y, z, k), dc * (2 * q - 1));
              Kokkos::atomic_add(&gpost(xf, yf, zf, k), dc * (1 - 2 * q));
              qo(l) = dc * 2 * (fk - double(f(xf, yf, zf, k)));
            }
          });
    }
    return sd;
  }

  // One adjoint step: lam_out = P^T (C^T lam + IBM^T + gpre) + gpost; with
  // grad, also the parameter adjoints (dJ/dX, dJ/dw, dJ/dq without the
  // explicit objective parts, added in download_grad).
  template <class Flow>
  void adjoint_one(const Adj& adj, const Flow& fl, const TableD& td, const DView& lam, const DView& gpre,
                   const DView& gpost, const Seeds& sd, const DView& nu, const DView& out, const Grad& gr,
                   bool grad) const {
    const Config& c = fl.cfg;
    adj.adjoint_collide(fl, base_.fpre, lam, gpre, nu, AView());
    if (M_ > 0) ibm_reverse(adj, fl, lam, gpre, sd, nu, gr, grad);
    adj.adjoint_stream(fl, td, nu, gpost, out, BView());
    if (L_ > 0) {
      const auto lcell = lcell_;
      const auto lqv = lqv_;
      const auto f = fl.f;
      const auto flags = fl.flags;
      const auto qb = gr.qb;
      const int nx = c.nx, ny = c.ny, nz = c.nz;
      Kokkos::parallel_for(
          "lattiflow::shape_adjoint_links", Kokkos::RangePolicy<Exec>(0, L_), KOKKOS_LAMBDA(const int l) {
            const int x = lcell(l, 0), y = lcell(l, 1), z = lcell(l, 2), k = lcell(l, 3), i = S::opp(k);
            const double q = lqv(l), n = nu(x, y, z, i);
            const int xf = wrap(x - S::cx(k), nx), yf = wrap(y - S::cy(k), ny),
                      zf = S::dim == 3 ? wrap(z - S::cz(k), nz) : 0;
            // AdjointStream took the plain bounce-back f_i = f*_k: lam_k(x) += n
            double qbar = 0;
            if (q >= 0.5) {
              Kokkos::atomic_add(&out(x, y, z, k), (0.5 / q - 1.0) * n);
              Kokkos::atomic_add(&out(x, y, z, i), (2 * q - 1) / (2 * q) * n);
              qbar = n * (double(f(x, y, z, i)) - double(f(x, y, z, k))) / (2 * q * q);
            } else if (!is_boundary(flags(xf, yf, zf))) {
              Kokkos::atomic_add(&out(x, y, z, k), (2 * q - 1) * n);
              Kokkos::atomic_add(&out(xf, yf, zf, k), (1 - 2 * q) * n);
              qbar = 2 * n * (double(f(x, y, z, k)) - double(f(xf, yf, zf, k)));
            }
            if (grad) qb(l) = qbar;
          });
    }
  }

  // The box cells' collision with the cell force and the IBM in reverse;
  // adds the adjoint of the pre-collision populations at the box cells to nu.
  template <class Flow>
  void ibm_reverse(const Adj& adj, const Flow& fl, const DView& lam, const DView& gpre, const Seeds& sd,
                   const DView& nu, const Grad& gr, bool grad) const {
    const Config& c = fl.cfg;
    const AView alpha = adj.alpha_view(c);
    const Rates rates = Adj::rates(c);
    const double fb[3] = {fl.force[0], fl.force[1], fl.force[2]};
    const double U[3] = {U_[0], U_[1], U_[2]};
    const DView fpre = base_.fpre;
    const auto bcell = bcell_;
    const auto bptr = bptr_;
    const auto bent = bent_;
    const auto mcell = mcell_;
    const auto pos = base_.pos;
    const auto wgt = base_.w;
    const auto rho = base_.rho, rm = base_.rm;
    const auto u0 = base_.u0;
    const auto G = base_.G, um = base_.um, df = base_.df;
    const auto gfobj = sd.gfobj, fmbar = sd.fmbar;
    const auto xb = gr.xb;
    const auto wb = gr.wb;
    const bool has_gpre = gpre.data() != nullptr;
    const auto gbar = gbar_, ub0 = ub0_, ubm = ubm_;
    const auto abar = abar_, rbm = rbm_;
    // collision of the box cells with the cell force
    Kokkos::parallel_for(
        "lattiflow::shape_adjoint_box_collide", Kokkos::RangePolicy<Exec>(0, nb_), KOKKOS_LAMBDA(const int b) {
          const int x = bcell(b, 0), y = bcell(b, 1), z = bcell(b, 2);
          double f[S::Q], mu[S::Q], fbar[S::Q], F[3], ab;
          for (int i = 0; i < S::Q; ++i) {
            f[i] = fpre(x, y, z, i);
            mu[i] = lam(x, y, z, i);
          }
          for (int a = 0; a < 3; ++a) F[a] = fb[a] + G(K, b, a);
          const double al = alpha(x, y, z);
          brinkman_collide_adjoint<S>(f, F, al, rates, mu, fbar, ab);
          for (int i = 0; i < S::Q; ++i) nu(x, y, z, i) = fbar[i] + (has_gpre ? gpre(x, y, z, i) : 0.0);
          Dual fd[S::Q], o[S::Q];
          for (int i = 0; i < S::Q; ++i) fd[i] = Dual(f[i]);
          for (int a = 0; a < 3; ++a) {
            gbar(b, a) = 0;
            if (a >= Dim) continue;
            Dual Fd[3] = {Dual(F[0]), Dual(F[1]), Dual(F[2])};
            Fd[a].d = 1;
            brinkman_collide<S, Dual>(fd, Fd, Dual(al), rates, o);
            double s = gfobj(b, a);
            for (int i = 0; i < S::Q; ++i) s += mu[i] * o[i].d;
            gbar(b, a) = s;
          }
        });
    if (grad) {
      Kokkos::deep_copy(xb, 0.0);
      Kokkos::deep_copy(wb, 0.0);
    }
    for (int k = K - 1; k >= 0; --k) {
      // markers: dFbar = Fbar_m + w_m S^T gbar; ubar_m; rhobar_m; X and w adjoints
      Kokkos::parallel_for(
          "lattiflow::shape_adjoint_markers", Kokkos::RangePolicy<Exec>(0, M_), KOKKOS_LAMBDA(const int m) {
            const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
            int i0[3];
            for (int a = 0; a < 3; ++a) i0[a] = shape_i0(X[a]);
            const double w = wgt(m);
            double sg[3] = {0, 0, 0}, dFb[3] = {0, 0, 0}, ub[3] = {0, 0, 0};
            for (int s = 0; s < NS; ++s) {
              const int b = mcell(m, s);
              if (b < 0) continue;
              const double d = shape_weight<Dim>(X, i0, s);
              for (int a = 0; a < Dim; ++a) sg[a] += d * gbar(b, a);
            }
            double rb = 0, wsum = 0;
            for (int a = 0; a < Dim; ++a) {
              dFb[a] = fmbar(m, a) + w * sg[a];
              ub[a] = -2.0 * rm(m) * dFb[a];
              rb += 2.0 * (U[a] - um(k, m, a)) * dFb[a];
              wsum += df(k, m, a) * sg[a];
              ubm(m, a) = ub[a];
            }
            rbm(m) = (k == K - 1 ? 0.0 : rbm(m)) + rb;
            if (!grad) return;
            wb(m) += wsum;
            double gx[3] = {0, 0, 0};
            for (int s = 0; s < NS; ++s) {
              const int b = mcell(m, s);
              if (b < 0) continue;
              double g[3];
              shape_weight_grad<Dim>(X, i0, s, g);
              double t = 0;  // spreading: w dF . gbar; interpolation: ubar . (u0 + g / (2 rho))
              for (int a = 0; a < Dim; ++a)
                t += w * df(k, m, a) * gbar(b, a) + ub[a] * (u0(b, a) + 0.5 * G(k, b, a) / rho(b));
              for (int a = 0; a < Dim; ++a) gx[a] += g[a] * t;
            }
            for (int a = 0; a < Dim; ++a) xb(m, a) += gx[a];
          });
      // box cells: adjoints of u0, a = 1 / (2 rho) and g^k
      Kokkos::parallel_for(
          "lattiflow::shape_adjoint_cells", Kokkos::RangePolicy<Exec>(0, nb_), KOKKOS_LAMBDA(const int b) {
            double su[3] = {0, 0, 0};
            for (int e = bptr(b); e < bptr(b + 1); ++e) {
              const int m = bent(e) / NS, s = bent(e) % NS;
              const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
              int i0[3];
              for (int a = 0; a < 3; ++a) i0[a] = shape_i0(X[a]);
              const double d = shape_weight<Dim>(X, i0, s);
              for (int a = 0; a < Dim; ++a) su[a] += d * ubm(m, a);
            }
            double ab = 0;
            for (int a = 0; a < Dim; ++a) {
              ub0(b, a) = (k == K - 1 ? 0.0 : ub0(b, a)) + su[a];
              ab += su[a] * G(k, b, a);
              gbar(b, a) += 0.5 * su[a] / rho(b);
            }
            abar(b) = (k == K - 1 ? 0.0 : abar(b)) + ab;
          });
    }
    // rho_m = sum_x d rho(x): X adjoint; then the box cells' populations
    if (grad)
      Kokkos::parallel_for(
          "lattiflow::shape_adjoint_rho_m", Kokkos::RangePolicy<Exec>(0, M_), KOKKOS_LAMBDA(const int m) {
            const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
            int i0[3];
            for (int a = 0; a < 3; ++a) i0[a] = shape_i0(X[a]);
            double gx[3] = {0, 0, 0};
            for (int s = 0; s < NS; ++s) {
              const int b = mcell(m, s);
              if (b < 0) continue;
              double g[3];
              shape_weight_grad<Dim>(X, i0, s, g);
              for (int a = 0; a < Dim; ++a) gx[a] += g[a] * rho(b) * rbm(m);
            }
            for (int a = 0; a < Dim; ++a) xb(m, a) += gx[a];
          });
    Kokkos::parallel_for(
        "lattiflow::shape_adjoint_moments", Kokkos::RangePolicy<Exec>(0, nb_), KOKKOS_LAMBDA(const int b) {
          const int x = bcell(b, 0), y = bcell(b, 1), z = bcell(b, 2);
          double rb = 0;
          for (int e = bptr(b); e < bptr(b + 1); ++e) {
            const int m = bent(e) / NS, s = bent(e) % NS;
            const double X[3] = {pos(m, 0), pos(m, 1), pos(m, 2)};
            int i0[3];
            for (int a = 0; a < 3; ++a) i0[a] = shape_i0(X[a]);
            rb += shape_weight<Dim>(X, i0, s) * rbm(m);
          }
          const double r = rho(b);
          rb -= abar(b) / (2.0 * r * r);
          double uu = 0;
          for (int a = 0; a < Dim; ++a) uu += ub0(b, a) * u0(b, a);
          rb -= uu / r;  // u0 = (j + Fb/2) / rho
          for (int i = 0; i < S::Q; ++i)
            nu(x, y, z, i) += rb + (S::cx(i) * ub0(b, 0) + S::cy(i) * ub0(b, 1) +
                                    (Dim == 3 ? S::cz(i) * ub0(b, 2) : 0.0)) / r;
        });
  }

  void download_grad(const Grad& gr, const Seeds& sd, std::vector<double>& pos, std::vector<double>& w,
                     std::vector<double>& q) const {
    auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gr.xb);
    auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gr.wb);
    auto hq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gr.qb);
    auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sd.qobj);
    pos.assign(std::size_t(3) * M_, 0.0);
    w.assign(M_, 0.0);
    q.assign(L_, 0.0);
    for (int m = 0; m < M_; ++m) {
      for (int a = 0; a < Dim; ++a) pos[3 * m + a] = hx(m, a);
      w[m] = hw(m) + sd.wobj[m];
    }
    for (int l = 0; l < L_; ++l) q[l] = hq(l) + ho(l);
  }

 private:
  // host definition
  std::vector<double> hpos_, hw_, hlq_;
  std::vector<int> hlcell_, hldir_, hlrow_, hlwall_;
  double U_[3] = {0, 0, 0};
  bool dirty_ = true;
  std::vector<CellId> ids_;
  // device data
  int M_ = 0, nb_ = 0, L_ = 0, rows_ = 0;
  V2<int> mcell_, bcell_, lcell_;
  V1<int> bptr_, bent_;
  CellInt boxidx_, lrow_;
  V1<double> lqv_;
  Work<double> base_;
  V2<double> gbar_, ub0_, ubm_;  // scratch of ibm_reverse
  V1<double> abar_, rbm_;
};

}  // namespace lattiflow::detail
