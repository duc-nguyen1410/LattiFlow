// Unsteady discrete adjoint (docs/algorithms/adjoint.md, docs/adjoint-guide.md
// §13). From the current state f*_0 the forward map
//
//   f*_{n+1} = Phi(f*_n) = C(P(f*_n), alpha)        (BrinkmanStep, in double)
//
// runs N steps, and the objective collects
//
//   J = s sum_{n=n0}^{N} j(f*_n) + j_T(f*_N) + <w_T, f*_N>,
//
// j(f*) the objective of a state as in the steady adjoint (its per-cell terms
// at the pre-collision P(f*), the force term at f*). The adjoint
// lambda_n = dJ/df*_n runs backwards with the kernels of the steady adjoint
// and the seeds g_pre,n = dj_n/df_pre, g_post,n = dj_n/df* of each step:
//
//   lambda_{N+1} = 0,   nu_n = C^T lambda_{n+1} + g_pre,n,   lambda_n = P^T nu_n + g_post,n
//
//   dJ/dalpha = sum_n [ dj_n/dalpha + C_alpha^T lambda_{n+1} ]
//   dJ/dp     = sum_n [ dj_n/dp (force term) + P_p^T nu_n ]
//
// Visiting step n needs f*_n, and the visits come in the order N, ..., 0. With
// K stored states, binomial checkpointing (revolve: Griewank 1992, Griewank &
// Walther 2000) recomputes the others with the least number of forward steps:
// t (N + 1) - C(K + t, t - 1), t the smallest integer with C(K + t, t) >= N + 1.
//
//   run()      J, dJ/dalpha, dJ/dp, dJ/df*_0 (a vector-Jacobian product of the
//              N-step map when only w_T is given)
//   tangent()  the N-step tangent, BrinkmanStep run N times with Dual numbers
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "lattiflow/detail/adjoint/adjoint_solver.hpp"
#include "lattiflow/detail/adjoint/adjoint_step.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// Binomial checkpointing. A segment holds l states x_a .. x_{a+l-1} still to
// visit, x_a in a stored slot, and c >= 1 free slots. The first forward run
// goes j steps to x_{a+j}, stores it, and the segment splits into
// (a + j .. a + l - 1, c - 1 free) and (a .. a + j - 1, c free). With s = c + 1
// and beta(s, t) = C(s + t, s), t the smallest integer with beta(s, t) >= l,
// every j with beta(s, t - 2) <= j <= beta(s, t - 1) and
// l - j <= beta(s - 1, t) is optimal (checked against dynamic programming for
// l <= 300, c <= 10: docs/adjoint/revolve_check.py); take the smallest.
inline long long revolve_split(long long l, int c) {
  const long long s = c + 1;
  long long t = 0, b = 1, b1 = 0, b2 = 0;  // beta(s, t), beta(s, t - 1), beta(s, t - 2)
  while (b < l) {
    b2 = b1;
    b1 = b;
    ++t;
    b = b * (s + t) / t;
  }
  const long long right = b * s / (s + t);  // beta(s - 1, t)
  return std::max({1LL, b2, l - right});
}

template <class S, class Exec, class Real>
class UnsteadyAdjoint {
 public:
  using Eng = AdjointEngine<S, Exec, Real>;
  using DView = typename Eng::DView;
  using AView = typename Eng::AView;
  using BView = typename Eng::BView;
  using XView = typename Eng::XView;
  using XAView = typename Eng::XAView;
  using TableD = typename Eng::TableD;
  using TableX = typename Eng::TableX;
  using Obj = typename Eng::Obj;

  template <class Flow>
  static UnsteadyResult run(const Eng& eng, const Flow& fl, const Objective& o,
                            const UnsteadyOptions& opt) {
    Eng::check(fl, "unsteady_adjoint");
    const Config& c = fl.cfg;
    const int N = opt.steps;
    const std::size_t ncell = std::size_t(c.nx) * c.ny * c.nz;
    if (N < 0 || opt.average_from < 0 || opt.average_from > N || opt.checkpoints < 1)
      throw std::invalid_argument("lattiflow::unsteady_adjoint: need steps >= 0, "
                                  "0 <= average_from <= steps and checkpoints >= 1");
    if (!opt.final_adjoint.empty() && opt.final_adjoint.size() != ncell * S::Q)
      throw std::invalid_argument("lattiflow::unsteady_adjoint: final_adjoint must have nx*ny*nz*q values");
    using FlowD = AdjointFlow<DView, std::decay_t<decltype(fl.flags)>, std::decay_t<decltype(fl.table)>>;
    const auto flow_at = [&](const DView& x) {
      return FlowD{x, fl.flags, fl.table, fl.table_host, fl.ids, c,
                   {fl.force[0], fl.force[1], fl.force[2]}, fl.unsupported};
    };
    const AView alpha = eng.alpha_view(c);
    const TableD td = Eng::table_double(fl);
    const Rates rt = Eng::rates(c);
    const double omega = 1.0 / c.tau;

    // the running objective scaled by s, the final one, the final cotangent
    const bool run_on = !empty(o), fin_on = !empty(opt.final_objective);
    const double s = opt.average ? 1.0 / double(N - opt.average_from + 1) : 1.0;
    const Obj o_run = run_on ? eng.upload_objective(fl, scaled(o, s)) : Obj();
    const Obj o_fin = fin_on ? eng.upload_objective(fl, opt.final_objective) : Obj();
    const DView w_fin = opt.final_adjoint.empty() ? DView() : Eng::upload_pops(opt.final_adjoint, c);

    UnsteadyResult res;
    DView w1 = Eng::dview("unsteady_w1", c), w2 = Eng::dview("unsteady_w2", c);
    DView fpre = Eng::dview("unsteady_fpre", c);
    std::vector<DView> slots(1, Eng::dview("unsteady_slot", c));
    copy_populations<Exec>(slots[0], fl.f);

    // n steps from src; the last one writes to dst if given (else w1 or w2)
    const auto advance = [&](const DView& src, int n, const DView& dst) {
      DView cur = src;
      for (int i = 0; i < n; ++i) {
        const DView out = (i == n - 1 && dst.data()) ? dst : (cur.data() == w1.data() ? w2 : w1);
        step(fl, alpha, td, rt, cur, out, StepPart::Step);
        cur = out;
      }
      res.forward_steps += n;
      return cur;
    };
    // j_n of state x (k = n), at fpre = P(x)
    const auto sample = [&](int k, const DView& x) {
      step(fl, alpha, td, rt, x, fpre, StepPart::Pull);
      double J = 0;
      if (run_on && k >= opt.average_from) J += objective_value(fl, td, alpha, o_run, fpre, x, omega);
      if (k == N && fin_on) J += objective_value(fl, td, alpha, o_fin, fpre, x, omega);
      if (k == N && w_fin.data()) J += fluid_dot(fl, w_fin, x);
      return J;
    };

    if (!opt.gradient) {  // J only: one forward run
      DView x = slots[0];
      for (int k = 0; k <= N; ++k) {
        res.objective += sample(k, x);
        if (k < N) x = advance(x, 1, DView());
      }
      res.checkpoints = 1;
      return res;
    }

    DView lam = Eng::dview("unsteady_lambda", c), lam2 = Eng::dview("unsteady_lambda2", c);
    DView nu = Eng::dview("unsteady_nu", c), gpre = Eng::dview("unsteady_gpre", c),
          gpost = Eng::dview("unsteady_gpost", c), gpre2, gpost2;
    AView galpha("lattiflow::unsteady_galpha", c.nx, c.ny, c.nz),
        gtmp("lattiflow::unsteady_galpha_step", c.nx, c.ny, c.nz);
    BView bgrad("lattiflow::unsteady_bgrad", kMaxBoundaryIds, 4);

    // the adjoint step n at its state x: lambda_{n+1} (lam) -> lambda_n (lam)
    const auto visit = [&](int k, const DView& x) {
      res.objective += sample(k, x);  // also fpre = P(x)
      const FlowD fx = flow_at(x);
      bool seeded = false;
      const auto seed = [&](const Obj& ob, const DView& gp, const DView& gq) {
        using Seed = ObjectiveSeed<S, DView, DView, decltype(fl.flags), TableD, AView, BView, Obj>;
        Kokkos::parallel_for("lattiflow::unsteady_seed", Eng::range(c),
                             Seed{fpre, gp, gq, x, fl.flags, td, alpha, gtmp, bgrad, ob,
                                  {fl.force[0], fl.force[1], fl.force[2]}, omega, c.nx, c.ny, c.nz});
        add_cells(c, galpha, gtmp);
      };
      if (run_on && k >= opt.average_from) {
        seed(o_run, gpre, gpost);
        seeded = true;
      }
      if (k == N && fin_on) {
        if (!seeded) {
          seed(o_fin, gpre, gpost);
        } else {
          if (!gpre2.data()) gpre2 = Eng::dview("unsteady_gpre2", c), gpost2 = Eng::dview("unsteady_gpost2", c);
          seed(o_fin, gpre2, gpost2);
          add_pops(c, gpre, gpre2);
          add_pops(c, gpost, gpost2);
        }
        seeded = true;
      }
      if (k == N && w_fin.data()) {
        if (!seeded) {
          Kokkos::deep_copy(gpre, 0.0);
          Kokkos::deep_copy(gpost, 0.0);
        }
        add_pops(c, gpost, w_fin);
        seeded = true;
      }
      eng.adjoint_collide(fx, fpre, lam, seeded ? gpre : DView(), nu, gtmp);
      add_cells(c, galpha, gtmp);
      eng.adjoint_stream(fx, td, nu, seeded ? gpost : DView(), lam2, bgrad);
      std::swap(lam, lam2);
    };

    // revolve: segments (a, b, slot) of states x_a .. x_{b-1} to visit, x_a in slots[slot]
    struct Segment {
      int a, b, slot;
    };
    const int K = opt.checkpoints;
    std::vector<Segment> todo{{0, N + 1, 0}};
    while (!todo.empty()) {
      const Segment g = todo.back();
      todo.pop_back();
      const int l = g.b - g.a, free = K - 1 - g.slot;
      if (l > 1 && free == 0) {  // no slot left: from x_a for every state
        for (int k = g.b - 1; k > g.a; --k) visit(k, advance(slots[g.slot], k - g.a, DView()));
      } else if (l > 1) {
        const int j = int(revolve_split(l, free));
        if (int(slots.size()) == g.slot + 1) slots.push_back(Eng::dview("unsteady_slot", c));
        advance(slots[g.slot], j, slots[g.slot + 1]);
        todo.push_back({g.a, g.a + j, g.slot});
        todo.push_back({g.a + j, g.b, g.slot + 1});
        continue;
      }
      visit(g.a, slots[g.slot]);
    }

    res.checkpoints = int(slots.size());
    res.gradient.assign(ncell, 0.0);
    Eng::download_cells(galpha, res.gradient);
    res.boundary_gradient = Eng::download_b(bgrad);
    res.initial = Eng::download_pops(lam, c);
    return res;
  }

  template <class Flow>
  static std::vector<double> tangent(const Eng& eng, const Flow& fl, const std::vector<double>& v,
                                     int steps, const std::vector<double>& dalpha,
                                     const std::vector<double>& dboundary) {
    Eng::check(fl, "tangent_steps");
    const Config& c = fl.cfg;
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    if (steps < 0) throw std::invalid_argument("lattiflow::tangent_steps: steps must be >= 0");
    if (v.size() != n * S::Q)
      throw std::invalid_argument("lattiflow::tangent_steps: v must have nx*ny*nz*q values");
    if (!dalpha.empty() && dalpha.size() != n)
      throw std::invalid_argument("lattiflow::tangent_steps: dalpha must have nx*ny*nz values");
    if (!dboundary.empty() && dboundary.size() != std::size_t(kMaxBoundaryIds) * 4)
      throw std::invalid_argument("lattiflow::tangent_steps: dboundary must have 256*4 values");
    const AView a = eng.alpha_view(c);
    const DView dv = Eng::upload_pops(v, c);
    DView base = Eng::dview("tangents_base", c);
    copy_populations<Exec>(base, fl.f);
    XView x("lattiflow::tangents_x", c.nx, c.ny, c.nz, S::Q), y("lattiflow::tangents_y", c.nx, c.ny, c.nz, S::Q);
    const auto flags = fl.flags;
    Kokkos::parallel_for(
        "lattiflow::tangents_pack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) {
          const bool b = is_boundary(flags(i, j, k));
          for (int q = 0; q < S::Q; ++q) x(i, j, k, q) = Dual(base(i, j, k, q), b ? 0.0 : dv(i, j, k, q));
        });
    Kokkos::deep_copy(y, x);
    AView da("lattiflow::tangents_da", c.nx, c.ny, c.nz);
    if (!dalpha.empty()) Eng::upload_cells(dalpha, da);
    XAView ax("lattiflow::tangents_alpha", c.nx, c.ny, c.nz);
    Kokkos::parallel_for(
        "lattiflow::tangents_alpha", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) { ax(i, j, k) = Dual(a(i, j, k), da(i, j, k)); });
    const TableX tx = Eng::table_dual(fl, dboundary);
    using K = BrinkmanStep<S, Dual, XView, XView, decltype(fl.flags), TableX, XAView>;
    for (int s = 0; s < steps; ++s) {
      Kokkos::parallel_for("lattiflow::tangent_steps", Eng::range(c),
                           K{x, y, fl.flags, tx, ax, {fl.force[0], fl.force[1], fl.force[2]},
                             Eng::rates(c), StepPart::Step, c.nx, c.ny, c.nz});
      std::swap(x, y);
    }
    DView res = Eng::dview("tangents_res", c);
    Kokkos::parallel_for(
        "lattiflow::tangents_unpack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) {
          const bool b = is_boundary(flags(i, j, k));
          for (int q = 0; q < S::Q; ++q) res(i, j, k, q) = b ? 0.0 : x(i, j, k, q).d;
        });
    return Eng::download_pops(res, c);
  }

  // helpers (public: CUDA extended lambdas cannot be in private member functions)
  static bool empty(const Objective& o) {
    return o.density_weight.empty() && o.momentum_weight.empty() && o.velocity_weight.empty() &&
           o.dissipation == 0.0 && o.force_id == 0;
  }

  // s J: every term of J is linear in its weights (c also multiplies |u - u_t|^2)
  static Objective scaled(Objective o, double s) {
    for (auto* v : {&o.density_weight, &o.momentum_weight, &o.velocity_weight})
      for (double& x : *v) x *= s;
    o.dissipation *= s;
    for (double& x : o.force_direction) x *= s;
    return o;
  }

  // one forward step in double (part Step), or the pull P alone (part Pull)
  template <class Flow>
  static void step(const Flow& fl, const AView& alpha, const TableD& td, const Rates& rt,
                   const DView& in, const DView& out, StepPart part) {
    const Config& c = fl.cfg;
    using K = BrinkmanStep<S, double, DView, DView, decltype(fl.flags), TableD, AView>;
    Kokkos::parallel_for("lattiflow::unsteady_step", Eng::range(c),
                         K{in, out, fl.flags, td, alpha, {fl.force[0], fl.force[1], fl.force[2]}, rt,
                           part, c.nx, c.ny, c.nz});
  }

  template <class Flow>
  static double objective_value(const Flow& fl, const TableD& td, const AView& alpha, const Obj& ob,
                                const DView& fpre, const DView& x, double omega) {
    const Config& c = fl.cfg;
    using K = ObjectiveSum<S, DView, DView, decltype(fl.flags), TableD, AView, Obj>;
    double J = 0;
    Kokkos::parallel_reduce("lattiflow::unsteady_objective", Eng::range(c),
                            K{fpre, x, fl.flags, td, alpha, ob, {fl.force[0], fl.force[1], fl.force[2]},
                              omega, c.nx, c.ny, c.nz},
                            J);
    return J;
  }

  // <w, x> over the fluid populations
  template <class Flow>
  static double fluid_dot(const Flow& fl, const DView& w, const DView& x) {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    double s = 0;
    Kokkos::parallel_reduce(
        "lattiflow::unsteady_dot", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k, double& acc) {
          if (is_boundary(flags(i, j, k))) return;
          for (int q = 0; q < S::Q; ++q) acc += w(i, j, k, q) * x(i, j, k, q);
        },
        s);
    return s;
  }

  static void add_cells(const Config& c, const AView& a, const AView& b) {
    Kokkos::parallel_for(
        "lattiflow::unsteady_add_cells", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) { a(i, j, k) += b(i, j, k); });
  }

  static void add_pops(const Config& c, const DView& a, const DView& b) {
    Kokkos::parallel_for(
        "lattiflow::unsteady_add_pops", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) {
          for (int q = 0; q < S::Q; ++q) a(i, j, k, q) += b(i, j, k, q);
        });
  }
};

}  // namespace lattiflow::detail
