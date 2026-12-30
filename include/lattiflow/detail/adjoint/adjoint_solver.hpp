// Discrete adjoint of the uniform solver (docs/algorithms/adjoint.md): the
// Brinkman design field, the steady adjoint and the linearized step. Owned by
// KokkosSolver (solver_impl.hpp), which hands in its state as an AdjointFlow.
//
//   set_brinkman()  alpha(x); run() then uses BrinkmanStep (adjoint_step.hpp)
//   objective()     J of the current state
//   adjoint()       steady adjoint lambda = P^T (C^T lambda + g_pre) + g_post by
//                   fixed-point iteration around the stored state (no history),
//                   projecting out the uniform mode when mass is conserved;
//                   then dJ/dalpha = g_alpha + (dC/dalpha)^T lambda
//   tangent_step()  J v, by running the forward step with Dual numbers
//   adjoint_step()  J^T w, the kernels of one adjoint step
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/adjoint/adjoint_step.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// What the adjoint needs from the solver. unsupported: the feature in use that
// the adjoint does not handle (empty: none).
template <class FView, class FlagView, class TableView>
struct AdjointFlow {
  FView f;  // current state f*
  FlagView flags;
  TableView table;  // BcEntry<Real> on the device
  typename TableView::host_mirror_type table_host;
  const std::vector<CellId>* ids;  // geometry, C order (empty: all fluid)
  Config cfg;
  double force[3];
  std::string unsupported;
};

template <class S, class Exec, class Real>
class AdjointEngine {
 public:
  using Mem = typename Exec::memory_space;
  using Layout = typename Exec::array_layout;
  using DeviceT = Kokkos::Device<Exec, Mem>;
  using DView = Kokkos::View<double****, Layout, DeviceT>;
  using AView = Kokkos::View<double***, Layout, DeviceT>;
  using XView = Kokkos::View<Dual****, Layout, DeviceT>;
  using XAView = Kokkos::View<Dual***, Layout, DeviceT>;
  using BView = Kokkos::View<double**, Kokkos::LayoutRight, DeviceT>;  // (256, 4)
  using TableD = Kokkos::View<BcEntry<double>*, DeviceT>;
  using TableX = Kokkos::View<BcEntry<Dual>*, DeviceT>;
  using Obj = ObjectiveViews<DeviceT>;
  using HostC = Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using HostP = Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using DevC = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;
  using DevP = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;

  bool active() const { return on_; }

  // ---- Brinkman field -----------------------------------------------------------
  template <class Flow>
  void set_brinkman(const Flow& fl, const std::vector<double>& alpha) {
    check(fl, "set_brinkman");
    const auto& c = fl.cfg;
    if (alpha.size() != std::size_t(c.nx) * c.ny * c.nz)
      throw std::invalid_argument("lattiflow::set_brinkman: got " + std::to_string(alpha.size()) +
                                  " values, expected nx*ny*nz");
    for (double a : alpha)
      if (!(a >= 0.0) || !std::isfinite(a))
        throw std::invalid_argument("lattiflow::set_brinkman: alpha must be finite and >= 0");
    // The outputs still need the field of the last step: do not write into it.
    if (state_alpha_.data() && alpha_.data() == state_alpha_.data()) alpha_ = AView();
    ensure_alpha(c);
    upload_cells(alpha, alpha_);
    on_ = true;
  }

  // The field set now is the one that goes with the stored populations.
  void mark_state() { state_alpha_ = on_ ? alpha_ : AView(); }
  const AView& state_alpha() const { return state_alpha_; }
  bool state_active() const { return state_alpha_.data() != nullptr; }
  std::vector<double> state_brinkman(const Config& c) const {
    std::vector<double> out(std::size_t(c.nx) * c.ny * c.nz, 0.0);
    if (state_active()) download_cells(state_alpha_, out);
    return out;
  }

  std::vector<double> brinkman(const Config& c) const {
    std::vector<double> out(std::size_t(c.nx) * c.ny * c.nz, 0.0);
    if (alpha_.data()) download_cells(alpha_, out);
    return out;
  }

  // ---- forward ------------------------------------------------------------------
  template <class Flow, class FView>
  void forward_step(const Flow& fl, const FView& in, const FView& out) const {
    using K = BrinkmanStep<S, Real, FView, FView, decltype(fl.flags), decltype(fl.table), AView>;
    K k{in, out, fl.flags, fl.table, alpha_, {fl.force[0], fl.force[1], fl.force[2]},
        rates(fl.cfg), StepPart::Step, fl.cfg.nx, fl.cfg.ny, fl.cfg.nz};
    Kokkos::parallel_for("lattiflow::brinkman_step", range(fl.cfg), k);
  }

  // velocity() in Brinkman cells: u = (j* - Fb/2) / (rho (1 - alpha/2)).
  template <class UView, class FlagView>
  void fix_velocity(const UView& u, const FlagView& flags, const Config& c) const {
    if (!state_active()) return;
    const AView a = state_alpha_;
    Kokkos::parallel_for(
        "lattiflow::brinkman_velocity",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          if (is_boundary(flags(x, y, z)) || a(x, y, z) == 0.0) return;
          const double s = 1.0 / (1.0 - 0.5 * a(x, y, z));
          for (int d = 0; d < S::dim; ++d) u(d, x, y, z) *= s;
        });
  }

  // ---- objective and steady adjoint ------------------------------------------------
  template <class Flow>
  double objective(const Flow& fl, const Objective& o) const {
    check(fl, "objective");
    ensure_alpha(fl.cfg);
    const Obj obj = upload_objective(fl, o);
    const DView fpre = pull(fl);
    return objective_value(fl, obj, fpre);
  }

  template <class Flow>
  AdjointResult adjoint(const Flow& fl, const Objective& o, const AdjointOptions& opt) {
    check(fl, "adjoint");
    if (opt.check_every < 1 || opt.max_steps < 0 || !(opt.tolerance > 0))
      throw std::invalid_argument("lattiflow::adjoint: need check_every >= 1, max_steps >= 0, "
                                  "tolerance > 0");
    const Config& c = fl.cfg;
    ensure_alpha(c);
    const Obj obj = upload_objective(fl, o);
    const DView fpre = pull(fl);
    const TableD td = table_double(fl);
    AdjointResult res;
    res.objective = objective_value(fl, obj, fpre);

    DView gpre = dview("gpre", c), gpost = dview("gpost", c), nu = dview("nu", c);
    DView lam = dview("lambda", c), lam2 = dview("lambda2", c);
    AView gdirect("lattiflow::adj_galpha0", c.nx, c.ny, c.nz), gadj("lattiflow::adj_galpha", c.nx, c.ny, c.nz);
    BView bgrad("lattiflow::adj_bgrad", kMaxBoundaryIds, 4);
    using Seed = ObjectiveSeed<S, DView, decltype(fl.f), decltype(fl.flags), TableD, AView, BView, Obj>;
    Kokkos::parallel_for("lattiflow::adjoint_seed", range(c),
                         Seed{fpre, gpre, gpost, fl.f, fl.flags, td, alpha_, gdirect, bgrad, obj,
                              {fl.force[0], fl.force[1], fl.force[2]}, 1.0 / c.tau, c.nx, c.ny,
                              c.nz});
    if (!obj.cell_terms()) gpre = DView();
    if (!obj.force_term()) gpost = DView();
    res.mass_mode = !has_pressure(fl);
    const double nq = double(fluid_cells(fl)) * S::Q;

    for (int step = 1; step <= opt.max_steps; ++step) {
      adjoint_collide(fl, fpre, lam, gpre, nu, AView());
      adjoint_stream(fl, td, nu, gpost, lam2, BView());
      res.steps = step;
      if (step % opt.check_every == 0 || step == opt.max_steps) {
        const double m_new = sum(fl, lam2) / nq, m_old = sum(fl, lam) / nq;
        const double d = res.mass_mode ? m_new - m_old : 0.0;
        const double sh = res.mass_mode ? m_new : 0.0;
        const double diff = max_diff(fl, lam2, lam, d), size = max_diff(fl, lam2, DView(), sh);
        if (res.mass_mode) shift(fl, lam2, -m_new);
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
    // gradient at the final lambda
    adjoint_collide(fl, fpre, lam, gpre, nu, gadj);
    adjoint_stream(fl, td, nu, gpost, lam2, bgrad);
    Kokkos::parallel_for(
        "lattiflow::adjoint_gradient", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) { gadj(x, y, z) += gdirect(x, y, z); });
    res.gradient.assign(std::size_t(c.nx) * c.ny * c.nz, 0.0);
    download_cells(gadj, res.gradient);
    res.boundary_gradient = download_b(bgrad);
    return res;
  }

  // ---- one linearized step ---------------------------------------------------------
  template <class Flow>
  std::vector<double> tangent(const Flow& fl, const std::vector<double>& v,
                              const std::vector<double>& dalpha,
                              const std::vector<double>& dboundary, const std::string& part) const {
    check(fl, "tangent_step");
    const Config& c = fl.cfg;
    ensure_alpha(c);
    const StepPart p = parse_part(part);
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    if (v.size() != n * S::Q)
      throw std::invalid_argument("lattiflow::tangent_step: v must have nx*ny*nz*q values");
    if (!dalpha.empty() && dalpha.size() != n)
      throw std::invalid_argument("lattiflow::tangent_step: dalpha must have nx*ny*nz values");
    if (!dboundary.empty() && dboundary.size() != std::size_t(kMaxBoundaryIds) * 4)
      throw std::invalid_argument("lattiflow::tangent_step: dboundary must have 256*4 values");

    // base point: f* (step, streaming) or the pre-collision f (collision)
    DView base = dview("tangent_base", c);
    if (p == StepPart::Collide)
      base = pull(fl);
    else
      copy_populations<Exec>(base, fl.f);
    const DView dv = upload_pops(v, c);
    XView in("lattiflow::tangent_in", c.nx, c.ny, c.nz, S::Q), out("lattiflow::tangent_out", c.nx, c.ny, c.nz, S::Q);
    Kokkos::parallel_for(
        "lattiflow::tangent_pack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          for (int i = 0; i < S::Q; ++i) in(x, y, z, i) = Dual(base(x, y, z, i), dv(x, y, z, i));
        });
    AView da("lattiflow::tangent_da", c.nx, c.ny, c.nz);
    if (!dalpha.empty()) upload_cells(dalpha, da);
    XAView ax("lattiflow::tangent_alpha", c.nx, c.ny, c.nz);
    const AView a = alpha_;
    Kokkos::parallel_for(
        "lattiflow::tangent_alpha", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) { ax(x, y, z) = Dual(a(x, y, z), da(x, y, z)); });
    const TableX tx = table_dual(fl, dboundary);
    using K = BrinkmanStep<S, Dual, XView, XView, decltype(fl.flags), TableX, XAView>;
    Kokkos::parallel_for("lattiflow::tangent_step", range(c),
                         K{in, out, fl.flags, tx, ax, {fl.force[0], fl.force[1], fl.force[2]},
                           rates(c), p, c.nx, c.ny, c.nz});
    DView res = dview("tangent_res", c);
    Kokkos::parallel_for(
        "lattiflow::tangent_unpack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          for (int i = 0; i < S::Q; ++i) res(x, y, z, i) = out(x, y, z, i).d;
        });
    return download_pops(res, c);
  }

  template <class Flow>
  AdjointStep adjoint_step(const Flow& fl, const std::vector<double>& w,
                           const std::string& part) const {
    check(fl, "adjoint_step");
    const Config& c = fl.cfg;
    ensure_alpha(c);
    const StepPart p = parse_part(part);
    if (w.size() != std::size_t(c.nx) * c.ny * c.nz * S::Q)
      throw std::invalid_argument("lattiflow::adjoint_step: w must have nx*ny*nz*q values");
    const DView lam = upload_pops(w, c);
    const TableD td = table_double(fl);
    AView ga("lattiflow::adjstep_galpha", c.nx, c.ny, c.nz);
    BView bg("lattiflow::adjstep_bgrad", kMaxBoundaryIds, 4);
    DView nu = dview("adjstep_nu", c), out = dview("adjstep_out", c);
    if (p == StepPart::Pull) {
      adjoint_stream(fl, td, lam, DView(), out, bg);
    } else {
      const DView fpre = pull(fl);
      adjoint_collide(fl, fpre, lam, DView(), nu, ga);
      if (p == StepPart::Step)
        adjoint_stream(fl, td, nu, DView(), out, bg);
      else
        out = nu;
    }
    AdjointStep r;
    r.populations = download_pops(out, c);
    r.brinkman.assign(std::size_t(c.nx) * c.ny * c.nz, 0.0);
    download_cells(ga, r.brinkman);
    r.boundary = download_b(bg);
    return r;
  }

  // helpers (public: CUDA extended lambdas cannot be in private member functions)
  template <class Flow>
  static void check(const Flow& fl, const char* what) {
    if (!fl.unsupported.empty())
      throw std::logic_error(std::string("lattiflow::") + what +
                             ": the adjoint does not support " + fl.unsupported);
  }

  static StepPart parse_part(const std::string& part) {
    if (part == "step") return StepPart::Step;
    if (part == "streaming") return StepPart::Pull;
    if (part == "collision") return StepPart::Collide;
    throw std::invalid_argument("lattiflow: part must be 'step', 'streaming' or 'collision' (got '" +
                                part + "')");
  }

  static Rates rates(const Config& c) {
    Rates r;
    r.wp = 1.0 / c.tau;
    r.trt = c.collision == Collision::TRT;
    r.wm = r.trt ? omega_minus(r.wp, bounded_lambda(c.trt_lambda, c.tau)) : r.wp;
    return r;
  }

  static auto range(const Config& c) {
    return Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, index_t(1LL * c.nx * c.ny * c.nz));
  }

  static DView dview(const char* label, const Config& c) {
    return DView(std::string("lattiflow::adj_") + label, c.nx, c.ny, c.nz, S::Q);
  }

  void ensure_alpha(const Config& c) const {
    if (!alpha_.data()) alpha_ = AView("lattiflow::brinkman", c.nx, c.ny, c.nz);
  }

  // the Brinkman field on the device (zero if never set), for unsteady_adjoint.hpp
  // and scalar_adjoint_solver.hpp
  const AView& alpha_view(const Config& c) const {
    ensure_alpha(c);
    return alpha_;
  }

  static void upload_cells(const std::vector<double>& h, const AView& d) {
    HostC hv(const_cast<double*>(h.data()), d.extent(0), d.extent(1), d.extent(2));
    auto tmp = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    copy_cells<Exec>(d, tmp);
    Kokkos::fence();
  }

  static void download_cells(const AView& d, std::vector<double>& h) {
    DevC tmp("lattiflow::adj_cells", d.extent(0), d.extent(1), d.extent(2));
    copy_cells<Exec>(tmp, d);
    Kokkos::fence();
    Kokkos::deep_copy(HostC(h.data(), d.extent(0), d.extent(1), d.extent(2)), tmp);
  }

  static DView upload_pops(const std::vector<double>& h, const Config& c) {
    HostP hv(const_cast<double*>(h.data()), c.nx, c.ny, c.nz, S::Q);
    auto tmp = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    DView d = dview("pops", c);
    copy_populations<Exec>(d, tmp);
    Kokkos::fence();
    return d;
  }

  static std::vector<double> download_pops(const DView& d, const Config& c) {
    std::vector<double> h(std::size_t(c.nx) * c.ny * c.nz * S::Q);
    DevP tmp("lattiflow::adj_pops", c.nx, c.ny, c.nz, S::Q);
    copy_populations<Exec>(tmp, d);
    Kokkos::fence();
    Kokkos::deep_copy(HostP(h.data(), c.nx, c.ny, c.nz, S::Q), tmp);
    return h;
  }

  static std::vector<double> download_b(const BView& b) {
    std::vector<double> h(std::size_t(kMaxBoundaryIds) * 4);
    Kokkos::deep_copy(Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h.data(), kMaxBoundaryIds, 4),
                      b);
    return h;
  }

  template <class Flow>
  static TableD table_double(const Flow& fl) {
    TableD t("lattiflow::adj_table", kMaxBoundaryIds);
    auto h = Kokkos::create_mirror_view(t);
    for (int k = 0; k < kMaxBoundaryIds; ++k) {
      const auto& e = fl.table_host(k);
      h(k).type = e.type;
      h(k).ux = double(e.ux);
      h(k).uy = double(e.uy);
      h(k).uz = double(e.uz);
      h(k).rho = double(e.rho);
      h(k).local_rho = e.local_rho;  // moving wall: local density (boundary.hpp)
    }
    Kokkos::deep_copy(t, h);
    return t;
  }

  template <class Flow>
  static TableX table_dual(const Flow& fl, const std::vector<double>& db) {
    TableX t("lattiflow::adj_table_dual", kMaxBoundaryIds);
    auto h = Kokkos::create_mirror_view(t);
    for (int k = 0; k < kMaxBoundaryIds; ++k) {
      const auto& e = fl.table_host(k);
      const auto d = [&](int a) { return db.empty() ? 0.0 : db[std::size_t(k) * 4 + a]; };
      h(k).type = e.type;
      h(k).ux = Dual(double(e.ux), d(0));
      h(k).uy = Dual(double(e.uy), d(1));
      h(k).uz = Dual(double(e.uz), S::dim == 3 ? d(2) : 0.0);
      h(k).rho = Dual(double(e.rho), d(3));
      h(k).local_rho = e.local_rho;  // moving wall: local density (boundary.hpp)
    }
    Kokkos::deep_copy(t, h);
    return t;
  }

  template <class Flow>
  DView pull(const Flow& fl) const {
    const Config& c = fl.cfg;
    DView fpre = dview("fpre", c);
    const TableD td = table_double(fl);
    using K = BrinkmanStep<S, double, decltype(fl.f), DView, decltype(fl.flags), TableD, AView>;
    Kokkos::parallel_for("lattiflow::adjoint_pull", range(c),
                         K{fl.f, fpre, fl.flags, td, alpha_, {fl.force[0], fl.force[1], fl.force[2]},
                           rates(c), StepPart::Pull, c.nx, c.ny, c.nz});
    return fpre;
  }

  template <class Flow>
  void adjoint_collide(const Flow& fl, const DView& fpre, const DView& lam, const DView& gpre,
                       const DView& nu, const AView& galpha) const {
    const Config& c = fl.cfg;
    using K = AdjointCollide<S, DView, decltype(fl.flags), AView>;
    Kokkos::parallel_for("lattiflow::adjoint_collide", range(c),
                         K{fpre, lam, gpre, nu, alpha_, galpha, fl.flags,
                           {fl.force[0], fl.force[1], fl.force[2]}, rates(c), c.nx, c.ny, c.nz});
  }

  template <class Flow>
  void adjoint_stream(const Flow& fl, const TableD& td, const DView& nu, const DView& gpost,
                      const DView& out, const BView& bgrad) const {
    const Config& c = fl.cfg;
    using K = AdjointStream<S, DView, decltype(fl.f), decltype(fl.flags), TableD, BView>;
    Kokkos::parallel_for("lattiflow::adjoint_stream", range(c),
                         K{nu, gpost, out, fl.f, fl.flags, td, bgrad, c.nx, c.ny, c.nz});
  }

  template <class Flow>
  Obj upload_objective(const Flow& fl, const Objective& o) const {
    const Config& c = fl.cfg;
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    Obj obj;
    const auto up3 = [&](const std::vector<double>& h, const char* name) {
      typename Obj::S3 d;
      if (h.empty()) return d;
      if (h.size() != n)
        throw std::invalid_argument(std::string("lattiflow::Objective: ") + name +
                                    " must have nx*ny*nz values");
      d = typename Obj::S3(std::string("lattiflow::obj_") + name, c.nx, c.ny, c.nz);
      Kokkos::deep_copy(d, HostC(const_cast<double*>(h.data()), c.nx, c.ny, c.nz));
      return d;
    };
    const auto up4 = [&](const std::vector<double>& h, const char* name) {
      typename Obj::S4 d;
      if (h.empty()) return d;
      if (h.size() != n * S::dim)
        throw std::invalid_argument(std::string("lattiflow::Objective: ") + name +
                                    " must have dim*nx*ny*nz values");
      d = typename Obj::S4(std::string("lattiflow::obj_") + name, S::dim, c.nx, c.ny, c.nz);
      Kokkos::deep_copy(d, HostP(const_cast<double*>(h.data()), S::dim, c.nx, c.ny, c.nz));
      return d;
    };
    obj.a = up3(o.density_weight, "density_weight");
    obj.c = up3(o.velocity_weight, "velocity_weight");
    obj.b = up4(o.momentum_weight, "momentum_weight");
    obj.ut = up4(o.velocity_target, "velocity_target");
    if (obj.ut.data() && !obj.c.data())
      throw std::invalid_argument("lattiflow::Objective: velocity_target needs velocity_weight");
    obj.d = o.dissipation;
    obj.force_id = o.force_id;
    if (o.force_id != 0 && (o.force_id >= kFirstPorousId))
      throw std::invalid_argument("lattiflow::Objective: force_id must be a boundary id (1..127)");
    for (int a = 0; a < 3; ++a) obj.force_dir[a] = a < S::dim ? o.force_direction[a] : 0.0;
    return obj;
  }

  template <class Flow>
  double objective_value(const Flow& fl, const Obj& obj, const DView& fpre) const {
    const Config& c = fl.cfg;
    const TableD td = table_double(fl);
    using K = ObjectiveSum<S, DView, decltype(fl.f), decltype(fl.flags), TableD, AView, Obj>;
    double J = 0;
    Kokkos::parallel_reduce("lattiflow::objective", range(c),
                            K{fpre, fl.f, fl.flags, td, alpha_, obj,
                              {fl.force[0], fl.force[1], fl.force[2]}, 1.0 / c.tau, c.nx, c.ny,
                              c.nz},
                            J);
    return J;
  }

  // Mass is conserved (the adjoint has a uniform mode) unless a pressure
  // boundary is part of the geometry.
  template <class Flow>
  static bool has_pressure(const Flow& fl) {
    bool used[kMaxBoundaryIds] = {};
    for (CellId id : *fl.ids) used[id] = true;
    for (int k = 1; k < kFirstPorousId; ++k)
      if (used[k] && fl.table_host(k).type == kBcPressure) return true;
    return false;
  }

  template <class Flow>
  static long long fluid_cells(const Flow& fl) {
    const long long n = 1LL * fl.cfg.nx * fl.cfg.ny * fl.cfg.nz;
    if (fl.ids->empty()) return n;
    long long k = 0;
    for (CellId id : *fl.ids) k += is_boundary(id) ? 0 : 1;
    return k;
  }

  template <class Flow>
  static double sum(const Flow& fl, const DView& v) {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    double s = 0;
    Kokkos::parallel_reduce(
        "lattiflow::adjoint_sum", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z, double& acc) {
          if (is_boundary(flags(x, y, z))) return;
          for (int i = 0; i < S::Q; ++i) acc += v(x, y, z, i);
        },
        s);
    return s;
  }

  // max over fluid populations of |a - b - d| (b empty: |a - d|)
  template <class Flow>
  static double max_diff(const Flow& fl, const DView& a, const DView& b, double d) {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    const bool hb = b.data() != nullptr;
    double m = 0;
    Kokkos::parallel_reduce(
        "lattiflow::adjoint_max", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z, double& acc) {
          if (is_boundary(flags(x, y, z))) return;
          for (int i = 0; i < S::Q; ++i) {
            const double e = Kokkos::fabs(a(x, y, z, i) - (hb ? b(x, y, z, i) : 0.0) - d);
            if (!(e <= acc)) acc = e == e ? e : HUGE_VAL;  // NaN: no convergence
          }
        },
        Kokkos::Max<double>(m));
    return m;
  }

  template <class Flow>
  static void shift(const Flow& fl, const DView& v, double d) {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    Kokkos::parallel_for(
        "lattiflow::adjoint_shift", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          if (is_boundary(flags(x, y, z))) return;
          for (int i = 0; i < S::Q; ++i) v(x, y, z, i) += d;
        });
  }


 private:
  mutable AView alpha_;  // allocated on first use (zero: plain fluid)
  AView state_alpha_;    // that of the last step (or initial state), empty: none
  bool on_ = false;
};

}  // namespace lattiflow::detail
