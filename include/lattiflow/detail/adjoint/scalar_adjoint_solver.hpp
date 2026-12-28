// Discrete adjoint of the uniform solver with scalars and buoyancy
// (docs/algorithms/adjoint.md "Scalars and buoyancy"): the per-cell diffusivity
// design field, the coupled forward step, objective, steady adjoint and the
// linearized step. Owned by KokkosSolver next to AdjointEngine, whose Brinkman
// field and flow kernels it reuses; used whenever the solver has scalars.
//
//   set_diffusivity()  D_s(x) per cell; run() then uses CoupledStep
//   objective()        J of the current state (flow terms + scalar terms)
//   adjoint()          steady adjoint of the coupled state (f*, h*_s):
//                      dJ/dalpha, dJ/dD_s, dJ/d(boundary values incl. scalar values)
//   tangent()          J v of one step (Dual numbers), adjoint_step(): J^T w
// Populations as vectors: the flow's (nx, ny, nz, q), then each scalar's
// (nx, ny, nz, qs), concatenated.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/adjoint/adjoint_solver.hpp"
#include "lattiflow/detail/adjoint/scalar_adjoint.hpp"

namespace lattiflow::detail {

// What the scalar adjoint needs from the solver besides AdjointFlow.
template <class FView, class CView>
struct ScalarFlow {
  int n = 0;  // number of scalars
  FView h[kMaxScalars], h_next[kMaxScalars];  // state h*_s and the step's output buffer
  CView c[kMaxScalars];                       // per-cell C kept for the force and outputs
  double diffusivity[kMaxScalars] = {};       // uniform value (no per-cell field)
  ScalarForce buoy;
};

// Objective terms that need scalars (the solver rejects them without scalars).
inline bool has_scalar_terms(const Objective& o) {
  return !o.scalar_weight.empty() || !o.scalar_flux_weight.empty() || o.scalar_flux_id != 0;
}

template <class S, class SS, class Exec, class Real>
class ScalarAdjointEngine {
 public:
  using Base = AdjointEngine<S, Exec, Real>;
  using DeviceT = typename Base::DeviceT;
  using Mem = typename Base::Mem;
  using DView = typename Base::DView;
  using AView = typename Base::AView;
  using XView = typename Base::XView;
  using XAView = typename Base::XAView;
  using BView = typename Base::BView;
  using Obj = typename Base::Obj;
  using HostP = typename Base::HostP;
  using DevP = typename Base::DevP;
  using HostC = typename Base::HostC;
  using SObj = ScalarObjectiveViews<DeviceT>;
  using TableD = Kokkos::View<BcEntry<double>*, DeviceT>;
  using TableX = Kokkos::View<BcEntry<Dual>*, DeviceT>;
  using HArr = std::array<DView, kMaxScalars>;
  using CArr = std::array<AView, kMaxScalars>;

  bool active() const { return on_; }

  // ---- per-cell diffusivity -------------------------------------------------------
  bool has_field(int s) const { return field_[s]; }
  void clear_field(int s) { field_[s] = false; }  // back to the uniform value (sync)
  template <class Flow, class SFlow>
  void set_diffusivity(const Flow& fl, const SFlow& sf, int s, const std::vector<double>& d) {
    Base::check(fl, "set_diffusivity_field");
    const Config& c = fl.cfg;
    if (s < 0 || s >= sf.n)
      throw std::out_of_range("lattiflow::set_diffusivity_field: no scalar " + std::to_string(s));
    if (d.size() != std::size_t(c.nx) * c.ny * c.nz)
      throw std::invalid_argument("lattiflow::set_diffusivity_field: got " + std::to_string(d.size()) +
                                  " values, expected nx*ny*nz");
    for (double v : d)
      if (!(v > 0.0) || !std::isfinite(v))
        throw std::invalid_argument("lattiflow::set_diffusivity_field: values must be finite and > 0");
    sync(c, sf);
    Base::upload_cells(d, diff_[s]);
    field_[s] = true;
    on_ = true;
  }

  template <class SFlow>
  std::vector<double> diffusivity(const Config& c, const SFlow& sf, int s) const {
    if (s < 0 || s >= sf.n)
      throw std::out_of_range("lattiflow::diffusivity_field: no scalar " + std::to_string(s));
    sync(c, sf);
    std::vector<double> out(std::size_t(c.nx) * c.ny * c.nz);
    Base::download_cells(diff_[s], out);
    return out;
  }

  // Allocate the diffusivity views; scalars without a field get their uniform value.
  template <class SFlow>
  void sync(const Config& c, const SFlow& sf) const {
    for (int s = 0; s < sf.n; ++s) {
      if (!diff_[s].data()) diff_[s] = AView("lattiflow::diffusivity", c.nx, c.ny, c.nz);
      if (!field_[s]) Kokkos::deep_copy(diff_[s], sf.diffusivity[s]);
    }
  }

  // ---- forward --------------------------------------------------------------------
  template <class Flow, class SFlow, class FView>
  void forward_step(const Flow& fl, const SFlow& sf, const Base& adj, const FView& in,
                    const FView& out) const {
    using CV = std::remove_const_t<std::remove_reference_t<decltype(sf.c[0])>>;
    using K = CoupledStep<S, SS, Real, FView, FView, FView, FView, decltype(fl.flags), decltype(fl.table),
                          AView, AView, CV>;
    K k;
    k.f_in = in;
    k.f_out = out;
    for (int s = 0; s < sf.n; ++s) {
      k.h_in[s] = sf.h[s];
      k.h_out[s] = sf.h_next[s];
      k.diff[s] = diff_[s];
      k.c_out[s] = sf.c[s];
    }
    setup(k, fl, sf, adj, StepPart::Step);
    k.table = fl.table;
    Kokkos::parallel_for("lattiflow::coupled_step", Base::range(fl.cfg), k);
  }

  // ---- objective and steady adjoint --------------------------------------------------
  template <class Flow, class SFlow>
  double objective(const Flow& fl, const SFlow& sf, const Base& adj, const Objective& o) const {
    Base::check(fl, "objective");
    sync(fl.cfg, sf);
    const Obj obj = adj.upload_objective(fl, o);
    const SObj sobj = upload_scalar_objective(fl, sf, o);
    const TableD td = table_full<double>(fl, {}, {});
    DView fpre;
    HArr hpre, hst;
    CArr cst;
    pull(fl, sf, adj, td, fpre, hpre);
    state(fl, sf, cst, hst, sobj.flux_id != 0);
    return objective_value(fl, sf, adj, td, obj, sobj, fpre, hpre, hst, cst);
  }

  template <class Flow, class SFlow>
  AdjointResult adjoint(const Flow& fl, const SFlow& sf, const Base& adj, const Objective& o,
                        const AdjointOptions& opt) const {
    Base::check(fl, "adjoint");
    if (opt.check_every < 1 || opt.max_steps < 0 || !(opt.tolerance > 0))
      throw std::invalid_argument("lattiflow::adjoint: need check_every >= 1, max_steps >= 0, "
                                  "tolerance > 0");
    const Config& c = fl.cfg;
    const int ns = sf.n;
    sync(c, sf);
    const Obj obj = adj.upload_objective(fl, o);
    const SObj sobj = upload_scalar_objective(fl, sf, o);
    const TableD td = table_full<double>(fl, {}, {});
    DView fpre;
    HArr hpre, hst;
    CArr cst;
    pull(fl, sf, adj, td, fpre, hpre);
    state(fl, sf, cst, hst, sobj.flux_id != 0);
    AdjointResult res;
    res.objective = objective_value(fl, sf, adj, td, obj, sobj, fpre, hpre, hst, cst);

    // seeds: the force term (ObjectiveSeed), then the per-cell and scalar terms
    const AView alpha = adj.alpha_view(c);
    DView gpre = Base::dview("gpre", c), gpost = Base::dview("gpost", c), nu = Base::dview("nu", c);
    DView lam = Base::dview("lambda", c), lam2 = Base::dview("lambda2", c);
    AView gdirect("lattiflow::sadj_galpha0", c.nx, c.ny, c.nz), gadj("lattiflow::sadj_galpha", c.nx, c.ny, c.nz);
    BView bgrad("lattiflow::sadj_bgrad", kMaxBoundaryIds, 4);
    BView sbgrad("lattiflow::sadj_sbgrad", kMaxBoundaryIds, kMaxScalars);
    HArr ghpre, ghpost, nuh, eta, eta2;
    CArr gd0, gd, dC;
    for (int s = 0; s < ns; ++s) {
      ghpre[s] = hview("ghpre", c);
      ghpost[s] = hview("ghpost", c);
      nuh[s] = hview("nuh", c);
      eta[s] = hview("eta", c);
      eta2[s] = hview("eta2", c);
      gd0[s] = AView("lattiflow::sadj_gd0", c.nx, c.ny, c.nz);
      gd[s] = AView("lattiflow::sadj_gd", c.nx, c.ny, c.nz);
      dC[s] = AView("lattiflow::sadj_dC", c.nx, c.ny, c.nz);
    }
    {
      using Seed = ObjectiveSeed<S, DView, decltype(fl.f), decltype(fl.flags), TableD, AView, BView, Obj>;
      Kokkos::parallel_for("lattiflow::sadj_force_seed", Base::range(c),
                           Seed{fpre, gpre, gpost, fl.f, fl.flags, td, alpha, gdirect, bgrad, force_only(obj),
                                {sf.buoy.fb[0], sf.buoy.fb[1], sf.buoy.fb[2]}, 1.0 / c.tau, c.nx, c.ny,
                                c.nz});
      using K = CoupledObjectiveSeed<S, SS, DView, AView, decltype(fl.flags), TableD, BView, Obj, SObj>;
      K k;
      k.fpre = fpre;
      k.gpre = gpre;
      for (int s = 0; s < ns; ++s) {
        k.hpre[s] = hpre[s];
        k.ghpre[s] = ghpre[s];
        k.ghpost[s] = ghpost[s];
        k.cst[s] = cst[s];
        k.diff[s] = diff_[s];
        k.gdiff[s] = gd0[s];
      }
      k.alpha = alpha;
      k.galpha = gdirect;
      k.flags = fl.flags;
      k.table = td;
      k.sbgrad = sbgrad;
      k.obj = obj;
      k.sobj = sobj;
      k.buoy = sf.buoy;
      k.ns = ns;
      k.omega = 1.0 / c.tau;
      k.nx = c.nx;
      k.ny = c.ny;
      k.nz = c.nz;
      Kokkos::parallel_for("lattiflow::sadj_seed", Base::range(c), k);
      if (!obj.force_term()) gpost = DView();
    }
    // conserved modes: the flow's mass without a pressure boundary, a scalar's
    // total without value or outflow boundaries
    res.mass_mode = !Base::has_pressure(fl);
    bool conserved[kMaxScalars] = {};
    for (int s = 0; s < ns; ++s) conserved[s] = scalar_conserved(fl, s);
    const double nf = double(Base::fluid_cells(fl));

    // A closed, buoyant cavity can hold a slowly decaying period-2 mode (eigenvalue
    // near -1). At each check one more step is taken; the residual is the change over
    // two steps, i.e. the residual of the mean of the last two iterates, and the
    // iteration goes on from that mean, which removes the mode.
    DView lam3 = Base::dview("lambda3", c);
    HArr eta3;
    for (int s = 0; s < ns; ++s) eta3[s] = hview("eta3", c);
    const auto iterate = [&](const DView& li, const HArr& ei, const DView& lo, const HArr& eo) {
      collide_adjoint(fl, sf, adj, fpre, hpre, cst, li, ei, gpre, ghpre, nu, nuh, dC, AView(), CArr{});
      adj.adjoint_stream(fl, td, nu, gpost, lo, BView());
      stream_adjoint(fl, ns, td, nuh, dC, ghpost, eo, BView());
    };
    for (int step = 1; step <= opt.max_steps; ++step) {
      iterate(lam, eta, lam2, eta2);
      res.steps = step;
      if (step % opt.check_every == 0 || step == opt.max_steps) {
        iterate(lam2, eta2, lam3, eta3);
        res.steps = ++step;
        double diff = 0, size = 0;
        // a = lambda_{n-1} (overwritten by the mean), b = lambda_n, d = lambda_{n+1}
        const auto field = [&](const DView& a, const DView& b, const DView& d, bool mode) {
          const double q = double(a.extent(3));
          const auto mean = [&](const DView& v) { return mode ? sum(fl, v) / (nf * q) : 0.0; };
          diff = std::max(diff, max_diff(fl, d, a, mean(d) - mean(a)));
          average(fl, a, b, d);
          const double m = mean(a);
          size = std::max(size, max_diff(fl, a, DView(), m));
          if (mode) shift(fl, a, -m);
        };
        field(lam, lam2, lam3, res.mass_mode);
        for (int s = 0; s < ns; ++s) field(eta[s], eta2[s], eta3[s], conserved[s]);
        res.residual = size == 0 ? 0.0 : diff / size;
        if (res.residual <= opt.tolerance) {
          res.converged = true;
          break;
        }
      } else {
        std::swap(lam, lam2);
        std::swap(eta, eta2);
      }
    }
    // gradient at the final lambda
    collide_adjoint(fl, sf, adj, fpre, hpre, cst, lam, eta, gpre, ghpre, nu, nuh, dC, gadj, gd);
    adj.adjoint_stream(fl, td, nu, gpost, lam2, bgrad);
    stream_adjoint(fl, ns, td, nuh, dC, ghpost, eta2, sbgrad);
    add_to(c, gadj, gdirect);
    for (int s = 0; s < ns; ++s) add_to(c, gd[s], gd0[s]);
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    res.gradient.assign(n, 0.0);
    Base::download_cells(gadj, res.gradient);
    res.boundary_gradient = Base::download_b(bgrad);
    res.diffusivity_gradient.assign(n * ns, 0.0);
    for (int s = 0; s < ns; ++s) download_cells_at(gd[s], c, res.diffusivity_gradient.data() + n * s);
    res.scalar_boundary_gradient = download_sb(sbgrad);
    return res;
  }

  // ---- one linearized step -----------------------------------------------------------
  template <class Flow, class SFlow>
  std::vector<double> tangent(const Flow& fl, const SFlow& sf, const Base& adj, const std::vector<double>& v,
                              const std::vector<double>& dalpha, const std::vector<double>& dboundary,
                              const std::string& part, const std::vector<double>& ddiff,
                              const std::vector<double>& dscalar) const {
    Base::check(fl, "tangent_step");
    const Config& c = fl.cfg;
    const int ns = sf.n;
    sync(c, sf);
    const StepPart p = Base::parse_part(part);
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    if (v.size() != n * (S::Q + ns * SS::Q))
      throw std::invalid_argument("lattiflow::tangent_step: v must have nx*ny*nz*(q + num_scalars*qs) values");
    if (!dalpha.empty() && dalpha.size() != n)
      throw std::invalid_argument("lattiflow::tangent_step: dalpha must have nx*ny*nz values");
    if (!dboundary.empty() && dboundary.size() != std::size_t(kMaxBoundaryIds) * 4)
      throw std::invalid_argument("lattiflow::tangent_step: dboundary must have 256*4 values");
    if (!ddiff.empty() && ddiff.size() != n * ns)
      throw std::invalid_argument("lattiflow::tangent_step: ddiffusivity must have num_scalars*nx*ny*nz values");
    if (!dscalar.empty() && dscalar.size() != std::size_t(kMaxBoundaryIds) * kMaxScalars)
      throw std::invalid_argument("lattiflow::tangent_step: dscalar_boundary must have 256*4 values");

    // base point: the state (step, streaming) or the pre-collision populations (collision)
    const TableD td = table_full<double>(fl, {}, {});
    DView base;
    HArr hbase, hst;
    CArr cst;
    state(fl, sf, cst, hst, true);
    if (p == StepPart::Collide) {
      pull(fl, sf, adj, td, base, hbase);
    } else {
      base = Base::dview("tangent_base", c);
      copy_populations<Exec>(base, fl.f);
      hbase = hst;
    }
    using K = CoupledStep<S, SS, Dual, XView, XView, XView, XView, decltype(fl.flags), TableX, XAView, AView,
                          AView>;
    K k;
    k.f_in = pack(base, upload4(v.data(), c, S::Q, "dv"));
    k.f_out = XView("lattiflow::sadj_tangent_out", c.nx, c.ny, c.nz, S::Q);
    for (int s = 0; s < ns; ++s) {
      k.h_in[s] = pack(hbase[s], upload4(v.data() + n * (S::Q + s * SS::Q), c, SS::Q, "dvh"));
      k.h_out[s] = XView("lattiflow::sadj_tangent_hout", c.nx, c.ny, c.nz, SS::Q);
      k.diff[s] = pack_cells(diff_[s], ddiff.empty() ? nullptr : ddiff.data() + n * s, c);
      k.cst[s] = cst[s];
    }
    k.alpha = pack_cells(adj.alpha_view(c), dalpha.empty() ? nullptr : dalpha.data(), c);
    k.flags = fl.flags;
    k.table = table_full<Dual>(fl, dboundary, dscalar);
    k.buoy = sf.buoy;
    k.ns = ns;
    k.rates = Base::rates(c);
    k.part = p;
    k.nx = c.nx;
    k.ny = c.ny;
    k.nz = c.nz;
    Kokkos::parallel_for("lattiflow::sadj_tangent_step", Base::range(c), k);
    std::vector<double> out(v.size());
    download4(tangent_part(k.f_out), c, out.data());
    for (int s = 0; s < ns; ++s) download4(tangent_part(k.h_out[s]), c, out.data() + n * (S::Q + s * SS::Q));
    return out;
  }

  template <class Flow, class SFlow>
  AdjointStep adjoint_step(const Flow& fl, const SFlow& sf, const Base& adj, const std::vector<double>& w,
                           const std::string& part) const {
    Base::check(fl, "adjoint_step");
    const Config& c = fl.cfg;
    const int ns = sf.n;
    sync(c, sf);
    const StepPart p = Base::parse_part(part);
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    if (w.size() != n * (S::Q + ns * SS::Q))
      throw std::invalid_argument("lattiflow::adjoint_step: w must have nx*ny*nz*(q + num_scalars*qs) values");
    const TableD td = table_full<double>(fl, {}, {});
    const DView lam = upload4(w.data(), c, S::Q, "w");
    HArr eta, nuh, outh, hpre, hst;
    CArr cst, gd, dC;
    for (int s = 0; s < ns; ++s) {
      eta[s] = upload4(w.data() + n * (S::Q + s * SS::Q), c, SS::Q, "wh");
      nuh[s] = hview("adjstep_nuh", c);
      outh[s] = hview("adjstep_outh", c);
      gd[s] = AView("lattiflow::sadj_adjstep_gd", c.nx, c.ny, c.nz);
      if (p == StepPart::Step) dC[s] = AView("lattiflow::sadj_adjstep_dC", c.nx, c.ny, c.nz);
    }
    AView ga("lattiflow::sadj_adjstep_galpha", c.nx, c.ny, c.nz);
    BView bg("lattiflow::sadj_adjstep_bgrad", kMaxBoundaryIds, 4);
    BView sbg("lattiflow::sadj_adjstep_sbgrad", kMaxBoundaryIds, kMaxScalars);
    DView nu = Base::dview("adjstep_nu", c), out = Base::dview("adjstep_out", c);
    if (p == StepPart::Pull) {
      adj.adjoint_stream(fl, td, lam, DView(), out, bg);
      stream_adjoint(fl, ns, td, eta, CArr{}, HArr{}, outh, sbg);
    } else {
      DView fpre;
      state(fl, sf, cst, hst, false);
      pull(fl, sf, adj, td, fpre, hpre);
      collide_adjoint(fl, sf, adj, fpre, hpre, cst, lam, eta, DView(), HArr{}, nu, nuh, dC, ga, gd);
      if (p == StepPart::Step) {
        adj.adjoint_stream(fl, td, nu, DView(), out, bg);
        stream_adjoint(fl, ns, td, nuh, dC, HArr{}, outh, sbg);
      } else {
        out = nu;
        outh = nuh;
      }
    }
    AdjointStep r;
    r.populations.resize(w.size());
    download4(out, c, r.populations.data());
    for (int s = 0; s < ns; ++s) download4(outh[s], c, r.populations.data() + n * (S::Q + s * SS::Q));
    r.brinkman.assign(n, 0.0);
    Base::download_cells(ga, r.brinkman);
    r.boundary = Base::download_b(bg);
    r.diffusivity.assign(n * ns, 0.0);
    for (int s = 0; s < ns; ++s) download_cells_at(gd[s], c, r.diffusivity.data() + n * s);
    r.scalar_boundary = download_sb(sbg);
    return r;
  }

  // ---- helpers (public: CUDA extended lambdas cannot be in private member functions) ----
  static DView hview(const char* label, const Config& c) {
    return DView(std::string("lattiflow::sadj_") + label, c.nx, c.ny, c.nz, SS::Q);
  }

  template <class K, class Flow, class SFlow>
  void setup(K& k, const Flow& fl, const SFlow& sf, const Base& adj, StepPart p) const {
    const Config& c = fl.cfg;
    k.alpha = adj.alpha_view(c);
    k.flags = fl.flags;
    k.buoy = sf.buoy;
    k.ns = sf.n;
    k.rates = Base::rates(c);
    k.part = p;
    k.nx = c.nx;
    k.ny = c.ny;
    k.nz = c.nz;
  }

  // the objective with its momentum-exchange force term only
  static Obj force_only(const Obj& o) {
    Obj f = o;
    f.a = typename Obj::S3();
    f.c = typename Obj::S3();
    f.b = typename Obj::S4();
    f.ut = typename Obj::S4();
    f.d = 0;
    return f;
  }

  // Pre-collision populations of the state, flow and scalars (CoupledStep, part Pull).
  template <class Flow, class SFlow>
  void pull(const Flow& fl, const SFlow& sf, const Base& adj, const TableD& td, DView& fpre, HArr& hpre) const {
    using FV = std::remove_const_t<std::remove_reference_t<decltype(sf.h[0])>>;
    using K = CoupledStep<S, SS, double, decltype(fl.f), DView, FV, DView, decltype(fl.flags), TableD, AView,
                          AView, AView>;
    const Config& c = fl.cfg;
    fpre = Base::dview("fpre", c);
    K k;
    k.f_in = fl.f;
    k.f_out = fpre;
    for (int s = 0; s < sf.n; ++s) {
      hpre[s] = hview("hpre", c);
      k.h_in[s] = sf.h[s];
      k.h_out[s] = hpre[s];
      k.diff[s] = diff_[s];
    }
    setup(k, fl, sf, adj, StepPart::Pull);
    k.table = td;
    Kokkos::parallel_for("lattiflow::sadj_pull", Base::range(c), k);
  }

  // C_s = sum_k h*_s,k per fluid cell (the buoyancy value) and, if wanted, h*_s in double.
  template <class Flow, class SFlow>
  void state(const Flow& fl, const SFlow& sf, CArr& cst, HArr& hst, bool copy_h) const {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    for (int s = 0; s < sf.n; ++s) {
      const AView C("lattiflow::sadj_cst", c.nx, c.ny, c.nz);
      const auto h = sf.h[s];
      Kokkos::parallel_for(
          "lattiflow::sadj_state_c", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
          KOKKOS_LAMBDA(const int x, const int y, const int z) {
            double v = 0;
            if (!is_boundary(flags(x, y, z)))
              for (int k = 0; k < SS::Q; ++k) v += double(h(x, y, z, k));
            C(x, y, z) = v;
          });
      cst[s] = C;
      if (copy_h) {
        hst[s] = hview("hst", c);
        copy_populations<Exec>(hst[s], sf.h[s]);
      }
    }
  }

  template <class Flow, class SFlow>
  void collide_adjoint(const Flow& fl, const SFlow& sf, const Base& adj, const DView& fpre, const HArr& hpre,
                       const CArr& cst, const DView& lam, const HArr& eta, const DView& gpre, const HArr& ghpre,
                       const DView& nu, const HArr& nuh, const CArr& dC, const AView& galpha,
                       const CArr& gdiff) const {
    using K = CoupledAdjointCollide<S, SS, DView, AView, decltype(fl.flags)>;
    const Config& c = fl.cfg;
    K k;
    k.fpre = fpre;
    k.lambda = lam;
    k.gpre = gpre;
    k.nu = nu;
    for (int s = 0; s < sf.n; ++s) {
      k.hpre[s] = hpre[s];
      k.eta[s] = eta[s];
      k.ghpre[s] = ghpre[s];
      k.nuh[s] = nuh[s];
      k.cst[s] = cst[s];
      k.diff[s] = diff_[s];
      k.dC[s] = dC[s];
      k.gdiff[s] = gdiff[s];
    }
    k.alpha = adj.alpha_view(c);
    k.galpha = galpha;
    k.flags = fl.flags;
    k.buoy = sf.buoy;
    k.ns = sf.n;
    k.rates = Base::rates(c);
    k.nx = c.nx;
    k.ny = c.ny;
    k.nz = c.nz;
    Kokkos::parallel_for("lattiflow::sadj_collide", Base::range(c), k);
  }

  template <class Flow>
  void stream_adjoint(const Flow& fl, int ns, const TableD& td, const HArr& nuh, const CArr& dC,
                      const HArr& gpost, const HArr& out, const BView& sbgrad) const {
    using K = ScalarAdjointStream<SS, DView, AView, decltype(fl.flags), TableD, BView>;
    const Config& c = fl.cfg;
    K k;
    for (int s = 0; s < ns; ++s) {
      k.nuh[s] = nuh[s];
      k.gpost[s] = gpost[s];
      k.out[s] = out[s];
      k.dC[s] = dC[s];
    }
    k.flags = fl.flags;
    k.table = td;
    k.sbgrad = sbgrad;
    k.ns = ns;
    k.nx = c.nx;
    k.ny = c.ny;
    k.nz = c.nz;
    Kokkos::parallel_for("lattiflow::sadj_stream", Base::range(c), k);
  }

  template <class Flow, class SFlow>
  double objective_value(const Flow& fl, const SFlow& sf, const Base& adj, const TableD& td, const Obj& obj,
                         const SObj& sobj, const DView& fpre, const HArr& hpre, const HArr& hst,
                         const CArr& cst) const {
    const Config& c = fl.cfg;
    double J = adj.objective_value(fl, force_only(obj), fpre);  // the force term
    using K = CoupledObjectiveSum<S, SS, DView, AView, decltype(fl.flags), TableD, Obj, SObj>;
    K k;
    k.fpre = fpre;
    for (int s = 0; s < sf.n; ++s) {
      k.hpre[s] = hpre[s];
      k.hst[s] = hst[s];
      k.cst[s] = cst[s];
      k.diff[s] = diff_[s];
    }
    k.alpha = adj.alpha_view(c);
    k.flags = fl.flags;
    k.table = td;
    k.obj = obj;
    k.sobj = sobj;
    k.buoy = sf.buoy;
    k.ns = sf.n;
    k.omega = 1.0 / c.tau;
    k.nx = c.nx;
    k.ny = c.ny;
    k.nz = c.nz;
    double Jc = 0;
    Kokkos::parallel_reduce("lattiflow::sadj_objective", Base::range(c), k, Jc);
    return J + Jc;
  }

  template <class Flow, class SFlow>
  SObj upload_scalar_objective(const Flow& fl, const SFlow& sf, const Objective& o) const {
    const Config& c = fl.cfg;
    const std::size_t n = std::size_t(c.nx) * c.ny * c.nz;
    SObj so;
    if (!o.scalar_weight.empty() && o.scalar_weight.size() != n * sf.n)
      throw std::invalid_argument("lattiflow::Objective: scalar_weight must have num_scalars*nx*ny*nz values");
    if (!o.scalar_flux_weight.empty() && o.scalar_flux_weight.size() != n * sf.n * S::dim)
      throw std::invalid_argument("lattiflow::Objective: scalar_flux_weight must have num_scalars*dim*nx*ny*nz values");
    for (int s = 0; s < sf.n; ++s) {
      if (!o.scalar_weight.empty()) {
        so.w[s] = typename SObj::S3("lattiflow::obj_scalar_weight", c.nx, c.ny, c.nz);
        Kokkos::deep_copy(so.w[s], HostC(const_cast<double*>(o.scalar_weight.data() + n * s), c.nx, c.ny, c.nz));
      }
      if (!o.scalar_flux_weight.empty()) {
        so.q[s] = typename SObj::S4("lattiflow::obj_scalar_flux", S::dim, c.nx, c.ny, c.nz);
        Kokkos::deep_copy(so.q[s], HostP(const_cast<double*>(o.scalar_flux_weight.data() + n * S::dim * s),
                                         S::dim, c.nx, c.ny, c.nz));
      }
    }
    if (o.scalar_flux_id != 0) {
      if (o.scalar_flux_id >= kFirstPorousId)
        throw std::invalid_argument("lattiflow::Objective: scalar_flux_id must be a boundary id (1..127)");
      if (o.scalar_flux_scalar < 0 || o.scalar_flux_scalar >= sf.n)
        throw std::invalid_argument("lattiflow::Objective: scalar_flux_scalar is not a scalar index");
      so.flux_id = o.scalar_flux_id;
      so.flux_s = o.scalar_flux_scalar;
      so.flux_scale = o.scalar_flux_scale;
    }
    return so;
  }

  // Boundary table with the scalar fields; Dual: perturbations db (256, 4) of
  // (u_x, u_y, u_z, density) and dsb (256, kMaxScalars) of the scalar values.
  template <class R, class Flow>
  static Kokkos::View<BcEntry<R>*, DeviceT> table_full(const Flow& fl, const std::vector<double>& db,
                                                         const std::vector<double>& dsb) {
    Kokkos::View<BcEntry<R>*, DeviceT> t("lattiflow::sadj_table", kMaxBoundaryIds);
    auto h = Kokkos::create_mirror_view(t);
    const auto mk = [](double v, const std::vector<double>& d, std::size_t i) -> R {
      if constexpr (std::is_same_v<R, Dual>)
        return Dual(v, d.empty() ? 0.0 : d[i]);
      else
        return v;
    };
    const std::vector<double> none;
    for (int k = 0; k < kMaxBoundaryIds; ++k) {
      const auto& e = fl.table_host(k);
      const std::size_t b = std::size_t(k) * 4;
      h(k).type = e.type;
      h(k).ux = mk(double(e.ux), db, b);
      h(k).uy = mk(double(e.uy), db, b + 1);
      h(k).uz = mk(double(e.uz), S::dim == 3 ? db : none, b + 2);
      h(k).rho = mk(double(e.rho), db, b + 3);
      h(k).local_rho = e.local_rho;  // moving wall: local density (boundary.hpp)
      for (int s = 0; s < kMaxScalars; ++s) {
        h(k).scalar_type[s] = e.scalar_type[s];
        h(k).scalar_value[s] = mk(double(e.scalar_value[s]), dsb, std::size_t(k) * kMaxScalars + s);
      }
    }
    Kokkos::deep_copy(t, h);
    return t;
  }

  // A scalar's total is conserved unless a value or outflow boundary is in the geometry.
  template <class Flow>
  static bool scalar_conserved(const Flow& fl, int s) {
    bool used[kMaxBoundaryIds] = {};
    for (CellId id : *fl.ids) used[id] = true;
    for (int k = 1; k < kFirstPorousId; ++k)
      if (used[k] && fl.table_host(k).scalar_type[s] != kScZeroFlux) return false;
    return true;
  }

  static DView upload4(const double* p, const Config& c, int q, const char* label) {
    HostP hv(const_cast<double*>(p), c.nx, c.ny, c.nz, q);
    auto tmp = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    DView d(std::string("lattiflow::sadj_") + label, c.nx, c.ny, c.nz, q);
    copy_populations<Exec>(d, tmp);
    Kokkos::fence();
    return d;
  }

  static void download4(const DView& d, const Config& c, double* out) {
    const int q = int(d.extent(3));
    DevP tmp("lattiflow::sadj_pops", c.nx, c.ny, c.nz, q);
    copy_populations<Exec>(tmp, d);
    Kokkos::fence();
    Kokkos::deep_copy(HostP(out, c.nx, c.ny, c.nz, q), tmp);
  }

  static void download_cells_at(const AView& d, const Config& c, double* out) {
    std::vector<double> h(std::size_t(c.nx) * c.ny * c.nz);
    Base::download_cells(d, h);
    std::copy(h.begin(), h.end(), out);
  }

  static std::vector<double> download_sb(const BView& b) {
    std::vector<double> h(std::size_t(kMaxBoundaryIds) * kMaxScalars);
    Kokkos::deep_copy(Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h.data(), kMaxBoundaryIds, kMaxScalars),
                      b);
    return h;
  }

  // Dual populations base + i dv
  static XView pack(const DView& base, const DView& dv) {
    const int nx = base.extent(0), ny = base.extent(1), nz = base.extent(2), q = base.extent(3);
    XView x("lattiflow::sadj_tangent_in", nx, ny, nz, q);
    Kokkos::parallel_for(
        "lattiflow::sadj_pack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) {
          for (int a = 0; a < q; ++a) x(i, j, k, a) = Dual(base(i, j, k, a), dv(i, j, k, a));
        });
    return x;
  }

  // Dual cell field base + i d (d: C-ordered host values or nullptr)
  static XAView pack_cells(const AView& base, const double* d, const Config& c) {
    AView dd("lattiflow::sadj_tangent_dcell", c.nx, c.ny, c.nz);
    if (d) Base::upload_cells(std::vector<double>(d, d + std::size_t(c.nx) * c.ny * c.nz), dd);
    XAView x("lattiflow::sadj_tangent_cell", c.nx, c.ny, c.nz);
    Kokkos::parallel_for(
        "lattiflow::sadj_pack_cells", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) { x(i, j, k) = Dual(base(i, j, k), dd(i, j, k)); });
    return x;
  }

  static DView tangent_part(const XView& x) {
    const int nx = x.extent(0), ny = x.extent(1), nz = x.extent(2), q = x.extent(3);
    DView d("lattiflow::sadj_tangent_res", nx, ny, nz, q);
    Kokkos::parallel_for(
        "lattiflow::sadj_unpack", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
        KOKKOS_LAMBDA(const int i, const int j, const int k) {
          for (int a = 0; a < q; ++a) d(i, j, k, a) = x(i, j, k, a).d;
        });
    return d;
  }

  static void add_to(const Config& c, const AView& a, const AView& b) {
    Kokkos::parallel_for(
        "lattiflow::sadj_add", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) { a(x, y, z) += b(x, y, z); });
  }

  // sum, max |a - b - d| and shift over the fluid populations (any q)
  template <class Flow>
  static double sum(const Flow& fl, const DView& v) {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    const int q = v.extent(3);
    double s = 0;
    Kokkos::parallel_reduce(
        "lattiflow::sadj_sum", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z, double& acc) {
          if (is_boundary(flags(x, y, z))) return;
          for (int i = 0; i < q; ++i) acc += v(x, y, z, i);
        },
        s);
    return s;
  }

  template <class Flow>
  static double max_diff(const Flow& fl, const DView& a, const DView& b, double d) {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    const bool hb = b.data() != nullptr;
    const int q = a.extent(3);
    double m = 0;
    Kokkos::parallel_reduce(
        "lattiflow::sadj_max", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z, double& acc) {
          if (is_boundary(flags(x, y, z))) return;
          for (int i = 0; i < q; ++i) {
            const double e = Kokkos::fabs(a(x, y, z, i) - (hb ? b(x, y, z, i) : 0.0) - d);
            if (!(e <= acc)) acc = e == e ? e : HUGE_VAL;  // NaN: no convergence
          }
        },
        Kokkos::Max<double>(m));
    return m;
  }

  // out = (a + b) / 2
  template <class Flow>
  static void average(const Flow& fl, const DView& out, const DView& a, const DView& b) {
    const Config& c = fl.cfg;
    const int q = out.extent(3);
    Kokkos::parallel_for(
        "lattiflow::sadj_average", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          for (int i = 0; i < q; ++i) out(x, y, z, i) = 0.5 * (a(x, y, z, i) + b(x, y, z, i));
        });
  }

  template <class Flow>
  static void shift(const Flow& fl, const DView& v, double d) {
    const Config& c = fl.cfg;
    const auto flags = fl.flags;
    const int q = v.extent(3);
    Kokkos::parallel_for(
        "lattiflow::sadj_shift", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {c.nx, c.ny, c.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          if (is_boundary(flags(x, y, z))) return;
          for (int i = 0; i < q; ++i) v(x, y, z, i) += d;
        });
  }

 private:
  mutable AView diff_[kMaxScalars];  // diffusivity per cell (allocated on first use)
  bool field_[kMaxScalars] = {};      // a per-cell field was set (else: the uniform value)
  bool on_ = false;
};

}  // namespace lattiflow::detail
