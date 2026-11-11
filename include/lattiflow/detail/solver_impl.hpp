// Kokkos implementation of lattiflow::Solver. Internal header: only the lattiflow
// library compiles it, so user code never needs Kokkos or a CUDA compiler.
//
// Populations are stored *shifted*: g_i = f_i - w_i (the rest state rho = 1,
// u = 0 maps to g = 0). The values kept in memory are then small deviations,
// so single precision keeps far more significant digits (Skordos 1993;
// Lehmann et al. 2022). The BGK update has the same form for g because the
// shift is a constant that cancels in g + omega (g_eq - g).
//
// Boundaries (pull scheme, boundary half-way between fluid and boundary cell):
//   wall / velocity : g_i(x) = g*_opp(i)(x) + 6 w_i rho_w (c_i . u_w)
//   pressure        : g_i(x) = -g*_opp(i)(x) + 2 w_i [rho_w (1 + 4.5 (c_i.u)^2 - 1.5 u.u) - 1]
// where g* is the post-collision value of the previous step at the same fluid
// cell and u the local fluid velocity (anti-bounce-back).
// Body force: Guo et al. (2002) forcing.
//
// The formulas of every method in this file (and the references) are in
// docs/methods.md; the section numbers below (e.g. "methods.md §6") point there.
//
// Contents, in order:
//   BcEntry, porous_flow, Forcing ....... boundary table, porous drag, force (§5, §6, §9)
//   flow_cell, pull_cell ................ one cell: stream + collide (§4, §6, §11)
//   StreamCollide ....................... the time-step kernel (§4)
//   ScalarSet ........................... scalar transport, fused (§7)
//   fill_* / compute_* / sum_shifted .... initial states and outputs
//   MomentumExchange .................... force and torque on walls (§12)
//   KokkosSolver ........................ the Solver class (+ IBM, §13, ibm.hpp)
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "lattiflow/detail/stencils.hpp"
#include "lattiflow/lattiflow.hpp"

namespace lattiflow::detail {

// Cell index. 32-bit on purpose (cheaper index arithmetic on GPUs); 2^31 cells
// is far beyond what fits in one device's memory (the constructor checks).
using index_t = int;

// Free memory on the device that Exec runs on (max size_t if unknown).
template <class Exec>
std::size_t free_device_bytes() {
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) return free_b;
  }
#endif
  return std::numeric_limits<std::size_t>::max();
}

// Boundary behaviour (and porous zones) as stored on the device.
enum : int { kBcBounceBack = 0, kBcPressure = 1, kBcPorous = 2 };
enum : int { kScZeroFlux = 0, kScValue = 1, kScOutflow = 2 };
template <class Real>
struct BcEntry {
  int type = kBcBounceBack;
  Real ux = 0, uy = 0, uz = 0, rho = 1;
  int scalar_type[kMaxScalars] = {};    // per scalar
  Real scalar_value[kMaxScalars] = {};  // per scalar
  // porous zones (level-0 lattice units): porosity, 1 / K, F_eps / sqrt(K)
  Real porosity = 1, inv_k = 0, fe = 0;
};
constexpr int kMaxBoundaryIds = 256;

// Cell ids: 0 = fluid, 1 .. kFirstPorousId - 1 = boundaries (not updated),
// kFirstPorousId .. 255 = porous zones (fluid cells with drag).
KOKKOS_FORCEINLINE_FUNCTION constexpr bool is_boundary(CellId id) {
  return id != kFluid && id < kFirstPorousId;
}

// Porous zone entry (Guo & Zhao 2002). The Forchheimer coefficient defaults to
// Ergun's F_eps = 1.75 / sqrt(150 eps^3).
template <class Real>
BcEntry<Real> make_porous_entry(const PorousZone& z) {
  if (!(z.porosity > 0.0 && z.porosity <= 1.0))
    throw std::invalid_argument("lattiflow: porosity must be in (0, 1]");
  if (!(z.permeability > 0.0))
    throw std::invalid_argument("lattiflow: permeability must be > 0");
  const double fe = z.forchheimer >= 0.0 ? z.forchheimer
                                         : 1.75 / std::sqrt(150.0 * std::pow(z.porosity, 3));
  BcEntry<Real> e;
  e.type = kBcPorous;
  e.porosity = Real(z.porosity);
  e.inv_k = Real(1.0 / z.permeability);
  e.fe = Real(fe / std::sqrt(z.permeability));
  return e;
}

// Porous cell, Guo & Zhao (2002), generalized lattice Boltzmann model for the
// Brinkman-Forchheimer equation. From the momentum j = sum_i c_i f_i and the
// body force per volume Fb (body force + buoyancy), the superficial velocity
//   u = v / (c0 + sqrt(c0^2 + c1 |v|)),  v = (j + eps Fb / 2) / rho,
//   c0 = (1 + eps nu / (2 K)) / 2,  c1 = eps F_eps / (2 sqrt(K)),
// and the total force F = -rho eps (nu / K + F_eps |u| / sqrt(K)) u + eps Fb.
// nuk = nu / K and fe = F_eps / sqrt(K) in the lattice units of the level.
template <class Real>
KOKKOS_FORCEINLINE_FUNCTION void porous_flow(Real rho, const Real* j, const Real* Fb, Real eps,
                                             Real nuk, Real fe, Real* u, Real* F) {
  Real v[3], vm2 = 0;
  for (int a = 0; a < 3; ++a) {
    v[a] = (j[a] + Real(0.5) * eps * Fb[a]) / rho;
    vm2 += v[a] * v[a];
  }
  const Real c0 = Real(0.5) * (Real(1) + Real(0.5) * eps * nuk), c1 = Real(0.5) * eps * fe;
  const Real vm = Kokkos::sqrt(vm2);
  const Real den = c0 + Kokkos::sqrt(c0 * c0 + c1 * vm);
  const Real um = vm / den;
  for (int a = 0; a < 3; ++a) {
    u[a] = v[a] / den;
    F[a] = -rho * eps * (nuk + fe * um) * u[a] + eps * Fb[a];
  }
}

// Boundary table entry from the public description (both solvers).
template <class Real>
BcEntry<Real> make_bc_entry(const Boundary& b, int dim) {
  if (!(b.density > 0.0)) throw std::invalid_argument("lattiflow: boundary density must be > 0");
  BcEntry<Real> e;
  e.type = b.type == BoundaryType::Pressure ? kBcPressure : kBcBounceBack;
  e.ux = Real(b.velocity[0]);
  e.uy = Real(b.velocity[1]);
  e.uz = Real(dim == 3 ? b.velocity[2] : 0.0);
  e.rho = Real(b.density);
  for (int s = 0; s < kMaxScalars; ++s) {
    ScalarBC sbc = b.scalar_bc[s];
    if (sbc == ScalarBC::Auto)
      sbc = b.type == BoundaryType::Velocity   ? ScalarBC::Value
            : b.type == BoundaryType::Pressure ? ScalarBC::Outflow
                                               : ScalarBC::ZeroFlux;
    e.scalar_type[s] = sbc == ScalarBC::Value     ? kScValue
                       : sbc == ScalarBC::Outflow ? kScOutflow
                                                  : kScZeroFlux;
    e.scalar_value[s] = Real(b.scalar_value[s]);
  }
  return e;
}

// Body force per cell: a uniform part plus Boussinesq buoyancy from the
// scalars,  F = f + sum_{s < n} b_s C_s(x),  with b_s = -g beta_s and the
// reference values folded into f (f = F_body + sum_s g beta_s C0_s).
// C_s(x) is the value the scalar step stored in the previous time step.
template <class Real, class CView>
struct Forcing {
  Real f[3] = {0, 0, 0};
  int n = 0;  // scalars 0..n-1 act on the flow
  Real b[kMaxScalars][3] = {};
  CView c[kMaxScalars];
  bool ibm = false;  // add the immersed-boundary force field ib
  CView ib[3];

  template <class T>
  KOKKOS_FORCEINLINE_FUNCTION void at(int x, int y, int z, T& fx, T& fy, T& fz) const {
    fx = T(f[0]);
    fy = T(f[1]);
    fz = T(f[2]);
    for (int s = 0; s < n; ++s) {
      const T cs = T(c[s](x, y, z));
      fx += T(b[s][0]) * cs;
      fy += T(b[s][1]) * cs;
      fz += T(b[s][2]) * cs;
    }
    if (ibm) {
      fx += T(ib[0](x, y, z));
      fy += T(ib[1](x, y, z));
      fz += T(ib[2](x, y, z));
    }
  }
};

// ---------------------------------------------------------------------------
// Small device helpers
// ---------------------------------------------------------------------------

// Periodic wrap for a shift of at most one cell (cheaper than %).
KOKKOS_FORCEINLINE_FUNCTION int wrap(int v, int n) { return v < 0 ? v + n : (v >= n ? v - n : v); }

// Map a flat cell index to (x, y, z) so that consecutive indices touch
// consecutive memory for the view's layout:
//   LayoutLeft  (GPU): x fastest  -> coalesced loads/stores across a warp
//   LayoutRight (CPU): z fastest  -> each thread walks contiguous memory
template <class Layout>
KOKKOS_FORCEINLINE_FUNCTION void cell_coords(index_t idx, int nx, int ny, int nz, int& x, int& y,
                                             int& z) {
  if constexpr (std::is_same_v<Layout, Kokkos::LayoutLeft>) {
    x = idx % nx;
    idx /= nx;
    y = idx % ny;
    z = idx / ny;
  } else {
    z = idx % nz;
    idx /= nz;
    y = idx % ny;
    x = idx / ny;
  }
}

// Shifted second-order equilibrium  g_eq = f_eq - w
//   = w * [ (rho - 1) + rho * (3 c.u + 4.5 (c.u)^2 - 1.5 u.u) ].
// Every constant is cast to Real so single precision never touches FP64 units.
template <class S, class Real>
KOKKOS_FORCEINLINE_FUNCTION Real geq(int i, Real drho, Real rho, Real ux, Real uy, Real uz,
                                     Real usq) {
  const Real cu = Real(S::cx(i)) * ux + Real(S::cy(i)) * uy + Real(S::cz(i)) * uz;
  return Real(S::w(i)) *
         (drho + rho * (Real(3) * cu + Real(4.5) * cu * cu - Real(1.5) * usq));
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Interpolated bounce-back data of one cell (Bouzidi, Firdaouss & Lallemand
// 2001): q(k) = fraction of the link from the cell centre along c_k to the
// wall (< 0: plain half-way bounce-back), far(k) = post-collision g_k of the
// fluid neighbour x - c_k, far_ok(k) = whether that neighbour is fluid.
struct NoLinks {
  KOKKOS_FORCEINLINE_FUNCTION double q(int) const { return -1.0; }
  KOKKOS_FORCEINLINE_FUNCTION double far(int) const { return 0.0; }
  KOKKOS_FORCEINLINE_FUNCTION bool far_ok(int) const { return false; }
};
template <class Q, class Far, class Ok>
struct LinkFns {
  Q q;
  Far far;
  Ok far_ok;
};
template <class Q, class Far, class Ok>
KOKKOS_FORCEINLINE_FUNCTION LinkFns<Q, Far, Ok> make_link_fns(Q q, Far far, Ok ok) {
  return {q, far, ok};
}

// Incoming population i = opp(k) at a fluid cell whose link k hits a wall at
// fraction q (linear interpolated bounce-back, shift-invariant):
//   q < 1/2:  g_i = 2q g*_k(x) + (1 - 2q) g*_k(x - c_k)
//   q >= 1/2: g_i = g*_k(x) / (2q) + (2q - 1) / (2q) g*_i(x)
template <class Real, class Links>
KOKKOS_FORCEINLINE_FUNCTION Real interpolated_bb(const Links& links, int k, int i, Real g_k,
                                                 Real g_i, Real fallback) {
  const Real q = Real(links.q(k));
  if (q < Real(0)) return fallback;
  if (q < Real(0.5)) {
    if (!links.far_ok(k)) return fallback;  // one-cell gap: plain bounce-back
    return Real(2) * q * g_k + (Real(1) - Real(2) * q) * Real(links.far(k));
  }
  return g_k / (Real(2) * q) + (Real(2) * q - Real(1)) / (Real(2) * q) * g_i;
}

// Streaming half of flow_cell(): the pre-collision populations g of one fluid
// cell, boundary links included.
template <class S, class Real, bool General, class TableView, class NbrId, class NbrG,
          class OwnG, class Links = NoLinks>
KOKKOS_FORCEINLINE_FUNCTION void pull_cell(const TableView& table, const NbrId& nbr_id,
                                           const NbrG& nbr_g, const OwnG& own_g, Real* g,
                                           const Links& links = Links{}) {
  [[maybe_unused]] std::uint32_t pressure_links = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    if constexpr (!General) {
      g[i] = nbr_g(i);
    } else {
      const CellId id = nbr_id(i);
      if (!is_boundary(id)) {  // fluid or porous
        g[i] = nbr_g(i);
      } else {
        const BcEntry<Real> b = table(id);
        const Real g_opp = own_g(S::opp(i));
        if (b.type == kBcBounceBack) {
          const Real cu_w = Real(S::cx(i)) * b.ux + Real(S::cy(i)) * b.uy + Real(S::cz(i)) * b.uz;
          g[i] = g_opp + Real(6) * Real(S::w(i)) * b.rho * cu_w;
          if constexpr (!std::is_same_v<Links, NoLinks>)  // body with link fractions (static)
            g[i] = interpolated_bb<Real>(links, S::opp(i), i, g_opp, own_g(i), g[i]);
        } else {
          g[i] = -g_opp;  // completed below once the local velocity is known
          pressure_links |= (1u << i);
        }
      }
    }
  }

  if constexpr (General) {
    if (pressure_links) {
      // Local velocity from this cell's own post-collision values.
      Real d = 0, lx = 0, ly = 0, lz = 0;
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) {
        const Real gi = own_g(i);
        d += gi;
        lx += gi * Real(S::cx(i));
        ly += gi * Real(S::cy(i));
        lz += gi * Real(S::cz(i));
      }
      const Real inv = Real(1) / (Real(1) + d);
      lx *= inv;
      ly *= inv;
      lz *= inv;
      const Real lsq = lx * lx + ly * ly + lz * lz;
      LATTIFLOW_UNROLL
      for (int i = 0; i < S::Q; ++i) {
        if (pressure_links & (1u << i)) {
          const Real rho_w = table(nbr_id(i)).rho;
          const Real cu = Real(S::cx(i)) * lx + Real(S::cy(i)) * ly + Real(S::cz(i)) * lz;
          g[i] += Real(2) * Real(S::w(i)) *
                  (rho_w * (Real(1) + Real(4.5) * cu * cu - Real(1.5) * lsq) - Real(1));
        }
      }
    }
  }
}

// Pull-streaming + BGK collision of one fluid cell, shared by the regular and
// the block-refined solver. The caller supplies the memory access:
//   nbr_id(i)  : cell id of the upstream neighbour x - c_i   (General only)
//   nbr_g(i)   : post-collision g_i of that neighbour
//   own_g(i)   : this cell's own post-collision g_i (bounce-back links)
//   store(i, v): write the new post-collision g_i
// (fx, fy, fz) is the force at this cell (General only). Returns rho and u
// (u includes the Guo half force).
// own_id: this cell's id (General only); a porous zone id switches to the
// Guo-Zhao model, whose permeability is scaled to the level by lev = 2^-L
// (K_L = 4^L K_0 in level lattice units).
template <class S, class Real, bool General, class TableView, class NbrId, class NbrG,
          class OwnG, class Store, class Links = NoLinks>
KOKKOS_FORCEINLINE_FUNCTION void flow_cell(const TableView& table, const NbrId& nbr_id,
                                           const NbrG& nbr_g, const OwnG& own_g,
                                           const Store& store, Real omega, Real fx, Real fy,
                                           Real fz, CellId own_id, Real lev, Real& rho_out,
                                           Real& ux_out, Real& uy_out, Real& uz_out,
                                           const Links& links = Links{}) {
  // ---- streaming (pull) + boundary links ----
  Real g[S::Q];
  pull_cell<S, Real, General>(table, nbr_id, nbr_g, own_g, g, links);

  // ---- moments ----
  Real drho = 0, jx = 0, jy = 0, jz = 0;
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    drho += g[i];
    // sum_i w_i c_i = 0, so the momentum of g equals that of f.
    jx += g[i] * Real(S::cx(i));
    jy += g[i] * Real(S::cy(i));
    if constexpr (S::dim == 3) jz += g[i] * Real(S::cz(i));
  }
  const Real rho = Real(1) + drho;
  const Real inv_rho = Real(1) / rho;
  Real ux = jx, uy = jy, uz = jz;
  [[maybe_unused]] Real inv_eps = 1;  // 1 / porosity
  if constexpr (General) {
    if (own_id >= kFirstPorousId) {  // porous zone: Darcy-Forchheimer drag
      const BcEntry<Real> e = table(own_id);
      const Real nu = (Real(1) / omega - Real(0.5)) / Real(3);
      const Real j[3] = {jx, jy, jz}, Fb[3] = {fx, fy, fz};
      Real u[3], F[3];
      porous_flow(rho, j, Fb, e.porosity, nu * e.inv_k * lev * lev, e.fe * lev, u, F);
      ux = u[0];
      uy = u[1];
      uz = u[2];
      fx = F[0];
      fy = F[1];
      fz = F[2];
      inv_eps = Real(1) / e.porosity;
    } else {  // Guo: u = (j + F/2) / rho
      ux = (ux + Real(0.5) * fx) * inv_rho;
      uy = (uy + Real(0.5) * fy) * inv_rho;
      uz = (uz + Real(0.5) * fz) * inv_rho;
    }
  } else {
    ux *= inv_rho;
    uy *= inv_rho;
    uz *= inv_rho;
  }
  const Real usq = ux * ux + uy * uy + uz * uz;

  // ---- collision ----
  LATTIFLOW_UNROLL
  for (int i = 0; i < S::Q; ++i) {
    Real out;
    if constexpr (General) {
      // Equilibrium and Guo source with 1/eps on the nonlinear terms (eps = 1
      // in clear fluid gives the standard forms).
      const Real cx = Real(S::cx(i)), cy = Real(S::cy(i)), cz = Real(S::cz(i));
      const Real cu = cx * ux + cy * uy + cz * uz;
      const Real cF = cx * fx + cy * fy + cz * fz;
      const Real uF = ux * fx + uy * fy + uz * fz;
      const Real eq = Real(S::w(i)) *
                      (drho + rho * (Real(3) * cu + inv_eps * (Real(4.5) * cu * cu - Real(1.5) * usq)));
      out = g[i] + omega * (eq - g[i]) +
            (Real(1) - Real(0.5) * omega) * Real(S::w(i)) *
                (Real(3) * cF + inv_eps * (Real(9) * cu * cF - Real(3) * uF));
    } else {
      out = g[i] + omega * (geq<S, Real>(i, drho, rho, ux, uy, uz, usq) - g[i]);
    }
    store(i, out);
  }
  rho_out = rho;
  ux_out = ux;
  uy_out = uy;
  uz_out = uz;
}

// One time step of the regular (dense) solver: pull-streaming fused with BGK
// collision, see flow_cell().
//   General = false : fully periodic, no force (fastest path)
//   General = true  : boundary cells and/or body force / buoyancy
//   Scalars = true  : also update the scalars (needs General)
template <class S, class Real, class FView, class FlagView, class TableView, class ForcingT,
          class ScalarSetT, class LinkIdx, class LinkQ, bool General, bool Scalars>
struct StreamCollide {
  static_assert(General || !Scalars);
  using Layout = typename FView::array_layout;
  // Read-only input through the read-only data cache on GPUs.
  using FViewIn = Kokkos::View<const Real****, Layout, typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  FViewIn g_in;
  FView g_out;
  FlagView flags;
  TableView table;
  ForcingT forcing;
  ScalarSetT scalars;
  LinkIdx link_row;  // (x, y, z) -> row of link_q, or -1 (empty: no interpolated walls)
  LinkQ link_q;      // (row, i): wall fraction of link i, < 0 = plain bounce-back
  Real omega;
  int nx, ny, nz;

  KOKKOS_FUNCTION void operator()(const index_t idx) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    [[maybe_unused]] Real fx = 0, fy = 0, fz = 0;
    CellId own = kFluid;
    if constexpr (General) {
      own = flags(x, y, z);
      if (is_boundary(own)) return;  // boundary cells are not updated
      forcing.at(x, y, z, fx, fy, fz);
    }

    // Upstream neighbour x - c_i (periodic wrap).
    const auto up = [&](int i, int& xs, int& ys, int& zs) {
      xs = wrap(x - S::cx(i), nx);
      ys = wrap(y - S::cy(i), ny);
      zs = 0;
      if constexpr (S::dim == 3) zs = wrap(z - S::cz(i), nz);
    };
    Real rho, ux, uy, uz;
    const int row = (General && link_row.data() != nullptr) ? link_row(x, y, z) : -1;
    const auto links = make_link_fns(
        [&](int k) { return row >= 0 ? double(link_q(row, k)) : -1.0; },
        [&](int k) {
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return double(g_in(xs, ys, zs, k));
        },
        [&](int k) {
          int xs, ys, zs;
          up(k, xs, ys, zs);
          return !is_boundary(flags(xs, ys, zs));
        });
    flow_cell<S, Real, General>(
        table,
        [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return flags(xs, ys, zs);
        },
        [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return Real(g_in(xs, ys, zs, i));
        },
        [&](int i) { return Real(g_in(x, y, z, i)); },
        [&](int i, Real v) { g_out(x, y, z, i) = v; }, omega, fx, fy, fz, own, Real(1), rho, ux,
        uy, uz, links);

    // ---- scalars ----
    // Advected with the mass flux rho*u (including the Guo half force). Its
    // divergence vanishes in steady flow (mass conservation), so a uniform
    // scalar stays exactly uniform; advecting with u instead would add a
    // spurious source C div(u) = O(Ma^2) in weakly compressible flow (the
    // scalar would follow the density).
    if constexpr (Scalars) {
      const Real jux = rho * ux, juy = rho * uy, juz = rho * uz;
      for (int s = 0; s < scalars.n; ++s)
        scalars.update(s, x, y, z, nx, ny, nz, flags, table, jux, juy, juz);
    }
  }
};

// ---------------------------------------------------------------------------
// Passive scalar: advection-diffusion on D2Q5 / D3Q7
// ---------------------------------------------------------------------------
// Linear equilibrium  h_eq = w_i C (1 + c_i.u / c_s^2), BGK relaxation.
// Like the flow, the populations are stored shifted, k_i = h_i - w_i C_ref,
// with C_ref the mean of the initial field, so single precision keeps its
// digits when C varies little around a large mean (C = C_ref + sum k).
// Boundary links (pull, half-way), written for k:
//   zero flux : k_i(x) = k*_opp(i)(x)                          (bounce-back)
//   value C_w : k_i(x) = -k*_opp(i)(x) + 2 w_i (C_w - C_ref)   (anti-bounce-back)
//   outflow   : k_i(x) = k*_i(x)                               (zero normal gradient)
// The scalars are updated inside the flow kernel (StreamCollide), right after
// the flow at the same cell, so the advecting mass flux rho*u never leaves
// registers and the geometry is read once per cell for all fields.
template <class SS, class Real, class FView, class CView>
struct ScalarSet {
  using FViewIn = Kokkos::View<const Real****, typename FView::array_layout,
                               typename FView::device_type,
                               Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  int n = 0;  // number of scalars
  FViewIn h_in[kMaxScalars];
  FView h_out[kMaxScalars];
  CView c_out[kMaxScalars];  // C per cell for the buoyancy force, or empty
  Real omega[kMaxScalars] = {}, c_ref[kMaxScalars] = {};

  // Stream + collide scalar s at fluid cell (x, y, z), advected by the mass
  // flux (jx, jy, jz) = rho*u of this step's flow update.
  template <class FlagView, class TableView>
  KOKKOS_FORCEINLINE_FUNCTION void update(int s, int x, int y, int z, int nx, int ny, int nz,
                                          const FlagView& flags, const TableView& table, Real jx,
                                          Real jy, Real jz) const {
    const FViewIn& hi = h_in[s];
    const Real cr = c_ref[s];
    Real h[SS::Q];
    Real dc = 0;  // C - C_ref
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i) {
      const int xs = wrap(x - SS::cx(i), nx);
      const int ys = wrap(y - SS::cy(i), ny);
      int zs = 0;
      if constexpr (SS::dim == 3) zs = wrap(z - SS::cz(i), nz);
      const CellId id = flags(xs, ys, zs);
      if (!is_boundary(id)) {  // fluid or porous
        h[i] = hi(xs, ys, zs, i);
      } else {
        const int type = table(id).scalar_type[s];
        if (type == kScOutflow)
          // Zero normal gradient (first order): the unknown population takes
          // this cell's own value. Linear extrapolation from the next cell
          // inward was tried and was less accurate near outlet corners.
          h[i] = hi(x, y, z, i);
        else if (type == kScValue)
          h[i] = -hi(x, y, z, SS::opp(i)) +
                 Real(2) * Real(SS::w(i)) * (table(id).scalar_value[s] - cr);
        else
          h[i] = hi(x, y, z, SS::opp(i));
      }
      dc += h[i];
    }
    const Real c = cr + dc;
    if (c_out[s].data() != nullptr) c_out[s](x, y, z) = c;
    constexpr Real inv_cs2 = Real(1.0 / SS::cs2);
    const Real om = omega[s];
    LATTIFLOW_UNROLL
    for (int i = 0; i < SS::Q; ++i) {
      Real cu = Real(SS::cx(i)) * jx + Real(SS::cy(i)) * jy;
      if constexpr (SS::dim == 3) cu += Real(SS::cz(i)) * jz;
      const Real keq = Real(SS::w(i)) * (dc + c * inv_cs2 * cu);  // h_eq - w C_ref
      h_out[s](x, y, z, i) = h[i] + om * (keq - h[i]);
    }
  }
};

// Scalar populations at equilibrium with the current mass flux rho*u (computed
// from g, including the Guo half-force), for C given per cell (C order view)
// or uniformly (pass an empty view and `uniform`). Also fills the per-cell
// value c_out used by the buoyancy force.
template <class S, class SS, class Exec, class FView, class COut, class CView>
void fill_scalar(const FView& h, const FView& h2, const COut& c_out, const FView& g,
                 const CView& cvals, double uniform, const double force[3], double c_ref) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = g.extent(0), ny = g.extent(1), nz = g.extent(2);
  const bool per_cell = cvals.data() != nullptr;
  const double fx = force[0], fy = force[1], fz = force[2];
  Kokkos::parallel_for(
      "lattiflow::fill_scalar", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double drho = 0, jx = 0, jy = 0, jz = 0;
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const double gi = g(x, y, z, i);
          drho += gi;
          jx += gi * S::cx(i);
          jy += gi * S::cy(i);
          jz += gi * S::cz(i);
        }
        // Advecting velocity = mass flux rho*u (see StreamCollide).
        const double ux = jx + 0.5 * fx, uy = jy + 0.5 * fy, uz = jz + 0.5 * fz;
        const double c = per_cell ? cvals(x, y, z) : uniform;
        c_out(x, y, z) = Real(c);
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) {
          const double cu = SS::cx(i) * ux + SS::cy(i) * uy + SS::cz(i) * uz;
          const Real v = Real(SS::w(i) * ((c - c_ref) + c * cu / SS::cs2));
          h(x, y, z, i) = v;
          h2(x, y, z, i) = v;
        }
      });
}

// Value of scalar s per cell. Boundary cells report their boundary's
// scalar_value[s].
template <class SS, class Exec, class FView, class FlagView, class TableView, class OutView>
void compute_scalar(const FView& h, const FlagView& flags, const TableView& table,
                    const OutView& out, double c_ref, int s) {
  using Layout = typename FView::array_layout;
  const int nx = h.extent(0), ny = h.extent(1), nz = h.extent(2);
  Kokkos::parallel_for(
      "lattiflow::compute_scalar",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const CellId id = flags(x, y, z);
        if (is_boundary(id)) {
          out(x, y, z) = table(id).scalar_value[s];
          return;
        }
        double c = c_ref;
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) c += double(h(x, y, z, i));
        out(x, y, z) = c;
      });
}

// Set both population buffers to equilibrium of uniform (rho, u).
template <class S, class Exec, class FView>
void fill_uniform(const FView& g, const FView& g2, double rho, double ux, double uy, double uz) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = g.extent(0), ny = g.extent(1), nz = g.extent(2);
  const double usq = ux * ux + uy * uy + uz * uz;
  Kokkos::parallel_for(
      "lattiflow::fill_uniform", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const Real v = Real(geq<S, double>(i, rho - 1.0, rho, ux, uy, uz, usq));
          g(x, y, z, i) = v;
          g2(x, y, z, i) = v;
        }
      });
}

// rho: (nx, ny, nz), u: (dim, nx, ny, nz), both double in Exec's memory.
// The equilibrium is evaluated in double, then rounded once to Real.
template <class S, class Exec, class FView, class RhoView, class UView>
void fill_from_fields(const FView& g, const FView& g2, const RhoView& rho, const UView& u) {
  using Layout = typename FView::array_layout;
  using Real = typename FView::non_const_value_type;
  const int nx = g.extent(0), ny = g.extent(1), nz = g.extent(2);
  Kokkos::parallel_for(
      "lattiflow::fill_from_fields",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const double r = rho(x, y, z);
        const double ux = u(0, x, y, z);
        const double uy = u(1, x, y, z);
        double uz = 0.0;
        if constexpr (S::dim == 3) uz = u(2, x, y, z);
        const double usq = ux * ux + uy * uy + uz * uz;
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) {
          const Real v = Real(geq<S, double>(i, r - 1.0, r, ux, uy, uz, usq));
          g(x, y, z, i) = v;
          g2(x, y, z, i) = v;
        }
      });
}

// Density and/or velocity in double (pass an empty view to skip one).
// Boundary cells report their boundary's density / velocity; porous cells the
// superficial (Darcy) velocity. nu: lattice viscosity.
template <class S, class Exec, class FView, class FlagView, class TableView, class ForcingT,
          class RhoView, class UView>
void compute_moments(const FView& g, const FlagView& flags, const TableView& table,
                     const ForcingT& forcing, const RhoView& rho, const UView& u, double nu) {
  using Layout = typename FView::array_layout;
  const int nx = g.extent(0), ny = g.extent(1), nz = g.extent(2);
  const bool want_rho = rho.data() != nullptr;
  const bool want_u = u.data() != nullptr;
  Kokkos::parallel_for(
      "lattiflow::compute_moments",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double r, vx, vy, vz;
        const CellId id = flags(x, y, z);
        if (is_boundary(id)) {
          const auto b = table(id);
          r = b.rho;
          vx = b.ux;
          vy = b.uy;
          vz = b.uz;
        } else {
          double drho = 0.0, jx = 0.0, jy = 0.0, jz = 0.0;
          LATTIFLOW_UNROLL
          for (int i = 0; i < S::Q; ++i) {
            const double gi = g(x, y, z, i);
            drho += gi;
            jx += gi * S::cx(i);
            jy += gi * S::cy(i);
            jz += gi * S::cz(i);
          }
          r = 1.0 + drho;
          double fx, fy, fz;
          forcing.at(x, y, z, fx, fy, fz);
          if (id >= kFirstPorousId) {
            const auto e = table(id);
            const double j[3] = {jx, jy, jz}, Fb[3] = {fx, fy, fz};
            double uu[3], F[3];
            porous_flow(r, j, Fb, double(e.porosity), nu * double(e.inv_k), double(e.fe), uu, F);
            vx = uu[0];
            vy = uu[1];
            vz = uu[2];
          } else {
            vx = (jx + 0.5 * fx) / r;
            vy = (jy + 0.5 * fy) / r;
            vz = (jz + 0.5 * fz) / r;
          }
        }
        if (want_rho) rho(x, y, z) = r;
        if (want_u) {
          u(0, x, y, z) = vx;
          u(1, x, y, z) = vy;
          if constexpr (S::dim == 3) u(2, x, y, z) = vz;
        }
      });
}

// Sum of the shifted populations over fluid cells, accumulated in double.
// Fluid mass = fluid cells + this (since sum_i w_i = 1).
template <class S, class Exec, class FView, class FlagView>
double sum_shifted(const FView& g, const FlagView& flags) {
  using Layout = typename FView::array_layout;
  const int nx = g.extent(0), ny = g.extent(1), nz = g.extent(2);
  double total = 0.0;
  Kokkos::parallel_reduce(
      "lattiflow::total_mass", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, nx * ny * nz),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        LATTIFLOW_UNROLL
        for (int i = 0; i < S::Q; ++i) acc += double(g(x, y, z, i));
      },
      total);
  return total;
}

// Hydrodynamic force and torque on the cells with boundary id `id` by
// momentum exchange: every link from a fluid cell x along c_k into such a
// cell transfers c_k (f*_k(x) + f_i(x)) per step, with f_i (i = opp(k)) the
// population bounced back into x (interpolated where link fractions exist).
// The torque arm is the wall point x + q c_k relative to `centre`.
template <class S, class Real, class FView, class FlagView, class TableView, class LinkIdx,
          class LinkQ>
struct MomentumExchange {
  using value_type = double[];
  using size_type = int;
  using Layout = typename FView::array_layout;
  int value_count = 6;
  FView g;
  FlagView flags;
  TableView table;
  LinkIdx link_row;
  LinkQ link_q;
  CellId id;
  int nx, ny, nz;
  double centre[3];

  KOKKOS_FUNCTION void init(value_type v) const {
    for (int k = 0; k < 6; ++k) v[k] = 0;
  }
  KOKKOS_FUNCTION void join(value_type dst, const value_type src) const {
    for (int k = 0; k < 6; ++k) dst[k] += src[k];
  }
  KOKKOS_FUNCTION void operator()(const index_t idx, value_type acc) const {
    int x, y, z;
    cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
    if (is_boundary(flags(x, y, z))) return;
    const int row = link_row.data() != nullptr ? link_row(x, y, z) : -1;
    const auto down = [&](int k, int& xs, int& ys, int& zs) {  // x + c_k
      xs = wrap(x + S::cx(k), nx);
      ys = wrap(y + S::cy(k), ny);
      zs = S::dim == 3 ? wrap(z + S::cz(k), nz) : 0;
    };
    const auto links = make_link_fns(
        [&](int k) { return row >= 0 ? double(link_q(row, k)) : -1.0; },
        [&](int k) {  // x - c_k
          return double(g(wrap(x - S::cx(k), nx), wrap(y - S::cy(k), ny),
                          S::dim == 3 ? wrap(z - S::cz(k), nz) : 0, k));
        },
        [&](int k) {
          return !is_boundary(flags(wrap(x - S::cx(k), nx), wrap(y - S::cy(k), ny),
                                    S::dim == 3 ? wrap(z - S::cz(k), nz) : 0));
        });
    for (int k = 1; k < S::Q; ++k) {
      int xs, ys, zs;
      down(k, xs, ys, zs);
      if (flags(xs, ys, zs) != id) continue;
      const int i = S::opp(k);
      const auto b = table(id);
      const double gk = g(x, y, z, k), gi = g(x, y, z, i);
      const double cu_w = S::cx(i) * double(b.ux) + S::cy(i) * double(b.uy) + S::cz(i) * double(b.uz);
      const double plain = gk + 6.0 * S::w(i) * double(b.rho) * cu_w;
      const double back = interpolated_bb<double>(links, k, i, gk, gi, plain);
      const double m = gk + back + 2.0 * S::w(k);  // f*_k + f_i (shifted: + 2 w)
      const double c[3] = {double(S::cx(k)), double(S::cy(k)), double(S::cz(k))};
      const double q = row >= 0 && link_q(row, k) >= 0 ? double(link_q(row, k)) : 0.5;
      const double r[3] = {x + 0.5 + q * c[0] - centre[0], y + 0.5 + q * c[1] - centre[1],
                           (S::dim == 3 ? z + 0.5 + q * c[2] : 0.0) - centre[2]};
      for (int a = 0; a < 3; ++a) acc[a] += m * c[a];
      acc[3] += m * (r[1] * c[2] - r[2] * c[1]);
      acc[4] += m * (r[2] * c[0] - r[0] * c[2]);
      acc[5] += m * (r[0] * c[1] - r[1] * c[0]);
    }
  }
};

// Copy cell ids between a C-ordered view and the device-layout flag view.
template <class Exec, class Dst, class Src>
void copy_cells(const Dst& dst, const Src& src) {
  const int nx = dst.extent(0), ny = dst.extent(1), nz = dst.extent(2);
  Kokkos::parallel_for(
      "lattiflow::copy_cells",
      Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(const int x, const int y, const int z) { dst(x, y, z) = src(x, y, z); });
}

}  // namespace lattiflow::detail

#include "lattiflow/detail/ibm.hpp"  // needs is_boundary() and wrap() from above

namespace lattiflow::detail {

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

template <class S, class Exec, class Real>
class KokkosSolver final : public Solver {
  static_assert(std::is_same_v<Real, double> || std::is_same_v<Real, float>);

 public:
  // Scalar-transport lattice paired with the flow lattice.
  using SS = std::conditional_t<S::dim == 2, D2Q5, D3Q7>;
  using Mem = typename Exec::memory_space;
  using Layout = typename Exec::array_layout;
  using DeviceT = Kokkos::Device<Exec, Mem>;
  // Shifted populations g(x, y, z, i). Layout follows the backend: LayoutLeft
  // (x fastest, "structure of arrays") on GPUs, LayoutRight (i fastest) on CPUs.
  using FView = Kokkos::View<Real****, Layout, DeviceT>;
  using CView = Kokkos::View<Real***, Layout, DeviceT>;  // one value per cell
  using FlagView = Kokkos::View<CellId***, Layout, DeviceT>;
  using TableView = Kokkos::View<BcEntry<Real>*, DeviceT>;
  using ForcingT = Forcing<Real, CView>;
  using ScalarSetT = ScalarSet<SS, Real, FView, CView>;
  using LinkIdx = Kokkos::View<int***, Layout, DeviceT>;
  using LinkQ = Kokkos::View<float**, Kokkos::LayoutRight, DeviceT>;
  // Macroscopic fields: double, C order on every backend, so they copy
  // straight into the host std::vectors.
  using ScalarView = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;
  using VectorView = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;
  using HostScalar = Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using HostVector = Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using HostCells = Kokkos::View<CellId***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  KokkosSolver(const Config& cfg, Device resolved_device) : cfg_(cfg) {
    cfg_.device = resolved_device;
    cfg_.precision = std::is_same_v<Real, float> ? Precision::Single : Precision::Double;
    if (S::dim == 2) cfg_.nz = 1;
    if (cfg_.nx < 1 || cfg_.ny < 1 || cfg_.nz < 1)
      throw std::invalid_argument("lattiflow: grid size must be at least 1 in every direction");
    if (!(cfg_.tau > 0.5))
      throw std::invalid_argument("lattiflow: tau must be > 0.5 (got " + std::to_string(cfg_.tau) +
                                  ")");
    omega_ = Real(1.0 / cfg_.tau);
    const long long cells = 1LL * cfg_.nx * cfg_.ny * cfg_.nz;
    if (cells > INT_MAX)
      throw std::invalid_argument("lattiflow: grid has " + std::to_string(cells) +
                                  " cells; the limit per device is 2^31 - 1");
    cells_ = static_cast<index_t>(cells);
    fluid_cells_ = cells_;

    // Fail early with a clear message instead of a late CUDA error.
    const std::size_t need = memory_bytes(), avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error(
          "lattiflow: grid " + std::to_string(cfg_.nx) + "x" + std::to_string(cfg_.ny) + "x" +
          std::to_string(cfg_.nz) + " needs " + std::to_string(need / 1073741824.0) +
          " GiB but only " + std::to_string(avail / 1073741824.0) + " GiB is free on " +
          Exec::name() + ". Use a smaller grid or single precision.");

    try {
      const auto alloc = [&](const char* label) {
        return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                     cfg_.nx, cfg_.ny, cfg_.nz, S::Q);
      };
      g_ = alloc("lattiflow::g");
      g_next_ = alloc("lattiflow::g_next");
      flags_ = FlagView("lattiflow::cell_ids", cfg_.nx, cfg_.ny, cfg_.nz);  // zero = all fluid
    } catch (const std::exception& e) {
      throw std::runtime_error("lattiflow: could not allocate " +
                               std::to_string(memory_bytes() / 1073741824.0) +
                               " GiB for the populations on " + std::string(Exec::name()) +
                               ". Use a smaller grid.\nKokkos said: " + e.what());
    }
    table_ = TableView("lattiflow::boundaries", kMaxBoundaryIds);
    table_host_ = Kokkos::create_mirror_view(table_);
    set_uniform(1.0, 0.0, 0.0, 0.0);
  }

  // ---- description -------------------------------------------------------
  const Config& config() const override { return cfg_; }
  int dim() const override { return S::dim; }
  int q() const override { return S::Q; }
  std::array<int, 3> shape() const override { return {cfg_.nx, cfg_.ny, cfg_.nz}; }
  long long num_cells() const override { return cells_; }
  std::string backend() const override { return Exec::name(); }
  double viscosity() const override { return (cfg_.tau - 0.5) / 3.0; }
  std::size_t memory_bytes() const override {
    return std::size_t(2) * std::size_t(cells_) * S::Q * sizeof(Real) + std::size_t(cells_) +
           scalars_.size() * scalar_bytes();
  }

  // ---- initial state -----------------------------------------------------
  void set_uniform(double rho, double ux, double uy, double uz) override {
    if (S::dim == 2) uz = 0.0;
    fill_uniform<S, Exec>(g_, g_next_, rho, ux, uy, uz);
    Kokkos::fence();
    time_step_ = 0;
  }

  void set_fields(const std::vector<double>& rho, const std::vector<double>& u) override {
    const std::size_t n = std::size_t(cells_);
    if (rho.size() != n)
      throw std::invalid_argument("lattiflow::set_fields: rho has " + std::to_string(rho.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(n));
    if (u.size() != n * S::dim)
      throw std::invalid_argument("lattiflow::set_fields: u has " + std::to_string(u.size()) +
                                  " values, expected dim*nx*ny*nz = " +
                                  std::to_string(n * S::dim));
    // const_cast is safe: the host views are only read from.
    HostScalar h_rho(const_cast<double*>(rho.data()), cfg_.nx, cfg_.ny, cfg_.nz);
    HostVector h_u(const_cast<double*>(u.data()), S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
    auto d_rho = Kokkos::create_mirror_view_and_copy(Mem(), h_rho);
    auto d_u = Kokkos::create_mirror_view_and_copy(Mem(), h_u);
    fill_from_fields<S, Exec>(g_, g_next_, d_rho, d_u);
    Kokkos::fence();
    time_step_ = 0;
  }

  // ---- geometry, boundaries and forcing -----------------------------------
  CellId add_boundary(const Boundary& b) override {
    if (next_id_ >= kFirstPorousId)
      throw std::runtime_error("lattiflow: at most " + std::to_string(kFirstPorousId - 1) +
                               " boundary ids can be registered");
    const CellId id = static_cast<CellId>(next_id_++);
    update_boundary(id, b);
    return id;
  }

  void update_boundary(CellId id, const Boundary& b) override {
    if (id == kFluid || id >= next_id_)
      throw std::invalid_argument("lattiflow::update_boundary: id " + std::to_string(int(id)) +
                                  " was not returned by add_boundary()");
    table_host_(id) = make_bc_entry<Real>(b, S::dim);
    Kokkos::deep_copy(table_, table_host_);
  }

  CellId add_porous(const PorousZone& z) override {
    if (next_porous_ >= kMaxBoundaryIds)
      throw std::runtime_error("lattiflow: at most " + std::to_string(256 - kFirstPorousId) +
                               " porous zones can be registered");
    const CellId id = static_cast<CellId>(next_porous_++);
    update_porous(id, z);
    return id;
  }

  void update_porous(CellId id, const PorousZone& z) override {
    if (id < kFirstPorousId || id >= next_porous_)
      throw std::invalid_argument("lattiflow::update_porous: id " + std::to_string(int(id)) +
                                  " was not returned by add_porous()");
    table_host_(id) = make_porous_entry<Real>(z);
    Kokkos::deep_copy(table_, table_host_);
  }

  // ---- bodies -----------------------------------------------------------------
  CellId add_geometry(const Mesh& mesh, const GeometryOptions& o) override {
    if (S::dim != 3)
      throw std::invalid_argument("lattiflow::add_geometry: a Mesh needs a 3D lattice (use a "
                                  "Polygon in 2D)");
    auto r = detail::rasterize(mesh, o.placement, {cfg_.nx, cfg_.ny, cfg_.nz}, dirs());
    if (uses_ibm(o)) return add_ibm_body(make_markers(mesh, o.placement, kIbmSpacing, kIbmRetraction), r, o);
    return add_body(r, o);
  }

  CellId add_geometry(const Polygon& polygon, const GeometryOptions& o) override {
    if (S::dim != 2)
      throw std::invalid_argument("lattiflow::add_geometry: a Polygon needs a 2D lattice (use a "
                                  "Mesh in 3D)");
    auto r = detail::rasterize(polygon, o.placement, {cfg_.nx, cfg_.ny, cfg_.nz}, dirs());
    if (uses_ibm(o)) return add_ibm_body(make_markers(polygon, o.placement, kIbmSpacing, kIbmRetraction), r, o);
    return add_body(r, o);
  }

  void set_body_motion(CellId id, std::array<double, 3> velocity,
                       std::array<double, 3> angular_velocity) override {
    IbmBody& b = ibm_body(id, "set_body_motion");
    set_motion(b.s, velocity, angular_velocity);
  }

  std::array<double, 3> body_position(CellId id) const override {
    for (const IbmBody& b : ibm_)
      if (b.id == id) return {b.s.c[0], b.s.c[1], b.s.c[2]};
    throw std::invalid_argument("lattiflow::body_position: id " + std::to_string(int(id)) +
                                " is not a body added with the immersed boundary method");
  }

  std::array<double, 6> boundary_force(CellId id, std::array<double, 3> centre) const override {
    for (std::size_t b = 0; b < ibm_.size(); ++b)
      if (ibm_[b].id == id) return ibm_force(int(b), centre);
    if (!is_boundary(id) || id >= next_id_)
      throw std::invalid_argument("lattiflow::boundary_force: id " + std::to_string(int(id)) +
                                  " is not a registered boundary");
    using Fn = MomentumExchange<S, Real, FView, FlagView, TableView, LinkIdx, LinkQ>;
    Fn fn{6, g_, flags_, table_, link_row_, link_q_, id, cfg_.nx, cfg_.ny, cfg_.nz,
          {centre[0], centre[1], centre[2]}};
    std::array<double, 6> out{};
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> res(out.data(),
                                                                                          6);
    Kokkos::parallel_reduce("lattiflow::momentum_exchange",
                            Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_), fn,
                            res);
    Kokkos::fence();
    return out;
  }

  void set_geometry(const std::vector<CellId>& ids) override {
    if (ids.size() != std::size_t(cells_))
      throw std::invalid_argument("lattiflow::set_geometry: got " + std::to_string(ids.size()) +
                                  " ids, expected nx*ny*nz = " + std::to_string(cells_));
    long long fluid = 0, special = 0;
    for (CellId id : ids) {
      if (id != kFluid) ++special;
      if (!is_boundary(id)) ++fluid;  // porous cells hold fluid too
      if ((is_boundary(id) && id >= next_id_) || (id >= kFirstPorousId && id >= next_porous_))
        throw std::invalid_argument("lattiflow::set_geometry: id " + std::to_string(int(id)) +
                                    " was not registered with add_boundary() / add_porous()");
    }
    ids_host_ = ids;
    link_rows_.clear();  // bodies added with add_geometry() are replaced too
    link_qs_.clear();
    link_row_ = LinkIdx();
    link_q_ = LinkQ();
    ibm_.clear();
    upload_markers({}, {}, {});
    upload_ids();
    Kokkos::fence();
    fluid_cells_ = fluid;
    has_boundaries_ = special > 0;  // boundaries or porous zones: general kernel
  }

  std::vector<CellId> geometry() const override {
    std::vector<CellId> out(static_cast<std::size_t>(cells_));
    Kokkos::View<CellId***, Kokkos::LayoutRight, DeviceT> d("lattiflow::ids_c", cfg_.nx, cfg_.ny,
                                                             cfg_.nz);
    copy_cells<Exec>(d, flags_);
    Kokkos::fence();
    Kokkos::deep_copy(HostCells(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
    return out;
  }

  long long num_fluid_cells() const override { return fluid_cells_; }

  void set_body_force(double fx, double fy, double fz) override {
    force_[0] = fx;
    force_[1] = fy;
    force_[2] = S::dim == 3 ? fz : 0.0;
  }

  // ---- scalars -------------------------------------------------------------
  int add_scalar(double diffusivity) override {
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
    if (int(scalars_.size()) >= kMaxScalars)
      throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                               " scalars are supported");
    const std::size_t need = scalar_bytes();
    const std::size_t avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error("lattiflow::add_scalar: needs " + std::to_string(need / 1073741824.0) +
                               " GiB but only " + std::to_string(avail / 1073741824.0) +
                               " GiB is free on " + Exec::name());
    const auto alloc = [&](const char* label, int n4) {
      return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cfg_.nx,
                   cfg_.ny, cfg_.nz, n4);
    };
    ScalarField f;
    f.h = alloc("lattiflow::h", SS::Q);
    f.h_next = alloc("lattiflow::h_next", SS::Q);
    f.c = CView("lattiflow::c", cfg_.nx, cfg_.ny, cfg_.nz);
    f.diffusivity = diffusivity;
    f.omega = Real(1.0 / (diffusivity / SS::cs2 + 0.5));
    scalars_.push_back(f);
    const int s = int(scalars_.size()) - 1;
    set_scalar_uniform(0.0, s);
    return s;
  }

  int num_scalars() const override { return int(scalars_.size()); }
  double scalar_diffusivity(int s) const override {
    return field(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override {
    ScalarField& f = field(s, "set_scalar_uniform");
    f.c_ref = value;
    fill_scalar<S, SS, Exec>(f.h, f.h_next, f.c, g_, ScalarView(), value, force_,
                             f.c_ref);
    Kokkos::fence();
  }

  void set_scalar(const std::vector<double>& values, int s) override {
    ScalarField& f = field(s, "set_scalar");
    if (values.size() != std::size_t(cells_))
      throw std::invalid_argument("lattiflow::set_scalar: got " + std::to_string(values.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(cells_));
    double sum = 0.0;
    for (double v : values) sum += v;
    f.c_ref = sum / double(values.size());
    HostScalar hv(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    fill_scalar<S, SS, Exec>(f.h, f.h_next, f.c, g_, dv, 0.0, force_, f.c_ref);
    Kokkos::fence();
  }

  std::vector<double> scalar(int s) const override {
    const ScalarField& f = field(s, "scalar");
    std::vector<double> out(static_cast<std::size_t>(cells_));
    ScalarView d("lattiflow::scalar", cfg_.nx, cfg_.ny, cfg_.nz);
    compute_scalar<SS, Exec>(f.h, flags_, table_, d, f.c_ref, s);
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
    return out;
  }

  double total_scalar(int s) const override {
    const ScalarField& f = field(s, "total_scalar");
    return double(fluid_cells_) * f.c_ref + sum_shifted<SS, Exec>(f.h, flags_);
  }

  // ---- buoyancy --------------------------------------------------------------
  void set_gravity(double gx, double gy, double gz) override {
    gravity_[0] = gx;
    gravity_[1] = gy;
    gravity_[2] = S::dim == 3 ? gz : 0.0;
  }

  void set_buoyancy(int s, double expansion, double reference) override {
    ScalarField& f = field(s, "set_buoyancy");
    f.expansion = expansion;
    f.reference = reference;
    // The stored per-cell value is only kept up to date for buoyant scalars:
    // refresh it from the populations.
    compute_scalar<SS, Exec>(f.h, flags_, table_, f.c, f.c_ref, s);
    Kokkos::fence();
  }

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    const bool general = has_boundaries_ || !scalars_.empty() || !ibm_.empty() ||
                         force_[0] != 0.0 || force_[1] != 0.0 || force_[2] != 0.0;
    Kokkos::fence();
    Kokkos::Timer timer;
    if (!scalars_.empty())
      run_kernel<true, true>(steps);
    else if (general)
      run_kernel<true, false>(steps);
    else
      run_kernel<false, false>(steps);
    Kokkos::fence();
    last_seconds_ = timer.seconds();
    last_mlups_ = (steps > 0 && last_seconds_ > 0)
                      ? double(fluid_cells_) * steps / last_seconds_ / 1.0e6
                      : 0.0;
    time_step_ += steps;
  }

  long long time_step() const override { return time_step_; }

  // ---- results -----------------------------------------------------------
  std::vector<double> density() const override {
    std::vector<double> out(static_cast<std::size_t>(cells_));
    ScalarView d_rho("lattiflow::rho", cfg_.nx, cfg_.ny, cfg_.nz);
    compute_moments<S, Exec>(g_, flags_, table_, forcing(), d_rho, VectorView(), viscosity());
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d_rho);
    return out;
  }

  std::vector<double> velocity() const override {
    std::vector<double> out(static_cast<std::size_t>(cells_) * S::dim);
    VectorView d_u("lattiflow::u", S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
    compute_moments<S, Exec>(g_, flags_, table_, forcing(), ScalarView(), d_u, viscosity());
    Kokkos::deep_copy(HostVector(out.data(), S::dim, cfg_.nx, cfg_.ny, cfg_.nz), d_u);
    return out;
  }

  double total_mass() const override {
    return double(fluid_cells_) + sum_shifted<S, Exec>(g_, flags_);
  }

  // ---- performance -------------------------------------------------------
  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

 private:
  // Lattice directions for the link fractions.
  static detail::Directions dirs() {
    detail::Directions d;
    d.q = S::Q;
    for (int i = 0; i < S::Q; ++i) d.c.push_back({S::cx(i), S::cy(i), S::cz(i)});
    return d;
  }

  // Mark a rasterised body as a new wall id; with interpolated bounce-back,
  // record the link fractions of the fluid cells next to it.
  CellId add_body(const detail::Raster& r, const GeometryOptions& o) {
    if (r.inside.empty())
      throw std::invalid_argument("lattiflow::add_geometry: the body covers no cell centre (check "
                                  "its placement and size)");
    const CellId id = add_boundary({BoundaryType::Wall});
    if (ids_host_.empty()) ids_host_.assign(std::size_t(cells_), kFluid);
    for (std::int64_t c : r.inside) ids_host_[std::size_t(c)] = id;
    if (o.method != WallMethod::Staircase) {  // Auto / Interpolated for a static body
      for (const auto& L : r.links) {
        if (is_boundary(ids_host_[std::size_t(L.cell)])) continue;
        auto [it, added] = link_rows_.try_emplace(L.cell, int(link_qs_.size()));
        if (added) {
          link_qs_.emplace_back();
          link_qs_.back().fill(-1.0f);
        }
        link_qs_[it->second][L.dir] = L.q;
      }
    }
    long long fluid = 0, special = 0;
    for (CellId c : ids_host_) {
      if (c != kFluid) ++special;
      if (!is_boundary(c)) ++fluid;
    }
    fluid_cells_ = fluid;
    has_boundaries_ = special > 0;
    upload_ids();
    upload_links();
    return id;
  }

  void upload_ids() {
    HostCells h(ids_host_.data(), cfg_.nx, cfg_.ny, cfg_.nz);
    auto d = Kokkos::create_mirror_view_and_copy(Mem(), h);  // C order on the device
    copy_cells<Exec>(flags_, d);                             // -> device layout
    Kokkos::fence();
  }

  void upload_links() {
    if (link_qs_.empty()) return;
    std::vector<int> rows(std::size_t(cells_), -1);
    for (const auto& [cell, row] : link_rows_) rows[std::size_t(cell)] = row;
    Kokkos::View<int***, Kokkos::LayoutRight, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        hr(rows.data(), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dr = Kokkos::create_mirror_view_and_copy(Mem(), hr);
    link_row_ = LinkIdx("lattiflow::link_row", cfg_.nx, cfg_.ny, cfg_.nz);
    copy_cells<Exec>(link_row_, dr);
    link_q_ = LinkQ("lattiflow::link_q", link_qs_.size(), S::Q);
    auto hq = Kokkos::create_mirror_view(link_q_);
    for (std::size_t r = 0; r < link_qs_.size(); ++r)
      for (int i = 0; i < S::Q; ++i) hq(r, i) = link_qs_[r][i];
    Kokkos::deep_copy(link_q_, hq);
    Kokkos::fence();
  }

  struct ScalarField {
    FView h, h_next;
    CView c;  // value per cell, kept up to date for buoyant scalars
    double diffusivity = 0.0;
    double c_ref = 0.0;  // shift of the populations (mean of the initial field)
    double expansion = 0.0, reference = 0.0;
    Real omega = 1;
  };

  // Body force + buoyancy as passed to the kernels.
  ForcingT forcing() const {
    ForcingT F;
    double f[3] = {force_[0], force_[1], force_[2]};
    const bool gravity = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
    for (int s = 0; gravity && s < int(scalars_.size()); ++s) {
      const ScalarField& sf = scalars_[s];
      if (sf.expansion == 0.0) continue;
      F.n = s + 1;
      for (int k = 0; k < 3; ++k) {
        const double b = -gravity_[k] * sf.expansion;  // F += b (C - C0)
        F.b[s][k] = Real(b);
        f[k] -= b * sf.reference;
      }
    }
    for (int s = 0; s < F.n; ++s) F.c[s] = scalars_[s].c;
    for (int k = 0; k < 3; ++k) F.f[k] = Real(f[k]);
    if (!ibm_.empty()) {
      F.ibm = true;
      for (int k = 0; k < 3; ++k) F.ib[k] = ib_field_[k];
    }
    return F;
  }

  // One kernel per time step updates the flow and every scalar.
  template <bool General, bool Scalars>
  void run_kernel(int steps) {
    using Kernel = StreamCollide<S, Real, FView, FlagView, TableView, ForcingT, ScalarSetT,
                                 LinkIdx, LinkQ, General, Scalars>;
    const Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> policy(0, cells_);
    const ForcingT F = forcing();
    ScalarSetT set;
    set.n = int(scalars_.size());
    for (int s = 0; s < set.n; ++s) {
      set.omega[s] = scalars_[s].omega;
      set.c_ref[s] = Real(scalars_[s].c_ref);
      if (s < F.n) set.c_out[s] = scalars_[s].c;  // only buoyant scalars need C stored
    }
    for (int step = 0; step < steps; ++step) {
      for (int s = 0; s < set.n; ++s) {
        set.h_in[s] = scalars_[s].h;
        set.h_out[s] = scalars_[s].h_next;
      }
      if (!ibm_.empty()) ibm_forcing(F);
      Kokkos::parallel_for(
          "lattiflow::stream_collide", policy,
          Kernel{g_, g_next_, flags_, table_, F, set, link_row_, link_q_, omega_, cfg_.nx, cfg_.ny,
                 cfg_.nz});
      std::swap(g_, g_next_);
      for (auto& sf : scalars_) std::swap(sf.h, sf.h_next);
      if (!ibm_.empty()) ibm_move();
    }
  }

  // ---- immersed boundary method -------------------------------------------
  using MView = Kokkos::View<double* [3], Kokkos::LayoutRight, DeviceT>;
  using WView = Kokkos::View<double*, DeviceT>;
  using IView = Kokkos::View<int*, DeviceT>;
  using BView = Kokkos::View<BodyState*, DeviceT>;

  struct IbmBody {
    CellId id;
    BodyState s;
    double volume;        // enclosed volume (cells)
    double radius;        // largest distance of a marker from the centre
    double v_last[3];     // velocity in the previous step
    double inertia[3];    // volume * change of velocity in the last step
  };

  static bool moving(const GeometryOptions& o) {
    for (int a = 0; a < 3; ++a)
      if (o.velocity[a] != 0.0 || o.angular_velocity[a] != 0.0) return true;
    return false;
  }

  static bool uses_ibm(const GeometryOptions& o) {
    if (o.method == WallMethod::IBM) return true;
    if (!moving(o)) return false;
    if (o.method == WallMethod::Auto) return true;
    throw std::invalid_argument("lattiflow::add_geometry: a moving body needs WallMethod::IBM (or "
                                "Auto)");
  }

  static void set_motion(BodyState& s, std::array<double, 3> v, std::array<double, 3> w) {
    for (int a = 0; a < 3; ++a) {
      s.V[a] = (S::dim == 2 && a == 2) ? 0.0 : v[a];
      s.W[a] = (S::dim == 2 && a < 2) ? 0.0 : w[a];
    }
    step_rotation(s);
  }

  IbmBody& ibm_body(CellId id, const char* what) {
    for (auto& b : ibm_)
      if (b.id == id) return b;
    throw std::invalid_argument(std::string("lattiflow::") + what + ": id " + std::to_string(int(id)) +
                                " is not a body added with the immersed boundary method");
  }

  CellId add_ibm_body(const MarkerSet& ms, const detail::Raster& r, const GeometryOptions& o) {
    if (ms.pos.empty()) throw std::invalid_argument("lattiflow::add_geometry: the body has no surface");
    // current markers of the other bodies (they may have moved)
    std::vector<std::array<double, 3>> pos;
    std::vector<double> w;
    std::vector<int> body;
    if (ib_pos_.extent(0) > 0) {
      auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_pos_);
      auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_w_);
      auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_body_);
      for (std::size_t m = 0; m < hp.extent(0); ++m) {
        pos.push_back({hp(m, 0), hp(m, 1), hp(m, 2)});
        w.push_back(hw(m));
        body.push_back(hb(m));
      }
    }
    IbmBody b{};
    b.id = add_boundary({BoundaryType::Wall});  // an id only: no cell is marked
    double area = 0;
    for (std::size_t m = 0; m < ms.pos.size(); ++m) {
      area += ms.weight[m];
      for (int a = 0; a < 3; ++a) b.s.c[a] += ms.weight[m] * ms.pos[m][a];
      pos.push_back(ms.pos[m]);
      w.push_back(ms.weight[m]);
      body.push_back(int(ibm_.size()));
    }
    for (int a = 0; a < 3; ++a) b.s.c[a] /= area;
    for (const auto& p : ms.pos)
      b.radius = std::max(b.radius, std::hypot(p[0] - b.s.c[0], p[1] - b.s.c[1],
                                               S::dim == 3 ? p[2] - b.s.c[2] : 0.0));
    set_motion(b.s, o.velocity, o.angular_velocity);
    b.volume = double(r.inside.size());
    for (int a = 0; a < 3; ++a) b.v_last[a] = b.s.V[a];
    ibm_.push_back(b);
    upload_markers(pos, w, body);
    return b.id;
  }

  void upload_markers(const std::vector<std::array<double, 3>>& pos, const std::vector<double>& w,
                      const std::vector<int>& body) {
    const std::size_t n = pos.size();
    ib_pos_ = MView("lattiflow::ibm_pos", n);
    ib_pos_used_ = MView("lattiflow::ibm_pos_used", n);
    ib_force_ = MView("lattiflow::ibm_force", n);
    ib_dforce_ = MView("lattiflow::ibm_dforce", n);
    ib_w_ = WView("lattiflow::ibm_weight", n);
    ib_body_ = IView("lattiflow::ibm_body", n);
    ib_state_ = BView("lattiflow::ibm_state", ibm_.size());
    ib_state_host_ = Kokkos::create_mirror_view(ib_state_);
    if (n == 0) {
      for (auto& f : ib_field_) f = CView();
      ib_mom_ = FView();
      return;
    }
    auto hp = Kokkos::create_mirror_view(ib_pos_);
    auto hw = Kokkos::create_mirror_view(ib_w_);
    auto hb = Kokkos::create_mirror_view(ib_body_);
    for (std::size_t m = 0; m < n; ++m) {
      for (int a = 0; a < 3; ++a) hp(m, a) = pos[m][a];
      hw(m) = w[m];
      hb(m) = body[m];
    }
    Kokkos::deep_copy(ib_pos_, hp);
    Kokkos::deep_copy(ib_pos_used_, hp);
    Kokkos::deep_copy(ib_w_, hw);
    Kokkos::deep_copy(ib_body_, hb);
    if (ib_field_[0].extent(0) == 0) {
      for (auto& f : ib_field_) f = CView("lattiflow::ibm_field", cfg_.nx, cfg_.ny, cfg_.nz);
      ib_mom_ = FView("lattiflow::ibm_moments", cfg_.nx, cfg_.ny, cfg_.nz, 4);
    }
  }

  // IBM force field for this step (F carries the field views).
  void ibm_forcing(const ForcingT& F) {
    for (std::size_t b = 0; b < ibm_.size(); ++b) {
      IbmBody& body = ibm_[b];
      ib_state_host_(b) = body.s;
      for (int a = 0; a < 3; ++a) {
        body.inertia[a] = body.volume * (body.s.V[a] - body.v_last[a]);
        body.v_last[a] = body.s.V[a];
      }
    }
    Kokkos::deep_copy(ib_state_, ib_state_host_);
    for (auto& f : ib_field_) Kokkos::deep_copy(f, Real(0));
    Kokkos::deep_copy(ib_force_, 0.0);
    // moments without the IBM force in a box around each body
    ForcingT other = F;
    other.ibm = false;
    using Moments = IbmMoments<S, Real, FView, FlagView, ForcingT, FView>;
    const int n[3] = {cfg_.nx, cfg_.ny, cfg_.nz};
    for (const IbmBody& body : ibm_) {
      int lo[3], size[3] = {1, 1, 1};
      for (int a = 0; a < S::dim; ++a) {
        lo[a] = int(std::floor(body.s.c[a] - body.radius)) - 3;
        size[a] = std::min(n[a], int(std::ceil(body.s.c[a] + body.radius)) + 4 - lo[a]);
      }
      if (S::dim == 2) lo[2] = 0;
      Kokkos::parallel_for("lattiflow::ibm_moments",
                           Kokkos::RangePolicy<Exec>(0, size[0] * size[1] * size[2]),
                           Moments{g_, flags_, other, ib_mom_, lo[0], lo[1], lo[2], size[0],
                                   size[1], cfg_.nx, cfg_.ny, cfg_.nz});
    }
    const Kokkos::RangePolicy<Exec> markers(0, int(ib_pos_.extent(0)));
    using Interp = IbmInterpolate<S::dim, FView, CView, MView, IView, BView>;
    using Spread = IbmSpread<S::dim, Real, MView, WView, CView>;
    for (int it = 0; it < kIbmIterations; ++it) {
      Kokkos::parallel_for("lattiflow::ibm_interpolate", markers,
                           Interp{ib_mom_, ib_field_[0], ib_field_[1], ib_field_[2], ib_pos_,
                                  ib_body_, ib_state_, ib_force_, ib_dforce_, cfg_.nx, cfg_.ny,
                                  cfg_.nz});
      Kokkos::parallel_for("lattiflow::ibm_spread", markers,
                           Spread{ib_pos_, ib_dforce_, ib_w_, ib_field_[0], ib_field_[1],
                                  ib_field_[2], cfg_.nx, cfg_.ny, cfg_.nz});
    }
  }

  // Move markers and centres over the step just taken; keep the positions
  // the forces were computed at for boundary_force().
  void ibm_move() {
    Kokkos::deep_copy(ib_pos_used_, ib_pos_);
    Kokkos::parallel_for("lattiflow::ibm_move", Kokkos::RangePolicy<Exec>(0, int(ib_pos_.extent(0))),
                         IbmMove<MView, IView, BView>{ib_pos_, ib_body_, ib_state_});
    for (auto& b : ibm_)
      for (int a = 0; a < 3; ++a) b.s.c[a] += b.s.V[a];
  }

  std::array<double, 6> ibm_force(int b, std::array<double, 3> centre) const {
    auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_pos_used_);
    auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_force_);
    auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_w_);
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_body_);
    std::array<double, 6> out{};
    for (std::size_t m = 0; m < hp.extent(0); ++m) {
      if (hb(m) != b) continue;
      double f[3], r[3];
      for (int a = 0; a < 3; ++a) {
        f[a] = -hf(m, a) * hw(m);
        r[a] = hp(m, a) - centre[a];
        out[a] += f[a];
      }
      out[3] += r[1] * f[2] - r[2] * f[1];
      out[4] += r[2] * f[0] - r[0] * f[2];
      out[5] += r[0] * f[1] - r[1] * f[0];
    }
    for (int a = 0; a < 3; ++a) out[a] += ibm_[b].inertia[a];
    return out;
  }

  std::size_t scalar_bytes() const { return std::size_t(cells_) * (2 * SS::Q + 1) * sizeof(Real); }

  ScalarField& field(int s, const char* what) {
    return const_cast<ScalarField&>(std::as_const(*this).field(s, what));
  }
  const ScalarField& field(int s, const char* what) const {
    if (scalars_.empty())
      throw std::logic_error(std::string("lattiflow::") + what +
                             ": call add_scalar(diffusivity) first");
    if (s < 0 || s >= int(scalars_.size()))
      throw std::out_of_range(std::string("lattiflow::") + what + ": scalar index " +
                              std::to_string(s) + " out of range (have " +
                              std::to_string(scalars_.size()) + ")");
    return scalars_[s];
  }

  Config cfg_;
  Real omega_ = 1;
  index_t cells_ = 0;
  long long fluid_cells_ = 0;
  FView g_, g_next_;
  FlagView flags_;
  TableView table_;
  typename TableView::host_mirror_type table_host_;
  int next_id_ = 1;
  int next_porous_ = kFirstPorousId;
  // Geometry on the host (C order) and interpolated bounce-back link
  // fractions of the bodies added with add_geometry().
  std::vector<CellId> ids_host_;
  std::map<std::int64_t, int> link_rows_;          // cell -> row
  std::vector<std::array<float, S::Q>> link_qs_;  // row -> q per direction (-1: none)
  LinkIdx link_row_;
  LinkQ link_q_;
  // Immersed-boundary bodies, their markers and the IBM force field.
  std::vector<IbmBody> ibm_;
  MView ib_pos_, ib_pos_used_, ib_force_, ib_dforce_;
  WView ib_w_;
  IView ib_body_;
  BView ib_state_;
  typename BView::host_mirror_type ib_state_host_;
  CView ib_field_[3];
  FView ib_mom_;  // (x, y, z, 4): rho and velocity without the IBM force
  bool has_boundaries_ = false;
  double force_[3] = {0.0, 0.0, 0.0};
  double gravity_[3] = {0.0, 0.0, 0.0};
  std::vector<ScalarField> scalars_;
  long long time_step_ = 0;
  double last_seconds_ = 0.0;
  double last_mlups_ = 0.0;
};

}  // namespace lattiflow::detail
