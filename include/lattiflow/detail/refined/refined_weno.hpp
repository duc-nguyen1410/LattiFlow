// Finite-volume scalars (every ScalarScheme but Lattice) on a refined grid
// (docs/algorithms/weno_scalar.md, "Refined grids"): the scheme of
// weno_scalar.hpp on the blocks of every level. The values have their own
// arrays with a halo of three cells, as wide as the WENO5 stencil; the blocks
// of the flow keep their one-cell halo.
//
//   FvShape ........ index arithmetic of a block with the three-cell halo
//   RefinedWeno .... the arrays and tables of all levels, and the time step (its
//                    kernels are in refined_weno_advance.hpp and refined_weno_bounds.hpp)
//
// The scalars of level L take one step per window of m flow steps of the level (m a power of
// two: at most 4, or 4 2^L if all of them have limited face values), in the last of them, when
// the mass flux of its links is complete, and before the finer level goes on. A window lasts at
// most as long as that of the coarser level.
// Times are in steps of level 0, from the start of its window; all windows are closed
// when that one is. Every level has the cell size 1 and the time
// step 1 in its own units, so the diffusivity of level L is 2^L D.
//
// With limited face values (fv_limited()) the bounds hold at the level faces too:
//   - a halo cell inside the coarser level differs little enough from the coarse cell around
//     it, now and at the start of the coarse window, that the fine cells cannot take more than it
//     has (FvBoundCoarse);
//   - no window ends within one of the coarser level, whose values would have to be extrapolated;
//   - a coarse step makes its first stage with the flux of the fine cells at the start of the
//     window (FvFirstFlux), and the finer level interpolates between the start and these values.
//     The second stage is made in finish(), when the finer level has moved and what went through
//     its faces is known: both stages then take exactly that. A window in parts (fv_parts) is made
//     again there as a whole.
// The other schemes with set_bounds() take the limiter of scalar_bounds.hpp, level by level after the
// window, from the finest one on (limit()); a window in parts they take with the limited face values.
//
// Eddy diffusivity (eddy_diffusivity.hpp): a face between two levels takes the eddy viscosity of
// the coarse cell on both sides, so that the coarse cell gives no more than its own steps allow.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/cell/fine_scalar.hpp"
#include "lattiflow/detail/cell/scalar_bounds.hpp"
#include "lattiflow/detail/cell/wall_flux.hpp"
#include "lattiflow/detail/cell/weno_scalar.hpp"

namespace lattiflow::detail {

constexpr int kFvHalo = 3;

template <int Dim, int B>
struct FvShape {
  static constexpr int p = B + 2 * kFvHalo;
  static constexpr int cells = Dim == 2 ? p * p : p * p * p;
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int index(int x, int y, int z) {
    return Dim == 2 ? (x + kFvHalo) + p * (y + kFvHalo)
                    : (x + kFvHalo) + p * ((y + kFvHalo) + p * (z + kFvHalo));
  }
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int stride(int a) {
    return a == 0 ? 1 : (a == 1 ? p : p * p);
  }
  // Offset of child c (bit a: + side of axis a) from the first fine cell.
  KOKKOS_FORCEINLINE_FUNCTION static constexpr int child(int c) {
    return (c & 1) + ((c >> 1) & 1) * p + ((c >> 2) & 1) * p * p;
  }
};

// Block-local position of cell p of FvShape.
template <int Dim, int B>
KOKKOS_FORCEINLINE_FUNCTION void fv_coords(int p, int& x, int& y, int& z) {
  constexpr int P = FvShape<Dim, B>::p;
  x = p % P - kFvHalo;
  y = (p / P) % P - kFvHalo;
  z = Dim == 3 ? p / (P * P) - kFvHalo : 0;
}

// Halo cell (p, b) fed by another level: from the coarse cell (q, qb), on its
// side `sub` (bit a: + side of axis a), or from the fine cells (q + child(c), qb).
struct FvLink {
  int p, b, q, qb, sub;
};
// Face of cell (p, b) towards another level: axis ax, side -1 or +1.
struct FvFace {
  int p, b, ax, side;
};

// The mean of the finer cells of a cell of the flow (CutBlock).
template <int Dim, int B, class FView>
struct CutMean {
  CutBlock<Dim, B> cut;
  FView v;
  KOKKOS_FUNCTION double operator()(int x, int y, int z, int b) const {
    double sum = 0;
    cut.each(x, y, z, b, [&](int part, const int(&c)[3]) { sum += double(v(FvShape<Dim, B>::index(c[0], c[1], c[2]), 0, part)); });
    return sum / cut.parts();
  }
};

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
class RefinedWeno {
 public:
  using Shape = FvShape<Dim, B>;
  using Block = BlockShape<Dim, B, Real>;
  using Device = typename FView::device_type;
  using FlagView = Kokkos::View<CellId**, Kokkos::LayoutLeft, Device>;
  using ListView = Kokkos::View<int**, Kokkos::LayoutLeft, Device>;
  using LinkView = Kokkos::View<FvLink*, Device>;
  using FaceView = Kokkos::View<FvFace*, Device>;
  using MeanView = Kokkos::View<double**, Kokkos::LayoutLeft, Device>;
  using SumView = Kokkos::View<double*, Device>;
  using PartView = Kokkos::View<Real*, Device>;
  using IndexView = Kokkos::View<int*, Device>;
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;

  struct Source {
    CView q, sig, tf;
    double rate = 0, g[3] = {0, 0, 0}, target = 0, rate_max = 0;  // rate_max: largest sig
  };

  // Values with what the interpolation between the levels needs.
  struct Field {
    ScalarScheme scheme = ScalarScheme::Weno5;
    double prandtl = 0;   // turbulent Prandtl number, 0: no eddy diffusivity
    ScalarScheme faces = scheme;  // face values in the last step: `scheme`, or Muscl (step())
    double lo = -std::numeric_limits<double>::infinity(), hi = -lo;  // set_bounds()
    FView anti;  // the A of scalar_bounds.hpp (cell, axis or Dim, block), as js; empty: no limiter
    FView now, old;       // at the end and at the start of the last step (have_last)
    MeanView mean, last;  // means of the finer level in the halo cells, at the start of the
    bool have_last = false;  // present and of the last step
    double D = 0;            // diffusivity on this level, and sources of the last step
    Source src;
    int open = 0;  // > 0: left to finish(), in so many parts; 1: only its second stage
    double near = 0.25, give = kFvSlope;  // limits for the finer level in the last step (FvBoundCoarse)
    bool means = false;  // the means of a scalar on finer cells, from take(): no steps of its own
  };
  struct Level {
    int nblocks = 0;
    NbrView nbr;
    FlagView flags;
    LinkView coarse, fine;             // halo cells fed by the coarser / finer level
    FaceView to_fine, to_coarse;       // faces towards the finer / coarser level
    std::map<int, Field> sc;           // finite-volume scalars
    std::map<int, SumView> out, in;    // their flux sums over to_fine / to_coarse
    int m = 1, done = 0;               // flow steps of the window, and those made of it
    // time of the values `now` and `old`, and of the means `last`
    double t_now = 0, t_old = -1, t_last = -1;
    Kokkos::View<bool*, Device> walls;  // whether a block has a boundary cell, halo included
    FView js;                          // mass that the links carried in the window through
                                       // the lower faces (cell, axis, block)
    MeanView r0, r1;                   // density at its start and end (cell, block)
    CView ex;                          // mass that left through the boundaries of the cell
    SumView jout, jin;                 // sums of js over to_fine / to_coarse
    IndexView first;                   // per face of to_fine: the first one at the same cell, with
    PartView dc, dj;                   // the scalar and the mass that finish() adds to the cell
    FView c1, c2;                      // RK stages (cell, 0, block)
    FView nut;                         // eddy viscosity (units of the level) added up over the steps
                                       // of the window, (cell, 0, block); or empty
    int eddy_steps() const { return done > 0 ? done : m; }  // that are in nut
    double nut_max = 0;                // largest value of nut at a face
    double eddy = 0;                   // largest eddy viscosity of a face, mean over a window, since
                                       // the windows were chosen; infinity: not known
    FView bc_u;                        // inlet profiles of the flow (one-cell halo), or empty

    std::int64_t history() const {  // for a checkpoint
      std::int64_t k = 0, bit = 1;
      for (const auto& [s, f] : sc) k += f.have_last ? bit << s : 0;
      return k;
    }
    void set_history(std::int64_t k) {
      for (auto& [s, f] : sc) f.have_last = ((k >> s) & 1) != 0;
    }
  };
  std::vector<Level> levels;
  FluxRecord* record = nullptr;  // of the solver, for record_walls()
  double volume = 1;             // of a cell, in cells of the flow

  FView values(const char* label, int nc, int nblocks) const {
    return FView(std::string(label), Shape::cells, nc, nblocks);
  }
  // bounded: scalars with the limiter of scalar_bounds.hpp
  static std::size_t bytes_per_block(int scalars, int bounded, bool eddy) {
    return std::size_t(Shape::cells) * ((2 * scalars + 2 + eddy) * sizeof(Real) + sizeof(CellId)) +
           std::size_t(Block::cells) * ((Dim + 1) * (1 + bounded) * sizeof(Real) + 2 * sizeof(double));
  }

  // Tables of every level. flag_at(L, b, x, y, z): id of an interior cell. solid: per level, the
  // blocks that are not made (LeftOut), or nothing.
  template <class FlagAt>
  void build(const std::array<int, 3>& nb, const std::vector<std::vector<std::array<int, 3>>>& coords,
             const std::vector<NbrView>& nbr, const FlagAt& flag_at, const std::vector<LeftOut>& solid = {}) {
    const int nlev = int(coords.size());
    levels.assign(nlev, Level{});
    std::vector<std::map<std::array<int, 3>, int>> index(nlev);
    for (int L = 0; L < nlev; ++L)
      for (int b = 0; b < int(coords[L].size()); ++b) index[L][coords[L][b]] = b;
    for (int L = 0; L < int(solid.size()); ++L)
      for (const auto& c : solid[L].places) index[L][c] = solid[L].block;
    const auto find = [&](int L, const std::array<int, 3>& g) {  // block of cell g, or -1
      if (L < 0 || L >= nlev) return -1;
      const auto it = index[L].find({g[0] / B, g[1] / B, Dim == 3 ? g[2] / B : 0});
      return it == index[L].end() ? -1 : it->second;
    };
    const auto local = [](const std::array<int, 3>& g) {
      return Shape::index(g[0] % B, g[1] % B, Dim == 3 ? g[2] % B : 0);
    };
    // halo cells: three layers at the faces, one at edges and corners
    std::vector<std::array<int, 4>> halo;
    const int zl = Dim == 3 ? kFvHalo : 0;
    for (int z = -zl; z < (Dim == 3 ? B + zl : 1); ++z)
      for (int y = -kFvHalo; y < B + kFvHalo; ++y)
        for (int x = -kFvHalo; x < B + kFvHalo; ++x) {
          const int c[3] = {x, y, z};
          int d[3] = {0, 0, 0}, out = 0, far = 0;
          for (int a = 0; a < Dim; ++a)
            if (c[a] < 0 || c[a] >= B) {
              d[a] = c[a] < 0 ? -1 : 1;
              ++out;
              far = std::max(far, c[a] < 0 ? -c[a] : c[a] - B + 1);
            }
          if (out == 1 || (out > 1 && far == 1))
            halo.push_back({x, y, z, (d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1)});
        }
    halo_ = ListView("lattiflow::fv_halo", halo.size(), 4);
    auto hh = Kokkos::create_mirror_view(halo_);
    for (std::size_t k = 0; k < halo.size(); ++k)
      for (int i = 0; i < 4; ++i) hh(k, i) = halo[k][i];
    Kokkos::deep_copy(halo_, hh);

    std::vector<std::vector<FvFace>> to_fine(nlev), to_coarse(nlev);
    for (int L = 0; L < nlev; ++L) {
      Level& l = levels[L];
      l.nblocks = int(coords[L].size());
      l.nbr = nbr[L];
      l.flags = FlagView("lattiflow::fv_ids", Shape::cells, l.nblocks);
      l.walls = Kokkos::View<bool*, Device>("lattiflow::fv_walls", l.nblocks);
      auto hf = Kokkos::create_mirror_view(l.flags);
      auto hw = Kokkos::create_mirror_view(l.walls);
      std::array<int, 3> n{};
      for (int a = 0; a < 3; ++a) n[a] = a < Dim ? (nb[a] * B) << L : 1;
      std::vector<FvLink> coarse, fine;
      for (int b = 0; b < l.nblocks; ++b) {
        const auto global = [&](int x, int y, int z) {
          const int c[3] = {x, y, z};
          std::array<int, 3> g{};
          for (int a = 0; a < Dim; ++a) g[a] = (coords[L][b][a] * B + c[a] + n[a]) % n[a];
          return g;
        };
        const auto id_of = [&](int M, int blk, const std::array<int, 3>& g) {
          return flag_at(M, blk, g[0] % B, g[1] % B, Dim == 3 ? g[2] % B : 0);
        };
        for (int z = 0; z < (Dim == 3 ? B : 1); ++z)
          for (int y = 0; y < B; ++y)
            for (int x = 0; x < B; ++x) hf(Shape::index(x, y, z), b) = flag_at(L, b, x, y, z);
        for (const auto& h : halo) {
          const std::array<int, 3> g = global(h[0], h[1], h[2]);
          const std::array<int, 3> gc = {g[0] / 2, g[1] / 2, g[2] / 2};
          const std::array<int, 3> gf = {2 * g[0], 2 * g[1], 2 * g[2]};
          const int p = Shape::index(h[0], h[1], h[2]);
          if (const int same = find(L, g); same >= 0) {
            hf(p, b) = id_of(L, same, g);
          } else if (const int c = find(L - 1, gc); c >= 0) {
            hf(p, b) = id_of(L - 1, c, gc);
            coarse.push_back({p, b, local(gc), c, (g[0] & 1) | (g[1] & 1) << 1 | (g[2] & 1) << 2});
          } else {
            const int f = find(L + 1, gf);
            // a wall if any of the fine cells is one: their mean is then not the fluid's
            for (int c = (1 << Dim) - 1; c >= 0; --c) {
              const CellId id =
                  id_of(L + 1, f, {gf[0] + (c & 1), gf[1] + ((c >> 1) & 1), gf[2] + (c >> 2)});
              if (c == (1 << Dim) - 1 || is_boundary(id)) hf(p, b) = id;
            }
            fine.push_back({p, b, local(gf), f, 0});
          }
        }
        for (int a = 0; a < Dim && L + 1 < nlev; ++a)
          for (int side = -1; side <= 1; side += 2) {
            std::array<int, 3> c{};
            c[a] = side < 0 ? -1 : B;
            const std::array<int, 3> g0 = global(c[0], c[1], c[2]);
            if (find(L, g0) >= 0 || find(L + 1, {2 * g0[0], 2 * g0[1], 2 * g0[2]}) < 0) continue;
            const int a1 = (a + 1) % Dim, a2 = Dim == 3 ? (a + 2) % 3 : a1;
            for (int v = 0; v < (Dim == 3 ? B : 1); ++v)
              for (int u = 0; u < B; ++u) {
                std::array<int, 3> i{};
                i[a] = side < 0 ? 0 : B - 1;
                if (Dim == 3) i[a2] = v;
                i[a1] = u;
                if (is_boundary(flag_at(L, b, i[0], i[1], i[2]))) continue;
                const int p = Shape::index(i[0], i[1], i[2]);
                i[a] += side;
                const std::array<int, 3> g = global(i[0], i[1], i[2]);
                // A wall there: no exchange. (Its fine cells are all alike, see make_tables().)
                const std::array<int, 3> g2 = {2 * g[0], 2 * g[1], 2 * g[2]};
                if (is_boundary(id_of(L + 1, find(L + 1, g2), g2))) continue;
                to_fine[L].push_back({p, b, a, side});
                for (int k = 0; k < (1 << (Dim - 1)); ++k) {
                  std::array<int, 3> f = {2 * g[0], 2 * g[1], 2 * g[2]};
                  f[a] += side < 0 ? 1 : 0;
                  f[a1] += k & 1;
                  if (Dim == 3) f[a2] += k >> 1;
                  to_coarse[L + 1].push_back({local(f), find(L + 1, f), a, -side});
                }
              }
          }
      }
      for (int b = 0; b < l.nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p) hw(b) = hw(b) || is_boundary(hf(p, b));
      Kokkos::deep_copy(l.flags, hf);
      Kokkos::deep_copy(l.walls, hw);
      l.coarse = list("lattiflow::fv_coarse", coarse);
      l.fine = list("lattiflow::fv_fine", fine);
    }
    for (int L = 0; L < nlev; ++L) {
      std::map<std::pair<int, int>, int> cells;
      std::vector<int> first;
      for (const FvFace& f : to_fine[L])
        first.push_back(cells.emplace(std::pair(f.p, f.b), int(first.size())).first->second);
      levels[L].to_fine = list("lattiflow::fv_to_fine", to_fine[L]);
      levels[L].first = list("lattiflow::fv_first", first);
      levels[L].to_coarse = list("lattiflow::fv_to_coarse", to_coarse[L]);
    }
  }

  // Arrays of scalar s (and, for the first one, those that all of them share).
  void add(int s, ScalarScheme scheme, double prandtl) {
    for (Level& l : levels) {
      if (prandtl > 0 && !l.nut.data())
        l.nut = values("lattiflow::fv_eddy_viscosity", 1, l.nblocks);
      if (!l.js.data()) {
        l.js = FView("lattiflow::fv_links", Block::cells, Dim, l.nblocks);
        l.r0 = MeanView("lattiflow::fv_rho0", Block::cells, l.nblocks);
        l.r1 = MeanView("lattiflow::fv_rho1", Block::cells, l.nblocks);
        l.ex = CView("lattiflow::fv_exchange", Block::cells, l.nblocks);
        l.jout = SumView("lattiflow::fv_mass_out", l.to_fine.extent(0));
        l.jin = SumView("lattiflow::fv_mass_in", l.to_coarse.extent(0));
        l.dc = PartView("lattiflow::fv_flux_fix", l.to_fine.extent(0));
        l.dj = PartView("lattiflow::fv_mass_fix", l.to_fine.extent(0));
        l.c1 = values("lattiflow::fv_c1", 1, l.nblocks);
        l.c2 = values("lattiflow::fv_c2", 1, l.nblocks);
      }
      l.sc[s] = field("lattiflow::fv_c", 1, l);
      l.sc[s].scheme = l.sc[s].faces = scheme;
      l.sc[s].prandtl = prandtl;
      l.out[s] = SumView("lattiflow::fv_flux_out", l.to_fine.extent(0));
      l.in[s] = SumView("lattiflow::fv_flux_in", l.to_coarse.extent(0));
    }
  }

  // Limits for the values of scalar s, infinite for none (Solver::set_scalar_bounds).
  void set_bounds(int s, double lo, double hi) {
    for (Level& l : levels) {
      Field& f = l.sc[s];
      f.lo = lo;
      f.hi = hi;
      if (!fv_bounded(f.scheme, lo, hi))
        f.anti = FView();
      else if (!f.anti.data())
        f.anti = FView("lattiflow::fv_anti", Block::cells, Dim + 1, l.nblocks);
    }
  }

  // The arrays that the next step starts from, for a checkpoint.
  template <class Fn>
  void each_state(const Fn& fn) const {
    for (const Level& l : levels)
      for (const auto& [s, f] : l.sc) {
        fn(f.now);
        fn(f.old);
        fn(f.last);
      }
  }

  // Before a window of level 0: its start becomes time 0.
  void new_window() {
    for (Level& l : levels) {
      l.t_old -= l.t_now;
      l.t_last -= l.t_now;
      l.t_now = 0;
    }
  }
  void new_values(int s) {
    for (Level& l : levels) l.sc[s].have_last = false;
  }

  // The functions with kernels are defined in refined_weno_advance.hpp and compiled
  // in a unit of their own.

  // What the wall `id` gives to scalar s with the values v in dt steps of level L (cell/wall_flux.hpp), in its
  // cell volumes. D: diffusivity of the level; eddy: share of nut in it.
  double wall_flux(int L, CellId id, int s, const FView& v, double dt, double D, double eddy,
                   const TableView& table) const {
    const Level& l = levels[L];
    const FlagView flags = l.flags;
    const FView nut = eddy > 0 ? l.nut : FView();
    const Real step = Real(dt), d0 = Real(dt) * Real(D), share = Real(eddy);
    double sum = 0;
    Kokkos::parallel_reduce(
        "lattiflow::fv_wall_flux", Range(0, index_t(Block::interior) * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx, double& acc) {
          const int b = idx / Block::interior;
          int x, y, z;
          Block::coords(idx - b * Block::interior, x, y, z);
          const int p = Shape::index(x, y, z);
          if (is_boundary(flags(p, b))) return;
          int faces = 0;
          for (int a = 0; a < Dim; ++a)
            faces += (flags(p - Shape::stride(a), b) == id) + (flags(p + Shape::stride(a), b) == id);
          if (faces == 0) return;
          const Real d = d0 + (nut.data() != nullptr ? share * nut(p, 0, b) : Real(0));
          acc += faces * fv_wall_flux<Real>(table(id), s, v(p, 0, b), d, step);
        },
        sum);
    return sum;
  }
  // What the bounds of scalar s held back of it, after limit().
  double wall_held(int L, CellId id, int s) const {
    const Level& l = levels[L];
    const FlagView flags = l.flags;
    const FView anti = l.sc.at(s).anti, down = l.c1, up = l.c2;
    double sum = 0;
    Kokkos::parallel_reduce(
        "lattiflow::fv_wall_held", Range(0, index_t(Block::interior) * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx, double& acc) {
          const int b = idx / Block::interior;
          int x, y, z;
          Block::coords(idx - b * Block::interior, x, y, z);
          const int p = Shape::index(x, y, z);
          if (is_boundary(flags(p, b))) return;
          const Real d = down(p, 0, b), u = up(p, 0, b), one = 1;
          for (int a = 0; a < Dim; ++a) {
            if (flags(p - Shape::stride(a), b) == id)
              acc -= fv_held(Real(anti(Block::index(x, y, z), a, b)), one, one, d, u);
            if (flags(p + Shape::stride(a), b) == id)
              acc += fv_held(Real(anti(Block::index(x + (a == 0), y + (a == 1), z + (a == 2)), a, b)), d, u, one, one);
          }
        },
        sum);
    return sum;
  }
  // The stage st of level L with this weight, for the fluxes that are kept.
  template <class Stage>
  void record_walls(const Stage& st, int L, double weight, const TableView& table) {
    double eddy = 0;
    if constexpr (Stage::kEddy) eddy = double(st.eddy.share);
    record->add(true, st.s, [&](const FluxRecord::Entry& e) {
      return std::ldexp(volume * weight * wall_flux(L, e.id, st.s, st.c, double(st.dt), double(st.D), eddy, table), -Dim * L);
    });
  }

  // Halo cells of v on level L. Linear in time: the coarser level is taken as
  // (1 - w) old + w now, the finer one as mean + theta (mean - last). s: the scalar.
  void fill(int L, const FView& v, Field& f, const Field* coarse, double w, double theta, int s,
            const TableView& table);
  // Halo cells of v from the blocks beside on level L alone.
  void copy_halo(int L, const FView& v);
  // Halo cells of the present values of scalar s on every level. D: diffusivity on level 0. nu_t of an
  // earlier run is not taken: it is no part of the state.
  void refresh(int s, double D, const TableView& table) {
    for (int L = 0; L < int(levels.size()); ++L) {
      start_eddy(L);
      Field& f = levels[L].sc[s];
      f.D = std::ldexp(D, L);
      if (L + 1 < int(levels.size())) means(L, f, levels[L + 1].sc[s].now);
      fill(L, f.now, f, L > 0 ? &levels[L - 1].sc[s] : nullptr, 1.0, 0.0, s, table);
    }
  }
  // Means of the finer level at the present time, before a step of level L.
  void means(int L, Field& f, const FView& fine);

  // Before the first and after the last flow step of a window: nut = 0, and its halo and nut_max.
  void start_eddy(int L) {
    if (levels[L].nut.data() != nullptr) Kokkos::deep_copy(Exec(), levels[L].nut, Real(0));
  }
  void close_eddy(int L);

  // The largest part of its mass that a cell of level L gave away in the window (fv_parts()).
  double outflow(int L) const;
  // Runge-Kutta step of scalar s on level L over its window, or over the parts of it that its
  // bounds need; the values before it stay in `old`. D, src: per flow step of the level;
  // out: outflow(L), for limited face values or bounds.
  void step(int L, int s, double D, const Source& src, double out, const TableView& table);
  // The step of a scalar on finer cells (refined_fine_scalar.hpp), with WENO5 in so many parts.
  void step_parts(int L, int s, double D, const Source& src, int parts, const TableView& table);
  // Scalar s on level L is the mean of `fine`, its values on cells r times finer: after a step of them (the
  // values so far become `old`), or anew at the present time.
  void take(int L, int s, const FView& fine, int r, bool stepped, const TableView& table);
  // After it for all scalars: the times of their values.
  void moved(int L) {
    Level& l = levels[L];
    if (L + 1 < int(levels.size())) l.t_last = levels[L + 1].t_now;
    l.t_old = l.t_now;
    l.t_now += l.m * std::ldexp(1.0, -L);
    l.done = 0;
  }

  // Sums of the mass through the faces between two levels, once per window (js set).
  void face_mass(int L);

  // After the windows of the finer level that make up the one of level L: the coarse cells
  // beside it get what the fine cells gave, mass and scalar, a step that is still open gets
  // its second stage, and the halo cells their values at the new time.
  void finish(int L, const TableView& table);

 private:
  ListView halo_;

  // Weight w of fill() for time t on level L.
  double weight(int L, double t) const {
    if (L == 0) return 0.0;
    const Level& c = levels[L - 1];
    return (t - c.t_old) / (c.t_now - c.t_old);
  }
  // Whether the window of level L that is closed now is the first one within the window
  // of the coarser level, which may have made its step already.
  bool first_window(int L) const {
    if (L == 0) return true;
    const Level &l = levels[L], &c = levels[L - 1];
    return l.t_now == (c.t_now > l.t_now ? c.t_old : c.t_now);
  }

  // Halo cells of v on level L inside the coarser level, whose values are (1 - w) old + w now.
  void from_coarse(int L, int s, const FView& v, const FView& old, const FView& now, double w,
                   const TableView& table);
  // Halo cells of the values v of scalar s on level L at time t.
  void halo(int L, int s, const FView& v, double t, const TableView& table) {
    Level& l = levels[L];
    const double t_mean = L + 1 < int(levels.size()) ? levels[L + 1].t_now : 0.0;
    fill(L, v, l.sc[s], L > 0 ? &levels[L - 1].sc[s] : nullptr, weight(L, t),
         (t - t_mean) / (t_mean - l.t_last), s, table);
  }
  // fn(eddy) with FvEddy or FvNoEddy for scalar s on level L, over 1 / parts of the window.
  template <class Fn>
  void with_eddy(int L, int s, int parts, const Fn& fn) const {
    const double prandtl = levels[L].sc.at(s).prandtl;
    if (prandtl > 0)
      fn(FvEddy<Real, FView>{levels[L].nut, Real(1.0 / (parts * prandtl))});
    else
      fn(FvNoEddy{});
  }
  template <class Faces, class Eddy>
  void step(const Faces& faces, const Eddy& eddy, int L, int s, int parts, const TableView& table);
  // Whether the last step of the scalar left its values to limit(), which puts them in the bounds: at the
  // end of the step on the finest level, and on the others in finish(), after the steps of the other scalars.
  static bool to_limit(const Field& f) { return f.anti.data() && !fv_limited(f.faces); }
  void limit(int L, int s);
  template <class Eddy>
  void limit(const Eddy& eddy, int L, int s);
  void finish_limit(int L, const TableView& table);
  // The first stage of an open step (values c) beside the finer level (FvFirstFlux).
  template <class Faces, class Eddy>
  void first_flux(const Faces& faces, const Eddy& eddy, int L, int s, const FView& c,
                  const TableView& table);
  // The kernel of a stage (FvStage) over 1 / parts of the window; without its values and its rk.
  template <class Faces, class Eddy>
  auto new_stage(const Faces& faces, const Eddy& eddy, int L, int s, int parts,
                 const TableView& table) const;
  // The stage st of level L at time t: the halo of its values, its fluxes to the finer and to the
  // coarser level (added to `out` and `in` with these weights), and its kernel.
  template <class Stage>
  void run(const Stage& st, int L, double t, double to_fine, double to_coarse);
  template <class Stage>
  void face_flux(const Stage& st, const FaceView& f, const SumView& reg, double weight);
  Field field(const char* label, int nc, const Level& l) const {
    Field f;
    f.now = values(label, nc, l.nblocks);
    f.old = values(label, nc, l.nblocks);
    f.mean = MeanView("lattiflow::fv_mean", nc, l.fine.extent(0));
    f.last = MeanView("lattiflow::fv_mean_last", nc, l.fine.extent(0));
    return f;
  }
  template <class T>
  static Kokkos::View<T*, Device> list(const char* label, const std::vector<T>& v) {
    Kokkos::View<T*, Device> d{std::string(label), v.size()};
    Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(v.data(),
                                                                                         v.size());
    Kokkos::deep_copy(d, h);
    return d;
  }
};

}  // namespace lattiflow::detail
