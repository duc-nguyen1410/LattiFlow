// Finite-volume scalars (ScalarScheme::Weno5) on a refined grid
// (docs/algorithms/weno_scalar.md, "Refined grids"): the scheme of
// weno_scalar.hpp on the blocks of every level. The values have their own
// arrays with a halo of three cells, as wide as the WENO5 stencil; the blocks
// of the flow keep their one-cell halo.
//
//   FvShape ........ index arithmetic of a block with the three-cell halo
//   RefinedWeno .... the arrays and tables of all levels, and the time step (its
//                    kernels are in refined_weno_advance.hpp)
//
// One step of level L goes from t to t + dt_L, after the flow's step of that level
// (its links give the mass flux); the finer level then makes two. Every level has the cell size 1 and the time
// step 1 in its own units, so the diffusivity of level L is 2^L D.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/refined_blocks.hpp"
#include "lattiflow/detail/weno_scalar.hpp"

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

// Halo cell (p, b) fed by another level: from the coarse cell (q, qb), on its
// side `sub` (bit a: + side of axis a), or from the fine cells (q + child(c), qb).
struct FvLink {
  int p, b, q, qb, sub;
};
// Face of cell (p, b) towards another level: axis ax, side -1 or +1.
struct FvFace {
  int p, b, ax, side;
};

template <int Dim, int B, class Real, class Exec, class FView, class CView, class NbrView,
          class TableView>
class RefinedWeno {
 public:
  using Shape = FvShape<Dim, B>;
  using Block = BlockShape<Dim, B>;
  using Device = typename FView::device_type;
  using FlagView = Kokkos::View<CellId**, Kokkos::LayoutLeft, Device>;
  using ListView = Kokkos::View<int**, Kokkos::LayoutLeft, Device>;
  using LinkView = Kokkos::View<FvLink*, Device>;
  using FaceView = Kokkos::View<FvFace*, Device>;
  using MeanView = Kokkos::View<double**, Kokkos::LayoutLeft, Device>;
  using SumView = Kokkos::View<double*, Device>;
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;

  // Values with what the interpolation between the levels needs.
  struct Field {
    FView now, old;       // at the end and at the start of the last step (have_last)
    MeanView mean, last;  // means of the finer level in the halo cells, at the start of the
    bool have_last = false;  // present and of the last step
  };
  struct Level {
    int nblocks = 0;
    NbrView nbr;
    FlagView flags;
    LinkView coarse, fine;             // halo cells fed by the coarser / finer level
    FaceView to_fine, to_coarse;       // faces towards the finer / coarser level
    std::map<int, Field> sc;           // finite-volume scalars
    std::map<int, SumView> out, in;    // their flux sums over to_fine / to_coarse
    FView js;                          // mass that the links carried in the last step of the
                                       // flow through the lower faces (cell, axis, block)
    MeanView r0, r1;                   // density at its start and end (cell, block)
    CView ex;                          // mass that left through the boundaries of the cell
    SumView jout, jin;                 // sums of js over to_fine / to_coarse
    FView c1, c2;                      // RK stages (cell, 0, block)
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

  FView values(const char* label, int nc, int nblocks) const {
    return FView(std::string(label), Shape::cells, nc, nblocks);
  }
  static std::size_t bytes_per_block(int scalars) {
    return std::size_t(Shape::cells) * ((2 * scalars + 2) * sizeof(Real) + sizeof(CellId)) +
           std::size_t(Block::cells) * ((Dim + 1) * sizeof(Real) + 2 * sizeof(double));
  }

  // Tables of every level. flag_at(L, b, x, y, z): id of an interior cell.
  template <class FlagAt>
  void build(const std::array<int, 3>& nb, const std::vector<std::vector<std::array<int, 3>>>& coords,
             const std::vector<NbrView>& nbr, const FlagAt& flag_at) {
    const int nlev = int(coords.size());
    levels.assign(nlev, Level{});
    std::vector<std::map<std::array<int, 3>, int>> index(nlev);
    for (int L = 0; L < nlev; ++L)
      for (int b = 0; b < int(coords[L].size()); ++b) index[L][coords[L][b]] = b;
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
      auto hf = Kokkos::create_mirror_view(l.flags);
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
      Kokkos::deep_copy(l.flags, hf);
      l.coarse = list("lattiflow::fv_coarse", coarse);
      l.fine = list("lattiflow::fv_fine", fine);
    }
    for (int L = 0; L < nlev; ++L) {
      levels[L].to_fine = list("lattiflow::fv_to_fine", to_fine[L]);
      levels[L].to_coarse = list("lattiflow::fv_to_coarse", to_coarse[L]);
    }
  }

  // Arrays of scalar s (and, for the first one, those that all of them share).
  void add(int s) {
    for (Level& l : levels) {
      if (!l.js.data()) {
        l.js = FView("lattiflow::fv_links", Block::cells, Dim, l.nblocks);
        l.r0 = MeanView("lattiflow::fv_rho0", Block::cells, l.nblocks);
        l.r1 = MeanView("lattiflow::fv_rho1", Block::cells, l.nblocks);
        l.ex = CView("lattiflow::fv_exchange", Block::cells, l.nblocks);
        l.jout = SumView("lattiflow::fv_mass_out", l.to_fine.extent(0));
        l.jin = SumView("lattiflow::fv_mass_in", l.to_coarse.extent(0));
        l.c1 = values("lattiflow::fv_c1", 1, l.nblocks);
        l.c2 = values("lattiflow::fv_c2", 1, l.nblocks);
      }
      l.sc[s] = field("lattiflow::fv_c", 1, l);
      l.out[s] = SumView("lattiflow::fv_flux_out", l.to_fine.extent(0));
      l.in[s] = SumView("lattiflow::fv_flux_in", l.to_coarse.extent(0));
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

  void new_values(int s) {
    for (Level& l : levels) l.sc[s].have_last = false;
  }

  // The functions with kernels are defined in refined_weno_advance.hpp and compiled
  // in a unit of their own.

  // Halo cells of v on level L at t + theta dt_L; the coarser level lies between
  // `old` (weight 1 - w) and `now`. s: the scalar.
  void fill(int L, const FView& v, Field& f, const Field* coarse, double w, double theta, int s,
            const TableView& table);
  // Halo cells of the present values of scalar s on every level.
  void refresh(int s, const TableView& table) {
    for (int L = 0; L < int(levels.size()); ++L) {
      Field& f = levels[L].sc[s];
      if (L + 1 < int(levels.size())) means(L, f, levels[L + 1].sc[s].now);
      fill(L, f.now, f, L > 0 ? &levels[L - 1].sc[s] : nullptr, 1.0, 0.0, s, table);
    }
  }
  // Means of the finer level at the present time, before a step of level L.
  void means(int L, Field& f, const FView& fine);

  struct Source {
    CView q, sig, tf;
    double rate = 0, g[3] = {0, 0, 0}, target = 0;
  };

  // SSP-RK3 step of scalar s on level L; the values before it stay in `old`.
  // w: time of the step within that of the coarser level (0 or 1/2).
  void step(int L, double w, int s, double D, const Source& src, const TableView& table);

  // Sums of the mass through the faces between two levels, once per flow step (js set).
  // w as below.
  void face_mass(int L, double w);

  // After the two steps of the finer level: the coarse cells beside it get what the fine
  // cells gave, mass and scalar, and the halo cells their values at the new time.
  void finish(int L, double w, const TableView& table);

 private:
  ListView halo_;

  void faces(const FaceView& f, const SumView& reg, const FView& c, const Level& l, int s, double D,
             double weight, const TableView& table);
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
