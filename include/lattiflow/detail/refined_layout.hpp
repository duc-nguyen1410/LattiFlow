// Block tree and tables of the refined solver, built once on the host by
// RefinedKokkosSolver::build() (docs/algorithms/refined_blocks.md):
//
//   make_leaves() .. the blocks: refinement boxes and `near` ids, then 2:1
//                    balance (neighbouring blocks differ by at most one level)
//   block_lists() .. blocks per level, in a fixed order (block index)
//   make_tables() .. per level: cell ids (halo included), halo entries facing
//                    another level, moment records and their interpolation
//                    stencils, same-level neighbour blocks
//
// Plain host code; the solver copies the tables to the device.
#pragma once

#include <algorithm>
#include <cmath>
#include <array>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/refined_blocks.hpp"
#include "lattiflow/refined.hpp"

namespace lattiflow::detail {

using BlockKey = std::array<int, 4>;  // level, bx, by, bz (block coordinates at that level)

// One level's blocks and tables (host).
struct LevelTables {
  int nblocks = 0;
  std::vector<std::array<int, 3>> coords;  // block coordinates at this level
  std::vector<CellId> flags;               // (cell, block): cell ids, halo included
  std::vector<HaloEntry> halo;             // halo cells fed by another level
  std::vector<int> mom_cells;              // cell, block, cell, block, ...: moment records
  std::map<int, std::array<int, kStencil>> stencils;  // record -> interpolation neighbours
  std::vector<int> nbrs;  // (direction, block), 27 per block: same-level neighbour or -1
  long long fluid = 0;    // fluid interior cells
};

// Leaves of the block octree: refinement boxes and `near` ids, then 2:1
// balance across faces, edges and corners (periodic wrap). nb: level-0
// blocks per direction. eval(level, corners, extent, margin) returns the cell
// ids at the centres of cubes of `extent` + 2 margin cells at `level` with
// lower corners `corners` - margin (cell coordinates at `level`, periodic).
// kNearMargin: child cells around a block that `near` ids also look at.
constexpr int kNearMargin = 2;
template <int D, int B, class Eval>
std::set<BlockKey> make_leaves(const std::array<int, 3>& nb, const Refinement& r, const Eval& eval) {
  std::set<BlockKey> leaves;
  for (int bz = 0; bz < nb[2]; ++bz)
    for (int by = 0; by < nb[1]; ++by)
      for (int bx = 0; bx < nb[0]; ++bx) leaves.insert({0, bx, by, bz});
  const auto split = [&](const BlockKey& k) {
    leaves.erase(k);
    for (int c = 0; c < (1 << D); ++c)
      leaves.insert({k[0] + 1, 2 * k[1] + (c & 1), 2 * k[2] + ((c >> 1) & 1),
                     D == 3 ? 2 * k[3] + ((c >> 2) & 1) : 0});
  };

  bool changed = true;
  while (changed) {
    changed = false;
    // Refinement requests, level by level (new leaves are handled in the
    // next level's pass).
    for (int L = 0; L + 1 < kMaxLevels; ++L) {
      std::vector<BlockKey> at;
      for (const BlockKey& k : leaves)
        if (k[0] == L) at.push_back(k);
      std::set<BlockKey> todo;
      const double size = std::ldexp(double(B), -L);
      for (const BlockKey& k : at)
        for (const auto& box : r.boxes) {
          if (box.level <= L) continue;
          bool overlap = true;
          for (int d = 0; d < D; ++d) {
            const double lo = k[d + 1] * size, hi = lo + size;
            overlap = overlap && lo < box.hi[d] && box.lo[d] < hi;
          }
          if (overlap) todo.insert(k);
        }
      std::set<CellId> ids;
      for (const auto& n : r.near)
        if (n.level > L) ids.insert(n.id);
      if (!ids.empty()) {
        // Look at each block with the resolution of its children, and at
        // kNearMargin child cells around it: a block is refined also when a
        // wanted boundary lies just outside it. Otherwise the boundary could
        // end at the face of the refined neighbour, inside the two fine cells
        // under the coarse halo cell, and make_tables() would throw "a
        // boundary crosses a refinement interface". eval(level, corners,
        // extent, margin) returns the ids of the cubes grown by margin cells.
        constexpr int m = kNearMargin;
        std::vector<BlockKey> cand;
        std::vector<std::array<int, 3>> corners;
        for (const BlockKey& k : at)
          if (!todo.count(k)) {
            cand.push_back(k);
            corners.push_back({k[1] * 2 * B, k[2] * 2 * B, k[3] * 2 * B});
          }
        const std::vector<CellId> g = eval(L + 1, corners, 2 * B, m);
        const std::size_t e = 2 * B + 2 * m, per = e * e * (D == 3 ? e : 1);
        for (std::size_t b = 0; b < cand.size(); ++b)
          for (std::size_t c = 0; c < per; ++c)
            if (ids.count(g[b * per + c])) {  // ids: only those wanted finer than L
              todo.insert(cand[b]);
              break;
            }
      }
      for (const BlockKey& k : todo) split(k);
      changed = changed || !todo.empty();
    }
    // 2:1 balance.
    bool unbalanced = true;
    while (unbalanced) {
      std::set<BlockKey> todo;
      for (const BlockKey& k : leaves) {
        const int L = k[0];
        if (L < 2) continue;
        const std::array<int, 3> n = {nb[0] << L, nb[1] << L, nb[2] << L};
        for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0 && dz == 0) continue;
              const std::array<int, 3> c = {(k[1] + dx + n[0]) % n[0], (k[2] + dy + n[1]) % n[1],
                                            (k[3] + dz + n[2]) % n[2]};
              for (int Lc = L - 1; Lc >= 0; --Lc) {
                const int s = L - Lc;
                const BlockKey cover = {Lc, c[0] >> s, c[1] >> s, c[2] >> s};
                if (leaves.count(cover)) {
                  if (Lc < L - 1) todo.insert(cover);
                  break;
                }
              }
            }
      }
      for (const BlockKey& k : todo) split(k);
      unbalanced = !todo.empty();
      changed = changed || unbalanced;
    }
  }
  for (const BlockKey& k : leaves)
    if (k[0] >= kMaxLevels) throw std::runtime_error("lattiflow: refinement exceeds the maximum level");
  return leaves;
}

// Blocks per level (nblocks, coords); the block index is the position in
// the sorted set of leaves.
inline std::vector<LevelTables> block_lists(const std::set<BlockKey>& leaves) {
  int nlev = 0;
  for (const BlockKey& k : leaves) nlev = std::max(nlev, k[0] + 1);
  std::vector<LevelTables> t(nlev);
  for (const BlockKey& k : leaves) {
    LevelTables& l = t[k[0]];
    ++l.nblocks;
    l.coords.push_back({k[1], k[2], k[3]});
  }
  return t;
}

// Fill the tables of every level (t from block_lists()). nb: level-0 blocks
// per direction; eval(level, corners, extent) as for make_leaves() with no
// margin. Throws if a boundary or a porous
// zone crosses a level interface in a way the coupling cannot handle.
template <int D, int B, class Eval>
void make_tables(const std::array<int, 3>& nb, std::vector<LevelTables>& t, const Eval& eval) {
  using Shape = BlockShape<D, B>;
  constexpr int kP = Shape::p;
  const int nlev = int(t.size());
  const auto grid = [&](int level) {
    return std::array<int, 3>{(nb[0] * B) << level, (nb[1] * B) << level,
                              D == 3 ? (nb[2] * B) << level : 1};
  };
  std::map<BlockKey, int> index;
  for (int L = 0; L < nlev; ++L)
    for (int b = 0; b < t[L].nblocks; ++b)
      index[{L, t[L].coords[b][0], t[L].coords[b][1], t[L].coords[b][2]}] = b;

  // Geometry of the interior cells, then halo cell ids and halo tables.
  // Moment records per level: (cell, block) -> record index.
  std::vector<std::map<std::pair<int, int>, int>> mom_index(nlev);
  const auto record = [&](int level, int cell, int block) {
    auto [it, added] = mom_index[level].try_emplace({cell, block}, int(mom_index[level].size()));
    if (added) {
      t[level].mom_cells.push_back(cell);
      t[level].mom_cells.push_back(block);
    }
    return it->second;
  };
  const auto local = [](const std::array<int, 3>& c) {
    return Shape::index(c[0] % B, c[1] % B, D == 3 ? c[2] % B : 0);
  };
  const auto blk = [](int level, const std::array<int, 3>& c) {
    return BlockKey{level, c[0] / B, c[1] / B, D == 3 ? c[2] / B : 0};
  };
  // Interpolation stencils of coarse records (see HaloFill): for each face
  // neighbour of the coarse cell, its own record or the records of the 2^dim
  // fine cells covering it.
  const auto make_stencil = [&](int Lc, int rec, const std::array<int, 3>& gc) {
    if (t[Lc].stencils.count(rec)) return;
    std::array<int, kStencil> s{};
    const auto nc = grid(Lc);
    for (int d = 0; d < D; ++d)
      for (int side = 0; side < 2; ++side) {
        std::array<int, 3> nbc = gc;
        nbc[d] = (nbc[d] + (side ? 1 : -1) + nc[d]) % nc[d];
        int* st = &s[(2 * d + side) * 9];
        if (auto it = index.find(blk(Lc, nbc)); it != index.end()) {
          const int cell = local(nbc);
          if (t[Lc].flags[std::size_t(it->second) * Shape::cells + cell] == kFluid) {
            st[0] = 1;
            st[1] = record(Lc, cell, it->second);
          }
        } else if (auto jt = index.find(blk(Lc + 1, {2 * nbc[0], 2 * nbc[1], 2 * nbc[2]}));
                   jt != index.end()) {
          const int c0 = local({2 * nbc[0], 2 * nbc[1], D == 3 ? 2 * nbc[2] : 0});
          bool fluid = true;
          for (int c = 0; c < (1 << D); ++c) {
            const int off = (c & 1) + ((c >> 1) & 1) * kP + ((c >> 2) & 1) * kP * kP;
            fluid = fluid &&
                    t[Lc + 1].flags[std::size_t(jt->second) * Shape::cells + c0 + off] == kFluid;
            st[1 + c] = record(Lc + 1, c0 + off, jt->second);
          }
          st[0] = fluid ? 2 : 0;
        }
      }
    t[Lc].stencils[rec] = s;
  };
  for (int L = 0; L < nlev; ++L) {
    LevelTables& l = t[L];
    std::vector<std::array<int, 3>> corners;
    for (const auto& c : l.coords) corners.push_back({c[0] * B, c[1] * B, c[2] * B});
    const std::vector<CellId> g = eval(L, corners, B);
    l.flags.assign(std::size_t(Shape::cells) * l.nblocks, kFluid);
    std::size_t k = 0;
    for (int b = 0; b < l.nblocks; ++b)
      for (int z = 0; z < (D == 3 ? B : 1); ++z)
        for (int y = 0; y < B; ++y)
          for (int x = 0; x < B; ++x, ++k) {
            l.flags[std::size_t(b) * Shape::cells + Shape::index(x, y, z)] = g[k];
            if (!is_boundary(g[k])) ++l.fluid;
          }
  }
  for (int L = 0; L < nlev; ++L) {
    LevelTables& l = t[L];
    const std::array<int, 3> n = grid(L);
    const int zlo = D == 3 ? -1 : 0, zhi = D == 3 ? B : 0;
    for (int b = 0; b < l.nblocks; ++b)
      for (int hz = zlo; hz <= zhi; ++hz)
        for (int hy = -1; hy <= B; ++hy)
          for (int hx = -1; hx <= B; ++hx) {
            const bool interior =
                hx >= 0 && hx < B && hy >= 0 && hy < B && (D == 2 || (hz >= 0 && hz < B));
            if (interior) continue;
            std::array<int, 3> g = {l.coords[b][0] * B + hx, l.coords[b][1] * B + hy,
                                    D == 3 ? l.coords[b][2] * B + hz : 0};
            for (int d = 0; d < 3; ++d) g[d] = (g[d] + n[d]) % n[d];
            HaloEntry e{Shape::index(hx, hy, hz), b, kHaloCopy, 0, 0, 0, {0, 0, 0, 0, 0, 0, 0, 0}};
            CellId id;
            if (auto it = index.find(blk(L, g)); it != index.end()) {
              e.src_cell = local(g);
              e.src_block = it->second;
              id = l.flags[std::size_t(e.src_block) * Shape::cells + e.src_cell];
            } else if (auto ic = L > 0 ? index.find(blk(L - 1, {g[0] >> 1, g[1] >> 1, g[2] >> 1}))
                                       : index.end();
                       ic != index.end()) {
              const std::array<int, 3> gc = {g[0] >> 1, g[1] >> 1, g[2] >> 1};
              e.kind = kHaloFromCoarse;
              e.src_cell = local(gc);
              e.src_block = ic->second;
              id = t[L - 1].flags[std::size_t(e.src_block) * Shape::cells + e.src_cell];
              e.m[0] = record(L - 1, e.src_cell, e.src_block);
              for (int d = 0; d < D; ++d) e.sub |= (g[d] & 1) << d;  // side of the coarse centre
              make_stencil(L - 1, e.m[0], gc);
            } else if (auto jf = index.find(blk(L + 1, {2 * g[0], 2 * g[1], 2 * g[2]}));
                       jf != index.end()) {
              const std::array<int, 3> gf = {2 * g[0], 2 * g[1], D == 3 ? 2 * g[2] : 0};
              e.kind = kHaloFromFine;
              e.src_cell = local(gf);
              e.src_block = jf->second;
              const CellId* f = &t[L + 1].flags[std::size_t(e.src_block) * Shape::cells];
              id = f[e.src_cell];
              for (int c = 0; c < (1 << D); ++c) {
                const int off = (c & 1) + ((c >> 1) & 1) * kP + ((c >> 2) & 1) * kP * kP;
                e.m[c] = record(L + 1, e.src_cell + off, e.src_block);
                if (f[e.src_cell + off] != id)
                  throw std::runtime_error(
                      "lattiflow: a boundary crosses a refinement interface near level-0 point (" +
                      std::to_string(g[0] >> L) + ", " + std::to_string(g[1] >> L) +
                      "): the fine cells under one coarse cell have different ids. Refine "
                      "around that boundary (Refinement::near) or move the refinement box.");
              }
            } else {
              throw std::logic_error("lattiflow: internal error, unbalanced refinement");
            }
            l.flags[std::size_t(b) * Shape::cells + e.dst_cell] = id;
            if (e.kind != kHaloCopy && id >= kFirstPorousId)
              throw std::runtime_error(
                  "lattiflow: porous zone " + std::to_string(int(id)) +
                  " touches a refinement interface near level-0 point (" +
                  std::to_string(g[0] >> L) + ", " + std::to_string(g[1] >> L) +
                  "); keep each porous zone inside one level (adjust the refinement boxes)");
            // Copies are read in place. A boundary halo cell is not rebuilt:
            // only its id is read, except for an outflow cell, whose ghost
            // populations the block itself keeps up to date (boundary.hpp).
            if (e.kind != kHaloCopy && !is_boundary(id)) l.halo.push_back(e);
          }
  }
  // Same-level neighbour blocks (periodic wrap), read in place by the kernels.
  for (int L = 0; L < nlev; ++L) {
    LevelTables& l = t[L];
    const std::array<int, 3> nbl = {nb[0] << L, nb[1] << L, nb[2] << L};
    l.nbrs.assign(std::size_t(27) * l.nblocks, -1);
    for (int b = 0; b < l.nblocks; ++b)
      for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const BlockKey k{L, (l.coords[b][0] + dx + nbl[0]) % nbl[0],
                             (l.coords[b][1] + dy + nbl[1]) % nbl[1],
                             D == 3 ? (l.coords[b][2] + dz + nbl[2]) % nbl[2] : 0};
            if (auto it = index.find(k); it != index.end())
              l.nbrs[std::size_t(b) * 27 + (dx + 1) + 3 * (dy + 1) + 9 * (dz + 1)] = it->second;
          }
  }
}

}  // namespace lattiflow::detail
