// Block tree and tables of the refined solver, built once on the host by
// RefinedKokkosSolver::build() (docs/algorithms/refined_blocks.md):
//
//   make_leaves() .. the blocks: refinement boxes and `near` ids, then 2:1
//                    balance (neighbouring blocks differ by at most one level)
//   block_lists() .. blocks per level, in a fixed order (block index)
//   BlockTree ...... the blocks as a tree: which block covers a place, and the
//                    blocks of new boxes during a run (refined_rebuild.hpp)
//   make_tables() .. per level: cell ids (halo included), halo entries facing
//                    another level, moment records and their interpolation
//                    stencils, same-level neighbour blocks
//
// Plain host code; the solver copies the tables to the device.
#pragma once

#include <algorithm>
#include <cmath>
#include <array>
#include <climits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/refined.hpp"

namespace lattiflow::detail {

using BlockKey = std::array<int, 4>;  // level, bx, by, bz (block coordinates at that level)

// Blocks that are not made because every cell in them is solid (outside a vessel, GeometryOptions::
// fluid_inside). One such block is made for all of them: the blocks beside them read that one, and
// so do the outputs. In the list of neighbours it is a block like any other (-1: another level).
struct LeftOut {
  std::vector<std::array<int, 3>> places;  // block coordinates
  int block = -1;                          // the block made for them, or -1: nothing is left out
};

// One level's blocks and tables (host).
struct LevelTables {
  int nblocks = 0;
  std::vector<std::array<int, 3>> coords;  // block coordinates at this level
  LeftOut solid;
  std::vector<CellId> flags;               // (cell, block): cell ids, halo included
  std::vector<HaloEntry> halo;             // halo cells fed by another level
  std::vector<int> mom_cells;              // cell, block, cell, block, ...: moment records
  std::vector<std::array<int, 1 + kStencil>> stencils;  // record, its interpolation neighbours
  std::vector<int> nbrs;  // (direction, block), 27 per block: same-level neighbour or -1
  std::vector<char> ids;  // block -> some cell of it or of its halo is not plain fluid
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

// The kernels count the cells of a level in an int (index_t, grid.hpp).
inline void require_countable(const std::vector<LevelTables>& levels, int cells_per_block) {
  for (const LevelTables& t : levels)
    if (1LL * t.coords.size() * cells_per_block > INT_MAX)
      throw std::invalid_argument("lattiflow: a level of the refined grid has " + std::to_string(t.coords.size()) +
                                  " blocks of " + std::to_string(cells_per_block) +
                                  " stored cells; the limit per level is 2^31 - 1 cells");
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

// The blocks as a tree: a node for every region that is or was a block, a split one with its
// 2^D children on the next level one after the other; the leaves are the blocks.
template <int D>
struct BlockTree {
  struct Node {
    BlockKey key;
    int child = -1;  // the first child, or -1: a block
    int block = -1;  // its index among the blocks of its level
  };
  std::array<int, 3> nb;  // level-0 blocks per direction
  std::vector<Node> nodes;
  std::set<BlockKey> whole;  // regions that refine() does not split: keep()

  explicit BlockTree(const std::array<int, 3>& level0) : nb(level0) {
    for (int bz = 0; bz < nb[2]; ++bz)
      for (int by = 0; by < nb[1]; ++by)
        for (int bx = 0; bx < nb[0]; ++bx) nodes.push_back({{0, bx, by, bz}});
  }
  // The blocks of `levels` (nblocks and coords of each) with their indices.
  template <class Levels>
  BlockTree(const std::array<int, 3>& level0, const Levels& levels) : BlockTree(level0) {
    for (int L = 0; L < int(levels.size()); ++L)
      for (int b = 0; b < levels[L].nblocks; ++b) {
        const auto& c = levels[L].coords[b];
        nodes[make({L, c[0], c[1], c[2]})].block = b;
      }
  }
  // The leaves as blocks: lists and indices as block_lists() gives them.
  std::vector<LevelTables> lists() {
    std::vector<std::vector<std::pair<std::array<int, 3>, int>>> at(kMaxLevels);  // coordinates, node
    int nlev = 0;
    for (int n = 0; n < int(nodes.size()); ++n)
      if (const auto& [k, child, block] = nodes[n]; child < 0) {
        at[k[0]].push_back({{k[1], k[2], k[3]}, n});
        nlev = std::max(nlev, k[0] + 1);
      }
    std::vector<LevelTables> t(nlev);
    for (int L = 0; L < nlev; ++L) {
      std::sort(at[L].begin(), at[L].end());
      for (const auto& [c, n] : at[L]) {
        nodes[n].block = t[L].nblocks++;
        t[L].coords.push_back(c);
      }
    }
    return t;
  }

  // The node of region k, or the block on a coarser level that covers it.
  int find(const BlockKey& k) const {
    int n = root(k);
    for (int s = k[0] - 1; s >= 0 && nodes[n].child >= 0; --s) n = child(n, k, s);
    return n;
  }
  // The node of region k; blocks on coarser levels that cover it are split.
  int make(const BlockKey& k) {
    int n = root(k);
    for (int s = k[0] - 1; s >= 0; --s) {
      split(n);
      n = child(n, k, s);
    }
    return n;
  }
  void split(int n) {
    if (nodes[n].child >= 0) return;
    nodes[n].child = int(nodes.size());
    const BlockKey k = nodes[n].key;
    for (int c = 0; c < (1 << D); ++c)
      nodes.push_back({{k[0] + 1, 2 * k[1] + (c & 1), 2 * k[2] + ((c >> 1) & 1), 2 * k[3] + (c >> 2)}});
  }
  // The region beside k, periodic.
  BlockKey beside(const BlockKey& k, int dx, int dy, int dz) const {
    const int d[3] = {dx, dy, dz};
    BlockKey n = k;
    for (int a = 0; a < 3; ++a) {
      const int size = nb[a] << (a < D ? k[0] : 0);
      n[1 + a] = (k[1 + a] + d[a] + size) % size;
    }
    return n;
  }

  // Split the blocks below box.level that overlap the box, as make_leaves(). B: cells per block edge.
  void refine(const RefineBox& box, int B) {
    for (int L = 0; L < std::min(box.level, kMaxLevels - 1); ++L) {
      const double size = std::ldexp(double(B), -L);
      int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
      for (int d = 0; d < D; ++d) {
        const auto within = [n = double(nb[d] << L)](double i) { return int(std::min(n, std::max(0.0, i))); };
        lo[d] = within(std::floor(box.lo[d] / size));
        hi[d] = within(std::ceil(box.hi[d] / size)) - 1;
      }
      for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
          for (int x = lo[0]; x <= hi[0]; ++x)
            if (may_split({L, x, y, z})) split(make({L, x, y, z}));
    }
  }
  // refine() leaves these blocks on their level: `whole` has them, and on every finer level below
  // max_level the regions beside them, whose split would split them too (2:1 balance).
  void keep(const std::vector<BlockKey>& blocks, int max_level) {
    whole.insert(blocks.begin(), blocks.end());
    for (int L = 0; L + 1 < max_level; ++L)
      for (const BlockKey& k : std::set<BlockKey>(whole))
        for (int c = 0; c < (1 << D) && k[0] == L; ++c)
          for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                const BlockKey n = beside({L + 1, 2 * k[1] + (c & 1), 2 * k[2] + ((c >> 1) & 1), 2 * k[3] + (c >> 2)},
                                          dx, dy, dz);
                if (whole.count({L, n[1] >> 1, n[2] >> 1, n[3] >> 1}) == 0) whole.insert(n);
              }
  }
  bool may_split(BlockKey k) const {
    for (; whole.count(k) == 0; k = {k[0] - 1, k[1] >> 1, k[2] >> 1, k[3] >> 1})
      if (k[0] == 0) return true;
    return false;
  }
  // 2:1 balance as in make_leaves(): around a split region there are regions of its level.
  void balance() {
    for (int L = kMaxLevels - 1; L > 0; --L)
      for (std::size_t n = 0; n < nodes.size(); ++n) {
        if (nodes[n].key[0] != L || nodes[n].child < 0) continue;
        const BlockKey k = nodes[n].key;
        for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) make(beside(k, dx, dy, dz));  // may split on levels < L
      }
  }

 private:
  int root(const BlockKey& k) const {
    return (k[1] >> k[0]) + nb[0] * ((k[2] >> k[0]) + nb[1] * (D == 3 ? k[3] >> k[0] : 0));
  }
  int child(int n, const BlockKey& k, int s) const {
    return nodes[n].child + ((k[1] >> s) & 1) + 2 * ((k[2] >> s) & 1) + 4 * ((k[3] >> s) & 1);
  }
};

// Fill the tables of every level: t holds the blocks (nblocks, coords), tree the same blocks
// with their indices. eval(level, corners, extent) as for make_leaves() with no
// margin, or nothing at all: every cell is fluid. Throws if a boundary or a porous
// zone crosses a level interface in a way the coupling cannot handle.
template <int D, int B, class Real, class Eval>
void make_tables(const BlockTree<D>& tree, std::vector<LevelTables>& t, const Eval& eval) {
  using Shape = BlockShape<D, B, Real>;
  constexpr int kDir[3] = {1, 3, 9}, kOwn = 13;  // direction (dx, dy, dz) of 27: 13 + dx + 3 dy + 9 dz
  const int nlev = int(t.size());

  // Per block and direction: the node beside it, and in nbrs the block if it is on the same
  // level (periodic wrap; read in place by the kernels).
  std::vector<std::vector<int>> beside(nlev);
  std::vector<std::vector<char>> inside(nlev);  // block -> all blocks around it are on its level
  for (int L = 0; L < nlev; ++L) {
    LevelTables& l = t[L];
    l.nbrs.assign(std::size_t(27) * l.nblocks, -1);
    beside[L].assign(l.nbrs.size(), -1);
    inside[L].assign(l.nblocks, 1);
    for (int b = 0; b < l.nblocks; ++b)
      for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const auto& c = l.coords[b];
            const std::size_t at = std::size_t(b) * 27 + kOwn + dx + 3 * dy + 9 * dz;
            const int n = tree.find(tree.beside({L, c[0], c[1], c[2]}, dx, dy, dz));
            beside[L][at] = n;
            if (tree.nodes[n].key[0] == L && tree.nodes[n].child < 0)
              l.nbrs[at] = tree.nodes[n].block;
            else
              inside[L][b] = 0;
          }
  }
  // Moment records per level: their numbers by cell, for the blocks that have some.
  struct Records {
    std::vector<int> page, number;  // block -> page or -1; (cell, page) -> record or -1
    std::vector<char> stencil;      // record -> has its stencil
  };
  std::vector<Records> records(nlev);
  for (int L = 0; L < nlev; ++L) records[L].page.assign(t[L].nblocks, -1);
  const auto record = [&](int level, int cell, int block) {
    Records& r = records[level];
    int& page = r.page[block];
    if (page < 0) {
      page = int(r.number.size() / Shape::cells);
      r.number.resize(r.number.size() + Shape::cells, -1);
    }
    int& rec = r.number[std::size_t(page) * Shape::cells + cell];
    if (rec < 0) {
      rec = int(r.stencil.size());
      r.stencil.push_back(0);
      t[level].mom_cells.push_back(cell);
      t[level].mom_cells.push_back(block);
    }
    return rec;
  };
  // The first of the 2^D fine cells under cell x of a region with finer blocks, and its block
  // (-1: finer by more than one level).
  const auto fine_cell = [](const int(&x)[3]) {
    return Shape::index(2 * x[0] % B, 2 * x[1] % B, D == 3 ? 2 * x[2] % B : 0);
  };
  const auto fine_block = [&tree](int node, const int(&x)[3]) {
    const int c = (x[0] >= B / 2) + 2 * (x[1] >= B / 2) + (D == 3 ? 4 * (x[2] >= B / 2) : 0);
    return tree.nodes[tree.nodes[node].child + c].block;
  };
  // Interpolation stencils of coarse records (see HaloFill): for each face
  // neighbour of the coarse cell c of `block`, its own record or the records of the 2^dim
  // fine cells covering it.
  const auto make_stencil = [&](int Lc, int rec, const int(&c)[3], int block) {
    if (records[Lc].stencil[rec]) return;
    records[Lc].stencil[rec] = 1;
    std::array<int, 1 + kStencil> s{rec};
    for (int d = 0; d < D; ++d)
      for (int side = 0; side < 2; ++side) {
        int x[3] = {c[0], c[1], c[2]};
        x[d] += side ? 1 : -1;
        const int step = x[d] < 0 ? -1 : x[d] >= B;  // into the block beside
        x[d] -= step * B;
        const std::size_t at = std::size_t(block) * 27 + kOwn + step * kDir[d];
        int* st = &s[1 + (2 * d + side) * 9];
        if (const int same = t[Lc].nbrs[at]; same >= 0) {
          const int cell = Shape::index(x[0], x[1], x[2]);
          if (t[Lc].flags[std::size_t(same) * Shape::cells + cell] == kFluid) {
            st[0] = 1;
            st[1] = record(Lc, cell, same);
          }
        } else if (const int n = beside[Lc][at]; tree.nodes[n].child >= 0) {
          const int c0 = fine_cell(x), fine = fine_block(n, x);
          bool fluid = true;
          for (int k = 0; k < (1 << D); ++k) {
            const int off = -Shape::up(k & 1, (k >> 1) & 1, (k >> 2) & 1);
            fluid = fluid && t[Lc + 1].flags[std::size_t(fine) * Shape::cells + c0 + off] == kFluid;
            st[1 + k] = record(Lc + 1, c0 + off, fine);
          }
          st[0] = fluid ? 2 : 0;
        }
      }
    t[Lc].stencils.push_back(s);
  };
  // Geometry of the interior cells, then halo cell ids and halo tables.
  std::vector<std::vector<char>> plain(nlev);  // block -> all its cells are fluid
  for (int L = 0; L < nlev; ++L) {
    LevelTables& l = t[L];
    std::vector<std::array<int, 3>> corners;
    for (const auto& c : l.coords) corners.push_back({c[0] * B, c[1] * B, c[2] * B});
    const std::vector<CellId> g = eval(L, corners, B);
    l.flags.assign(std::size_t(Shape::cells) * l.nblocks, kFluid);
    l.ids.assign(l.nblocks, 0);
    plain[L].assign(l.nblocks, 1);
    for (int b = 0; b < l.nblocks; ++b) {
      const CellId* own = g.empty() ? nullptr : &g[std::size_t(b) * Shape::interior];
      if (own == nullptr || std::count(own, own + Shape::interior, kFluid) == Shape::interior) {
        l.fluid += Shape::interior;
        continue;
      }
      plain[L][b] = 0;
      l.ids[b] = 1;
      for (int z = 0; z < (D == 3 ? B : 1); ++z)
        for (int y = 0; y < B; ++y)
          for (int x = 0; x < B; ++x, ++own) {
            l.flags[std::size_t(b) * Shape::cells + Shape::index(x, y, z)] = *own;
            if (!is_boundary(*own)) ++l.fluid;
          }
    }
  }
  for (int L = 0; L < nlev; ++L) {
    LevelTables& l = t[L];
    const int zlo = D == 3 ? -1 : 0, zhi = D == 3 ? B : 0;
    for (int b = 0; b < l.nblocks; ++b) {
      if (inside[L][b]) {
        bool fluid = true;
        for (int d = 0; d < 27; ++d)
          if (const int n = l.nbrs[std::size_t(b) * 27 + d]; n >= 0) fluid = fluid && plain[L][n];
        if (fluid) continue;  // its halo cells are only copies of fluid cells
      }
      for (int hz = zlo; hz <= zhi; ++hz)
        for (int hy = -1; hy <= B; ++hy)
          for (int hx = -1; hx <= B; ++hx) {
            // cell x of the region beside the block, step away
            int x[3] = {hx, hy, hz}, step[3] = {0, 0, 0};
            for (int d = 0; d < D; ++d) {
              step[d] = x[d] < 0 ? -1 : x[d] >= B;
              x[d] -= step[d] * B;
            }
            const int dir = step[0] + 3 * step[1] + 9 * step[2];
            if (dir == 0) {  // interior: on to the end of the row
              hx = B - 1;
              continue;
            }
            const std::size_t at = std::size_t(b) * 27 + kOwn + dir;
            const int n = beside[L][at];
            const auto place = [&] {  // for the messages: the level-0 cell
              const BlockKey k = tree.beside({L, l.coords[b][0], l.coords[b][1], l.coords[b][2]},
                                             step[0], step[1], step[2]);
              return "(" + std::to_string((k[1] * B + x[0]) >> L) + ", " +
                     std::to_string((k[2] * B + x[1]) >> L) + ")";
            };
            HaloEntry e{Shape::index(hx, hy, hz), b, kHaloCopy, 0, 0, 0, {0, 0, 0, 0, 0, 0, 0, 0}};
            CellId id;
            if (const int same = l.nbrs[at]; same >= 0) {
              e.src_cell = Shape::index(x[0], x[1], x[2]);
              e.src_block = same;
              id = l.flags[std::size_t(e.src_block) * Shape::cells + e.src_cell];
            } else if (tree.nodes[n].child < 0 && tree.nodes[n].key[0] == L - 1) {
              int c[3] = {0, 0, 0};  // the coarse cell: the region is one of the 2^D parts of its block
              for (int d = 0; d < D; ++d) {
                c[d] = (((l.coords[b][d] + step[d]) & 1) * B + x[d]) >> 1;
                e.sub |= (x[d] & 1) << d;  // side of the coarse centre
              }
              e.kind = kHaloFromCoarse;
              e.src_cell = Shape::index(c[0], c[1], c[2]);
              e.src_block = tree.nodes[n].block;
              id = t[L - 1].flags[std::size_t(e.src_block) * Shape::cells + e.src_cell];
              e.m[0] = record(L - 1, e.src_cell, e.src_block);
              make_stencil(L - 1, e.m[0], c, e.src_block);
            } else if (const int fine = tree.nodes[n].child < 0 ? -1 : fine_block(n, x); fine >= 0) {
              e.kind = kHaloFromFine;
              e.src_cell = fine_cell(x);
              e.src_block = fine;
              const CellId* f = &t[L + 1].flags[std::size_t(e.src_block) * Shape::cells];
              id = f[e.src_cell];
              for (int c = 0; c < (1 << D); ++c) {
                const int off = -Shape::up(c & 1, (c >> 1) & 1, (c >> 2) & 1);
                e.m[c] = record(L + 1, e.src_cell + off, e.src_block);
                if (f[e.src_cell + off] != id)
                  throw std::runtime_error(
                      "lattiflow: a boundary crosses a refinement interface near level-0 point " +
                      place() + ": the fine cells under one coarse cell have different ids. Refine "
                      "around that boundary (Refinement::near) or move the refinement box.");
              }
            } else {
              throw std::logic_error("lattiflow: internal error, unbalanced refinement");
            }
            l.flags[std::size_t(b) * Shape::cells + e.dst_cell] = id;
            if (id != kFluid) l.ids[b] = 1;
            if (e.kind != kHaloCopy && id >= kFirstPorousId)
              throw std::runtime_error(
                  "lattiflow: porous zone " + std::to_string(int(id)) +
                  " touches a refinement interface near level-0 point " + place() +
                  "; keep each porous zone inside one level (adjust the refinement boxes)");
            // Copies are read in place. A boundary halo cell is not rebuilt:
            // only its id is read, except for an outflow cell, whose ghost
            // populations the block itself keeps up to date (boundary.hpp).
            if (e.kind != kHaloCopy && !is_boundary(id)) l.halo.push_back(e);
          }
      // An unused place has the id of the halo cell beside it, as it has its position.
      if (l.ids[b])
        for (int p = 0; p < Shape::cells; ++p) {
          int x, y, z;
          Shape::place(p, x, y, z);
          CellId* ids = &l.flags[std::size_t(b) * Shape::cells];
          ids[p] = ids[Shape::index(x, y, z)];
        }
    }
  }
}

}  // namespace lattiflow::detail
