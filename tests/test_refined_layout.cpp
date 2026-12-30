// The tree of blocks (BlockTree, refined_layout.hpp), host code only.
//
//  1. refine() and balance() give the blocks of make_leaves() for random boxes: 2D and 3D,
//     levels up to 4, boxes past the edges of the domain, very thin and empty ones.
//  2. find() gives the block that covers a place, or a node with finer blocks inside.
//  3. keep(): a region may be split exactly when that, with the balance, splits no kept block.
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "lattiflow/detail/refined/refined_layout.hpp"

namespace {

using namespace lattiflow;
using namespace lattiflow::detail;

int failures = 0;
void check(bool ok, const char* what, int n) {
  std::printf("  [%s] %s (%d)\n", ok ? " ok " : "FAIL", what, n);
  if (!ok) ++failures;
}

template <int D>
void random_boxes(int cases) {
  std::mt19937 gen(D);
  const auto uniform = [&](double a, double b) {
    return std::uniform_real_distribution<double>(a, b)(gen);
  };
  int differ = 0, unbalanced = 0, lost = 0, blocks = 0;
  for (int c = 0; c < cases; ++c) {
    std::array<int, 3> nb = {1 + int(gen() % 4), 1 + int(gen() % 4), D == 3 ? 1 + int(gen() % 3) : 1};
    Refinement r;
    const int n = gen() % 4;
    for (int k = 0; k < n; ++k) {
      RefineBox box;
      box.level = gen() % (D == 2 ? 5 : 4);
      for (int d = 0; d < D; ++d) {
        box.lo[d] = uniform(-8.0, 16.0 * nb[d]);
        if (gen() % 4 == 0) box.lo[d] = 4.0 * int(box.lo[d] / 4.0);  // on a block edge
        const int kind = gen() % 8;  // 0: empty, 1: thin
        box.hi[d] = box.lo[d] + (kind == 0 ? 0.0 : kind == 1 ? 0.1 : uniform(0.0, 20.0));
      }
      r.boxes.push_back(box);
    }
    const std::set<BlockKey> leaves =
        make_leaves<D, 16>(nb, r, [](int, const auto&, int, int) { return std::vector<CellId>(); });
    BlockTree<D> tree(nb);
    for (const RefineBox& box : r.boxes) tree.refine(box, 16);
    tree.balance();
    std::set<BlockKey> mine;
    for (const auto& node : tree.nodes)
      if (node.child < 0) mine.insert(node.key);
    differ += mine != leaves;
    blocks += int(mine.size());
    for (const BlockKey& k : leaves) {
      const int at = tree.find(k);
      lost += tree.nodes[at].key != k || tree.nodes[at].child >= 0;
      const int inside = tree.find({k[0] + 1, 2 * k[1] + 1, 2 * k[2], 2 * k[3]});
      lost += inside != at;  // a place inside a block, one level finer
      if (k[0] > 0) {
        const int up = tree.find({k[0] - 1, k[1] / 2, k[2] / 2, k[3] / 2});
        unbalanced += tree.nodes[up].child < 0;
      }
    }
  }
  check(differ == 0, D == 2 ? "2D: the blocks of make_leaves()" : "3D: the blocks of make_leaves()", cases);
  check(lost == 0, "find() at every block and inside it", blocks);
  check(unbalanced == 0, "find() of a coarser region: a node with finer blocks", blocks);
}

template <int D>
void kept_blocks(int cases) {
  std::mt19937 gen(10 + D);
  int differ = 0, allowed = 0, refused = 0;
  for (int c = 0; c < cases; ++c) {
    std::array<int, 3> nb = {1 + int(gen() % 4), 1 + int(gen() % 4), D == 3 ? 1 + int(gen() % 3) : 1};
    const int max_level = 1 + gen() % (D == 2 ? 4 : 2);
    BlockTree<D> start(nb);
    for (int n = gen() % 4; n > 0; --n) {
      const int L = 1 + gen() % max_level;
      start.make({L, int(gen() % (nb[0] << L)), int(gen() % (nb[1] << L)), D == 3 ? int(gen() % (nb[2] << L)) : 0});
    }
    start.balance();
    std::vector<BlockKey> kept;
    std::vector<int> at;
    for (int n = 0; n < int(start.nodes.size()); ++n)
      if (start.nodes[n].child < 0 && gen() % 6 == 0) {
        kept.push_back(start.nodes[n].key);
        at.push_back(n);
      }
    BlockTree<D> tree = start;
    tree.keep(kept, max_level);
    for (int L = 0; L < max_level; ++L)
      for (int z = 0; z < (D == 3 ? nb[2] << L : 1); ++z)
        for (int y = 0; y < nb[1] << L; ++y)
          for (int x = 0; x < nb[0] << L; ++x) {
            BlockTree<D> split = start;
            split.split(split.make({L, x, y, z}));
            split.balance();
            bool whole = true;
            for (int n : at) whole = whole && split.nodes[n].child < 0;
            differ += tree.may_split({L, x, y, z}) != whole;
            (whole ? allowed : refused) += 1;
          }
  }
  check(differ == 0, "keep(): regions that may be split", allowed);
  check(allowed > 0 && refused > 0, "and that may not", refused);
}

}  // namespace

int main() {
  random_boxes<2>(400);
  random_boxes<3>(60);
  kept_blocks<2>(60);
  kept_blocks<3>(12);
  std::printf(failures ? "%d checks FAILED\n" : "all checks passed\n", failures);
  return failures != 0;
}
