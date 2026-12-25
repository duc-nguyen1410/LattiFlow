// The tree of blocks (BlockTree, refined_layout.hpp), host code only.
//
//  1. refine() and balance() give the blocks of make_leaves() for random boxes: 2D and 3D,
//     levels up to 4, boxes past the edges of the domain, very thin and empty ones.
//  2. find() gives the block that covers a place, or a node with finer blocks inside.
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "lattiflow/detail/refined_layout.hpp"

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

}  // namespace

int main() {
  random_boxes<2>(400);
  random_boxes<3>(60);
  std::printf(failures ? "%d checks FAILED\n" : "all checks passed\n", failures);
  return failures != 0;
}
