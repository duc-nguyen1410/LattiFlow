// How a time-step kernel is launched over the cells of a grid: all cells on a GPU; on a CPU a short kernel for
// the cells away from boundaries and the full one for the others. Shared by both solvers.
#pragma once

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "lattiflow/detail/cell/grid.hpp"

namespace lattiflow::detail {

// Cell ids where no cell is a boundary cell: with them the compiler leaves out all that belongs
// to boundaries, which takes most of the time of a step on a CPU.
struct FluidIds {
  template <class... Index>
  KOKKOS_FORCEINLINE_FUNCTION CellId operator()(Index...) const {
    return kFluid;
  }
};

// A kernel on the cells of a list instead of all cells.
template <class Kernel, class List>
struct OnCells {
  Kernel kernel;
  List cells;
  KOKKOS_FUNCTION void operator()(const index_t k) const { kernel(cells(k)); }
};

// Exec runs on a CPU, not on a GPU.
template <class Exec>
inline constexpr bool kOnCpu =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename Exec::memory_space>::accessible;

// One pass of a time-step kernel over all cells. make(general, force, ids, own_ids) gives the
// kernel; general, force: std::true_type or std::false_type, its switch General and whether it
// has the force term; ids: those of the neighbours; own_ids: those of the cells themselves.
// On a CPU with boundary cells in the grid two kernels run: a short one for the cells without a
// boundary cell around them (inner: the ids with all other cells marked as boundary cells), and
// the full one for the cells of the list `near`. If MayBePlain, the short one is that of a
// periodic flow when there is no force. On a GPU the full kernel steps all cells, if MayBePlain
// without the force term when there is no force: the boundary rules cost little there, and the
// cells of a list are not next to each other in memory.
template <class Exec, bool General, bool MayBePlain, class Make, class Ids, class List>
void step_cells(const std::string& name, index_t cells, const Make& make, const Ids& ids,
                const Ids& inner, const List& near, bool boundaries, bool force) {
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  const Range all(0, cells);
  if constexpr (!General) {
    Kokkos::parallel_for(name, all, make(std::false_type{}, std::false_type{}, FluidIds{}, FluidIds{}));
  } else if constexpr (!kOnCpu<Exec>) {
    if constexpr (MayBePlain) {
      if (!force) {
        Kokkos::parallel_for(name, all, make(std::true_type{}, std::false_type{}, ids, ids));
        return;
      }
    }
    Kokkos::parallel_for(name, all, make(std::true_type{}, std::true_type{}, ids, ids));
  } else if (!boundaries) {
    Kokkos::parallel_for(name, all, make(std::true_type{}, std::true_type{}, FluidIds{}, ids));
  } else {
    bool plain = false;
    if constexpr (MayBePlain) {
      plain = !force;
      if (plain)
        Kokkos::parallel_for(name, all, make(std::false_type{}, std::false_type{}, FluidIds{}, inner));
    }
    if (!plain)
      Kokkos::parallel_for(name, all, make(std::true_type{}, std::true_type{}, FluidIds{}, inner));
    const auto kernel = make(std::true_type{}, std::true_type{}, ids, ids);
    using Near = OnCells<std::decay_t<decltype(kernel)>, List>;
    Kokkos::parallel_for(name + "_near", Range(0, index_t(near.extent(0))), Near{kernel, near});
  }
}

// The cells for which near(idx) is true, as a list for step_cells().
template <class Exec, class List, class Near>
List list_cells(const char* name, index_t cells, const Near& near) {
  const Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> all(0, cells);
  index_t count = 0;
  Kokkos::parallel_reduce(
      name, all, KOKKOS_LAMBDA(const index_t idx, index_t& n) { n += near(idx) ? 1 : 0; }, count);
  List list(name, count);
  Kokkos::parallel_scan(
      name, all, KOKKOS_LAMBDA(const index_t idx, index_t& n, const bool final) {
        if (!near(idx)) return;
        if (final) list(n) = idx;
        ++n;
      });
  return list;
}

}  // namespace lattiflow::detail
