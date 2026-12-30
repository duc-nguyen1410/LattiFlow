// Grid indexing helpers shared by every kernel: cell index type, periodic
// wrap, flat index -> (x, y, z), device memory query, cell-id copy.
#pragma once

#include <Kokkos_Core.hpp>

#include <chrono>
#include <cstddef>
#include <limits>
#include <type_traits>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace lattiflow::detail {

// Cell index. 32-bit on purpose (cheaper index arithmetic on GPUs); 2^31 cells
// is far beyond what fits in one device's memory (the constructor checks).
using index_t = int;

// Elapsed seconds on a monotonic clock, for last_run_seconds(). Not
// Kokkos::Timer: its clock can be the wall clock, which jumps back (WSL).
class SteadyTimer {
 public:
  double seconds() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
  }

 private:
  std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
};

// While one of these exists, the CPU threads treat numbers below the smallest
// normal value (1.2e-38 in single precision) as zero. Arithmetic on such
// "denormal" numbers is many times slower on x86, and the edge of a diffusing
// scalar is full of them: a dye between 0 and 1 ran four times slower. The
// earlier mode comes back at the end, so the caller's own arithmetic (NumPy)
// keeps its denormal numbers. all: every CPU thread, else the calling one only, for a run on a GPU:
// woken threads keep their cores busy for a while and delay the thread that starts the GPU kernels.
class FlushDenormals {
 public:
#if defined(__SSE2__) || defined(_M_X64)
  explicit FlushDenormals(bool all) : old_(_mm_getcsr()), all_(all) {
    set(old_ | 0x8040u);  // flush to zero, denormals are zero
  }
  ~FlushDenormals() { set(old_); }

 private:
  void set(unsigned int csr) const {
#if defined(_OPENMP)
#pragma omp parallel if (all_)
#endif
    _mm_setcsr(csr);
  }
  unsigned int old_;
  bool all_;
#else
  explicit FlushDenormals(bool) {}
#endif
  FlushDenormals(const FlushDenormals&) = delete;
  FlushDenormals& operator=(const FlushDenormals&) = delete;
};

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

// Periodic wrap for a shift of at most one cell (cheaper than %).
KOKKOS_FORCEINLINE_FUNCTION int wrap(int v, int n) { return v < 0 ? v + n : (v >= n ? v - n : v); }

// The upstream neighbours x - c_i of the cell (x, y, z), periodic. The coordinates are wrapped
// once per cell: as a lambda that wraps them for every i, a CPU compiler calls this in large
// kernels instead of inlining it, and a step takes up to twice as long.
template <class S>
struct Upstream {
  int xw[3], yw[3], zw[3];  // the coordinates + (-1, 0, 1)
  KOKKOS_FORCEINLINE_FUNCTION Upstream(int x, int y, int z, int nx, int ny, int nz)
      : xw{wrap(x - 1, nx), x, wrap(x + 1, nx)},
        yw{wrap(y - 1, ny), y, wrap(y + 1, ny)},
        zw{wrap(z - 1, nz), z, wrap(z + 1, nz)} {}
  KOKKOS_FORCEINLINE_FUNCTION void operator()(int i, int& xs, int& ys, int& zs) const {
    xs = xw[1 - S::cx(i)];
    ys = yw[1 - S::cy(i)];
    zs = zw[1 - S::cz(i)];
  }
};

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

// The flat index of a cell: the inverse of cell_coords().
template <class Layout>
KOKKOS_FORCEINLINE_FUNCTION index_t cell_index(int x, int y, int z, int nx, int ny, int nz) {
  if constexpr (std::is_same_v<Layout, Kokkos::LayoutLeft>) return x + nx * (y + index_t(ny) * z);
  else return z + nz * (y + index_t(ny) * x);
}

// Copy cell ids between a C-ordered view and the device-layout flag view.
template <class Exec, class Dst, class Src>
void copy_cells(const Dst& dst, const Src& src) {
  const int nx = dst.extent(0), ny = dst.extent(1), nz = dst.extent(2);
  Kokkos::parallel_for(
      "lattiflow::copy_cells",
      Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(const int x, const int y, const int z) { dst(x, y, z) = src(x, y, z); });
}

// Copy populations (x, y, z, i) between views of any layout and value type.
template <class Exec, class Dst, class Src>
void copy_populations(const Dst& dst, const Src& src) {
  const int nx = dst.extent(0), ny = dst.extent(1), nz = dst.extent(2), q = dst.extent(3);
  using T = typename Dst::non_const_value_type;
  Kokkos::parallel_for(
      "lattiflow::copy_populations",
      Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, nz}),
      KOKKOS_LAMBDA(const int x, const int y, const int z) {
        for (int i = 0; i < q; ++i) dst(x, y, z, i) = T(src(x, y, z, i));
      });
}

}  // namespace lattiflow::detail
