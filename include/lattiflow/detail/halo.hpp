// MPI building blocks of the domain decomposition (docs/algorithms/mpi.md):
// how cells are split between ranks, and the exchange of ghost planes. They
// take Kokkos views and extents only (no solver class), so a refined level or
// a block layout can reuse them. Only built with -DLATTIFLOW_ENABLE_MPI=ON.
#pragma once

#include <mpi.h>
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>  // MPIX_Query_cuda_support (Open MPI)
#endif

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace lattiflow::detail {

// ---- decomposition ---------------------------------------------------------
// n planes over p ranks as evenly as possible: the first n % p ranks get one
// more. Rank r owns planes slab_start .. slab_start + slab_size - 1.
inline int slab_start(int n, int p, int r) { return r * (n / p) + std::min(r, n % p); }
inline int slab_size(int n, int p, int r) { return n / p + (r < n % p ? 1 : 0); }

// True if MPI can read and write GPU memory directly (CUDA-aware Open MPI).
inline bool cuda_aware_mpi() {
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  return MPIX_Query_cuda_support() == 1;
#else
  return false;
#endif
}

template <class Real>
MPI_Datatype mpi_type() {
  return std::is_same_v<Real, double> ? MPI_DOUBLE : MPI_FLOAT;
}

// ---- pack / unpack -----------------------------------------------------------
// f(x, y, z, i) with interior planes x = 1 .. nl and ghost planes 0, nl + 1;
// n = ny * nz * q values per plane, any layout.
//   pack:   buf[0, n) = plane nl (goes up),  buf[n, 2n) = plane 1 (goes down)
//   unpack: buf[0, n) -> ghost 0 (from below), buf[n, 2n) -> ghost nl + 1
template <class Exec, class FView, class Buf>
void pack_x_planes(const FView& f, int nl, const Buf& buf) {
  const int ny = f.extent(1), nz = f.extent(2), q = f.extent(3), n = ny * nz * q;
  Kokkos::parallel_for(
      "lattiflow::halo_pack", Kokkos::RangePolicy<Exec>(0, 2 * n), KOKKOS_LAMBDA(const int k) {
        const int side = k / n, r = k - side * n;
        const int i = r % q, yz = r / q, z = yz % nz, y = yz / nz;
        buf(k) = f(side == 0 ? nl : 1, y, z, i);
      });
}

template <class Exec, class FView, class Buf>
void unpack_x_planes(const FView& f, int nl, const Buf& buf) {
  const int ny = f.extent(1), nz = f.extent(2), q = f.extent(3), n = ny * nz * q;
  Kokkos::parallel_for(
      "lattiflow::halo_unpack", Kokkos::RangePolicy<Exec>(0, 2 * n), KOKKOS_LAMBDA(const int k) {
        const int side = k / n, r = k - side * n;
        const int i = r % q, yz = r / q, z = yz % nz, y = yz / nz;
        f(side == 0 ? 0 : nl + 1, y, z, i) = buf(k);
      });
}

// ---- transport -----------------------------------------------------------------
// Send / receive buffers in the solver's memory space. If that is GPU memory
// and MPI is not CUDA-aware, the messages go through host copies.
template <class Exec, class Real>
struct HaloBuffers {
  using Mem = typename Exec::memory_space;
  using Buf = Kokkos::View<Real*, Mem>;
  Buf send, recv;
  typename Buf::host_mirror_type h_send, h_recv;
  bool stage = false;

  HaloBuffers() = default;
  explicit HaloBuffers(std::size_t size)
      : send(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::halo_send"), size),
        recv(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::halo_recv"), size) {
    stage = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible && !cuda_aware_mpi();
    if (stage) {
      h_send = Kokkos::create_mirror_view(send);
      h_recv = Kokkos::create_mirror_view(recv);
    }
  }

  // send[0, n) -> rank `up`, recv[0, n) <- rank `down`;
  // send[n, 2n) -> `down`, recv[n, 2n) <- `up`. Call after packing (fenced).
  void sendrecv(MPI_Comm comm, int n, int up, int down) {
    Real* s = send.data();
    Real* r = recv.data();
    const auto part = std::make_pair(0, 2 * n);
    if (stage) {
      Kokkos::deep_copy(Kokkos::subview(h_send, part), Kokkos::subview(send, part));
      s = h_send.data();
      r = h_recv.data();
    }
    const MPI_Datatype t = mpi_type<Real>();
    MPI_Sendrecv(s, n, t, up, 0, r, n, t, down, 0, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(s + n, n, t, down, 1, r + n, n, t, up, 1, comm, MPI_STATUS_IGNORE);
    if (stage) Kokkos::deep_copy(Kokkos::subview(recv, part), Kokkos::subview(h_recv, part));
  }
};

// Fill the two ghost x planes of f(x, y, z, i) from ranks `down` (below, its
// plane nl) and `up` (above, its plane 1). Every rank of comm calls it.
template <class Exec, class FView, class Real>
void exchange_x_halo(const FView& f, int nl, HaloBuffers<Exec, Real>& b, MPI_Comm comm, int down,
                     int up) {
  const int n = int(f.extent(1) * f.extent(2) * f.extent(3));
  pack_x_planes<Exec>(f, nl, b.send);
  Kokkos::fence();
  b.sendrecv(comm, n, up, down);
  unpack_x_planes<Exec>(f, nl, b.recv);
  Kokkos::fence();
}

}  // namespace lattiflow::detail
