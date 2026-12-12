// Memory bandwidth of the GPU and of the CPU (OpenMP), measured the way the
// lattice Boltzmann kernel uses memory: one read and one write stream
// (docs/gpu-guide.md §3.3).
//
//   gpu_stream [--mib M] [--trials T] [--kokkos-num-threads=4]
//
// For each execution space (Cuda, then the host space) and each kernel
//   copy   b(i) = a(i)            8 + 8 bytes per element
//   scale  b(i) = 1.0001 * a(i)   8 + 8 bytes per element
// it prints one CSV line: space,kernel,MiB per array,trial,GB/s
// (GB = 1e9 bytes). The arrays are 'mib' MiB each (default 1024), far
// larger than any cache, and are touched once before timing.
#include <Kokkos_Core.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

template <class Exec>
void measure(std::size_t n, int trials) {
  using View = Kokkos::View<double*, typename Exec::memory_space>;
  View a(Kokkos::view_alloc(Kokkos::WithoutInitializing, "a"), n);
  View b(Kokkos::view_alloc(Kokkos::WithoutInitializing, "b"), n);
  const Kokkos::RangePolicy<Exec> all(0, n);
  Kokkos::parallel_for("init", all, KOKKOS_LAMBDA(const std::size_t i) {
    a(i) = 1.0 + 1e-9 * double(i);
    b(i) = 0.0;
  });
  Kokkos::fence();
  const double bytes = 2.0 * 8.0 * double(n);
  const double mib = 8.0 * double(n) / 1048576.0;
  for (const char* kernel : {"copy", "scale"}) {
    const bool scale = std::string(kernel) == "scale";
    for (int t = 0; t < trials + 1; ++t) {  // trial 0: warm-up, not printed
      Kokkos::fence();
      Kokkos::Timer timer;
      if (scale)
        Kokkos::parallel_for("scale", all, KOKKOS_LAMBDA(const std::size_t i) { b(i) = 1.0001 * a(i); });
      else
        Kokkos::parallel_for("copy", all, KOKKOS_LAMBDA(const std::size_t i) { b(i) = a(i); });
      Kokkos::fence();
      const double s = timer.seconds();
      if (t > 0)
        std::printf("%s,%s,%.0f,%d,%.2f\n", Exec::name(), kernel, mib, t, bytes / s / 1e9);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  double mib = 1024;
  int trials = 10;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--mib" && i + 1 < argc) mib = std::atof(argv[++i]);
    if (a == "--trials" && i + 1 < argc) trials = std::atoi(argv[++i]);
  }
  Kokkos::ScopeGuard guard(argc, argv);
  const std::size_t n = std::size_t(mib * 1048576.0 / 8.0);
  std::printf("space,kernel,mib,trial,gbs\n");
#ifdef KOKKOS_ENABLE_CUDA
  measure<Kokkos::Cuda>(n, trials);
#endif
  measure<Kokkos::DefaultHostExecutionSpace>(n, trials);
  std::fprintf(stderr, "host threads: %d\n", Kokkos::DefaultHostExecutionSpace().concurrency());
  return 0;
}
