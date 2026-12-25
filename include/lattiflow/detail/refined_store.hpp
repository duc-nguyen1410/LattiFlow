// Memory that rebuild() keeps for the arrays of the blocks to come (refined_rebuild.hpp): it only
// grows, so that a rebuild seldom needs new memory, and what the host has made for the device
// goes there in one copy.
#pragma once

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "lattiflow/detail/time_step.hpp"

namespace lattiflow::detail {

template <class Exec>
class Store {
  using DeviceT = Kokkos::Device<Exec, typename Exec::memory_space>;
#ifdef KOKKOS_HAS_SHARED_HOST_PINNED_SPACE
  using HostSpace = Kokkos::SharedHostPinnedSpace;  // the device reads it without a wait for the host
#else
  using HostSpace = Kokkos::HostSpace;
#endif

 public:
  // Cut arrays from the start of the memory: arrays(store) takes every one with send() or next(),
  // those of send() first. It is called twice; the first time the bytes are added up. True if the
  // memory was too small: then it is new, with a quarter more than needed now.
  template <class Arrays>
  bool cut(const Arrays& arrays) {
    const auto pass = [&](bool count) {
      count_ = count;
      used_ = 0;
      sent_.clear();
      arrays(*this);
    };
    pass(true);
    const bool grow = used_ > memory_.extent(0);
    if (grow) memory_ = Memory<DeviceT>(kRaw, used_ + used_ / 4);
    pass(false);
    return grow;
  }
  // An array with these extents.
  template <class View, class... N>
  View next(N... n) {
    const std::size_t at = used_;
    used_ += (View::required_allocation_size(n...) + 127) / 128 * 128;
    return count_ ? View() : View(reinterpret_cast<typename View::pointer_type>(memory_.data() + at), n...);
  }
  // The same with the values of v (in the order of the memory), there after copy().
  template <class View, class T, class... N>
  View send(const std::vector<T>& v, N... n) {
    sent_.push_back({v.data(), used_, v.size() * sizeof(T)});
    return next<View>(n...);
  }
  // The values of all arrays of send(), in one copy that is in line with the kernels.
  void copy() {
    if (sent_.empty()) return;
    char* to = memory_.data();
    if constexpr (!kOnCpu<Exec>) {
      if (host_.extent(0) < memory_.extent(0)) host_ = Memory<HostSpace>(kRaw, memory_.extent(0));
      to = host_.data();
    }
    for (const Sent& s : sent_)
      if (s.bytes > 0) std::memcpy(to + s.at, s.from, s.bytes);
    if constexpr (!kOnCpu<Exec>) {
      const std::pair<std::size_t, std::size_t> all(0, sent_.back().at + sent_.back().bytes);
      Kokkos::deep_copy(Exec(), Kokkos::subview(memory_, all), Kokkos::subview(host_, all));
    }
  }

 private:
  template <class Space>
  using Memory = Kokkos::View<char*, Space>;
  struct Sent {
    const void* from;
    std::size_t at, bytes;
  };
  inline static const auto kRaw =
      Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("lattiflow::rebuild"));
  Memory<DeviceT> memory_;
  Memory<HostSpace> host_;
  std::vector<Sent> sent_;
  std::size_t used_ = 0;
  bool count_ = false;
};

}  // namespace lattiflow::detail
