// kp_count: a minimal Kokkos Tools library that counts and times what a
// program launches (docs/gpu-guide.md §6.1). It needs no Kokkos headers.
//
//   g++ -O2 -shared -fPIC docs/gpu/kp_count.cpp -o build/gpu-checks/libkp_count.so
//   KOKKOS_TOOLS_LIBS=$PWD/build/gpu-checks/libkp_count.so python my_script.py
//
// At exit it prints, per kernel name, the number of launches and the time
// between the begin and end callbacks; the fences the program asked for (by
// name); host-device copies (count and bytes, by direction); and allocations.
// Kokkos fences the device after every kernel while a tool is loaded
// (requires_global_fencing, below), so the kernel times are real device
// times, but the program runs a little slower than without the tool.
// Those tool fences are counted separately ("tool fences").
// Set KP_COUNT_OUT=file to write the report to a file instead of stderr.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct SpaceHandle {
  char name[64];
};
struct ToolSettings {
  bool requires_global_fencing;
  bool padding[255];
};

using Clock = std::chrono::steady_clock;
struct Stat {
  long long count = 0;
  double seconds = 0.0;
  double bytes = 0.0;
};
std::map<std::string, Stat> kernels, fences, copies, allocs;
long long tool_fences = 0;
struct Open {
  std::string name;
  Clock::time_point t0;
};
std::vector<Open> open_kernels, open_fences;
Clock::time_point copy_t0;
std::string copy_key;

std::uint64_t begin(std::vector<Open>& v, const char* name) {
  v.push_back({name, Clock::now()});
  return v.size() - 1;
}
void end(std::vector<Open>& v, std::uint64_t id, std::map<std::string, Stat>& out) {
  Stat& s = out[v[id].name];
  ++s.count;
  s.seconds += std::chrono::duration<double>(Clock::now() - v[id].t0).count();
  if (id + 1 == v.size()) v.pop_back();
}

void report(std::FILE* f, const char* title, const std::map<std::string, Stat>& m, bool bytes) {
  std::fprintf(f, "# %s\n", title);
  for (const auto& [name, s] : m) {
    if (bytes)
      std::fprintf(f, "%10lld  %12.6f s  %14.0f B  %s\n", s.count, s.seconds, s.bytes, name.c_str());
    else
      std::fprintf(f, "%10lld  %12.6f s  %s\n", s.count, s.seconds, name.c_str());
  }
}

}  // namespace

extern "C" {

void kokkosp_request_tool_settings(const std::uint32_t, ToolSettings* settings) {
  settings->requires_global_fencing = true;
}

void kokkosp_init_library(const int, const std::uint64_t, const std::uint32_t, void*) {}

void kokkosp_finalize_library() {
  const char* path = std::getenv("KP_COUNT_OUT");
  std::FILE* f = path ? std::fopen(path, "w") : stderr;
  if (!f) f = stderr;
  report(f, "kernels: launches, time, name", kernels, false);
  report(f, "fences: count, time, name", fences, false);
  std::fprintf(f, "# tool fences (not counted above): %lld\n", tool_fences);
  report(f, "deep copies: count, time, bytes, destination <- source", copies, true);
  report(f, "allocations: count, -, bytes, space:label", allocs, true);
  if (f != stderr) std::fclose(f);
}

void kokkosp_begin_parallel_for(const char* name, std::uint32_t, std::uint64_t* id) {
  *id = begin(open_kernels, name);
}
void kokkosp_end_parallel_for(std::uint64_t id) { end(open_kernels, id, kernels); }
void kokkosp_begin_parallel_reduce(const char* name, std::uint32_t, std::uint64_t* id) {
  *id = begin(open_kernels, name);
}
void kokkosp_end_parallel_reduce(std::uint64_t id) { end(open_kernels, id, kernels); }
void kokkosp_begin_parallel_scan(const char* name, std::uint32_t, std::uint64_t* id) {
  *id = begin(open_kernels, name);
}
void kokkosp_end_parallel_scan(std::uint64_t id) { end(open_kernels, id, kernels); }

void kokkosp_begin_fence(const char* name, std::uint32_t, std::uint64_t* id) {
  *id = begin(open_fences, name);
}
void kokkosp_end_fence(std::uint64_t id) {
  if (open_fences[id].name.find("Profile Tool Fence") != std::string::npos) {
    ++tool_fences;
    if (id + 1 == open_fences.size()) open_fences.pop_back();
    return;
  }
  end(open_fences, id, fences);
}

void kokkosp_begin_deep_copy(SpaceHandle dst, const char*, const void*, SpaceHandle src,
                             const char*, const void*, std::uint64_t size) {
  copy_key = std::string(dst.name) + " <- " + src.name;
  copies[copy_key].bytes += double(size);
  copy_t0 = Clock::now();
}
void kokkosp_end_deep_copy() {
  Stat& s = copies[copy_key];
  ++s.count;
  s.seconds += std::chrono::duration<double>(Clock::now() - copy_t0).count();
}

void kokkosp_allocate_data(SpaceHandle space, const char* label, const void*, std::uint64_t size) {
  Stat& s = allocs[std::string(space.name) + ":" + label];
  ++s.count;
  s.bytes += double(size);
}
void kokkosp_deallocate_data(SpaceHandle, const char*, const void*, std::uint64_t) {}

}  // extern "C"
