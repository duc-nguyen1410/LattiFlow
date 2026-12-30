// Checkpoint files (internal): the state of a solver that changes in time, as
// one binary file, written by save_checkpoint() and read by load_checkpoint()
// of the regular, refined and MPI solvers. Details: docs/algorithms/checkpoint.md.
//
// File = magic (16 bytes), byte-order mark, format version (uint32 each), then
// items in the order the solver writes them, then the end mark:
//   text    uint64 length + characters
//   value   the bytes of one number or plain struct
//   array   uint64 count + the values
// The first items are the header: (name, value) pairs of texts that describe
// the solver (lattice, grid size, precision, ...). Loading compares each pair
// with the solver that reads the file and names the first one that differs.
//
// Numbers are raw bytes in the precision of the solver, arrays in C order
// (refined solver: in the order of its views, the same on every device). A
// file can be read on CPU or GPU by a build with the same precision and byte
// order.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

namespace lattiflow::detail {

inline constexpr char kCheckpointMagic[] = "LATTIFLOW-CHKPT\n";  // 16 characters
inline constexpr char kCheckpointEnd[] = "CHKPTEND";             // 8 characters
inline constexpr std::uint32_t kCheckpointVersion = 1;
inline constexpr std::uint32_t kCheckpointByteOrder = 0x01020304;

// Writes path + ".tmp"; close() renames it to path, so an older checkpoint at
// path stays whole until the new one is complete.
class CheckpointWriter {
 public:
  explicit CheckpointWriter(const std::string& path)
      : path_(path), out_(path + ".tmp", std::ios::binary | std::ios::trunc) {
    if (!out_) fail("cannot open " + path + ".tmp for writing");
    out_.write(kCheckpointMagic, 16);
    value(kCheckpointByteOrder);
    value(kCheckpointVersion);
  }

  template <class T>
  void value(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    out_.write(reinterpret_cast<const char*>(&v), sizeof(T));
  }

  template <class T>
  void array(const T* p, std::size_t n) {
    static_assert(std::is_trivially_copyable_v<T>);
    value(std::uint64_t(n));
    if (n > 0) out_.write(reinterpret_cast<const char*>(p), std::streamsize(n * sizeof(T)));
  }

  void text(const std::string& s) { array(s.data(), s.size()); }

  void header(const std::string& name, const std::string& v) {
    text(name);
    text(v);
  }
  void header(const std::string& name, long long v) { header(name, std::to_string(v)); }

  void close() {
    out_.write(kCheckpointEnd, 8);
    out_.close();
    if (!out_) fail("writing failed (disk full?)");
    std::error_code ec;
    std::filesystem::rename(path_ + ".tmp", path_, ec);
    if (ec) fail("cannot rename " + path_ + ".tmp to it: " + ec.message());
  }

 private:
  [[noreturn]] void fail(const std::string& why) const {
    throw std::runtime_error("lattiflow::save_checkpoint: " + path_ + ": " + why);
  }

  std::string path_;
  std::ofstream out_;
};

// Every error is a std::runtime_error that starts with the file name.
class CheckpointReader {
 public:
  explicit CheckpointReader(const std::string& path) : path_(path), in_(path, std::ios::binary) {
    if (!in_) fail("cannot open the file");
    char magic[16] = {}, end[8] = {};
    in_.read(magic, 16);
    if (!in_ || std::memcmp(magic, kCheckpointMagic, 16) != 0)
      fail("not a LattiFlow checkpoint file");
    if (value<std::uint32_t>() != kCheckpointByteOrder)
      fail("byte order of the file differs from this machine's");
    const std::uint32_t version = value<std::uint32_t>();
    if (version != kCheckpointVersion)
      fail("format version is " + std::to_string(version) + " in the file but " +
           std::to_string(kCheckpointVersion) + " in this build");
    const auto pos = in_.tellg();
    in_.seekg(-8, std::ios::end);
    in_.read(end, 8);
    if (!in_ || std::memcmp(end, kCheckpointEnd, 8) != 0)
      fail("the file is incomplete (no end mark)");
    in_.seekg(pos);
  }

  template <class T>
  T value() {
    static_assert(std::is_trivially_copyable_v<T>);
    T v;
    in_.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in_) fail("unexpected end of the file");
    return v;
  }

  // An array of exactly n values; `what` names it in the error message.
  template <class T>
  void array(T* p, std::size_t n, const std::string& what) {
    static_assert(std::is_trivially_copyable_v<T>);
    const std::uint64_t have = value<std::uint64_t>();
    if (have != n)
      fail(what + ": " + std::to_string(have) + " values in the file but " + std::to_string(n) +
           " in this solver" + kSameSetup);
    if (n > 0) in_.read(reinterpret_cast<char*>(p), std::streamsize(n * sizeof(T)));
    if (!in_) fail("unexpected end of the file");
  }

  std::string text() {
    const std::uint64_t n = value<std::uint64_t>();
    if (n > 65536) fail("damaged file (a text of " + std::to_string(n) + " characters)");
    std::string s(std::size_t(n), '\0');
    if (n > 0) in_.read(s.data(), std::streamsize(n));
    if (!in_) fail("unexpected end of the file");
    return s;
  }

  // Header entry `name`: its value in the file must be `mine`.
  void expect(const std::string& name, const std::string& mine) {
    const std::string have_name = text();
    if (have_name != name)
      fail("header entry '" + name + "' expected but '" + have_name +
           "' found (the file is of another kind of solver)");
    const std::string have = text();
    if (have != mine)
      fail(name + " is " + have + " in the file but " + mine + " in this solver" + kSameSetup);
  }
  void expect(const std::string& name, long long mine) { expect(name, std::to_string(mine)); }

  [[noreturn]] void fail(const std::string& why) const {
    throw std::runtime_error("lattiflow::load_checkpoint: " + path_ + ": " + why);
  }

 private:
  static constexpr const char* kSameSetup =
      ". Build the solver with the same setup as the run that wrote the file, then load it";

  std::string path_;
  std::ifstream in_;
};

inline std::string lattice_name(int dim, int q) {
  return "D" + std::to_string(dim) + "Q" + std::to_string(q);
}
inline std::string precision_name(std::size_t bytes) { return bytes == 4 ? "single" : "double"; }

// The last entry of a file, before the end mark: the viscosity (lattice units, level 0).
// load_checkpoint() does not read it; lattiflow/solver.py (_checkpoint_viscosity) does, to warn
// when it is not that of the solver. Files of versions before 0.4.0 end without it.
inline void checkpoint_viscosity(CheckpointWriter& w, double nu) {
  w.text("viscosity");
  w.value(nu);
}

// The header entries every solver's file starts with, and their check.
inline void checkpoint_header(CheckpointWriter& w, const std::string& solver,
                              const std::string& lattice, int nx, int ny, int nz,
                              const std::string& precision, int ranks) {
  w.header("solver", solver);
  w.header("lattice", lattice);
  w.header("nx", nx);
  w.header("ny", ny);
  w.header("nz", nz);
  w.header("precision", precision);
  w.header("MPI ranks", ranks);
}
inline void check_header(CheckpointReader& r, const std::string& solver, const std::string& lattice,
                         int nx, int ny, int nz, const std::string& precision, int ranks) {
  r.expect("solver", solver);
  r.expect("lattice", lattice);
  r.expect("nx", nx);
  r.expect("ny", ny);
  r.expect("nz", nz);
  r.expect("precision", precision);
  r.expect("MPI ranks", ranks);
}

// A host view with the extents of h in C order.
template <class H>
auto c_order_like(const H& h) {
  Kokkos::LayoutRight l;
  for (unsigned d = 0; d < unsigned(H::rank); ++d) l.dimension[d] = h.extent(d);
  return Kokkos::View<typename H::non_const_data_type, Kokkos::LayoutRight, Kokkos::HostSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::checkpoint"), l);
}

template <class V>
inline constexpr bool kIsCOrder =
    V::rank < 2 || std::is_same_v<typename V::array_layout, Kokkos::LayoutRight>;

// The values of a view in C order (c_order = false: in the order of the view).
template <class V>
void write_view(CheckpointWriter& w, const V& v, bool c_order = true) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  if (kIsCOrder<V> || !c_order) {
    w.array(h.data(), h.size());
    return;
  }
  auto c = c_order_like(h);
  Kokkos::deep_copy(c, h);
  w.array(c.data(), c.size());
}

// Fills the view (in place: its memory stays where it is).
template <class V>
void read_view(CheckpointReader& r, const V& v, const std::string& what, bool c_order = true) {
  auto h = Kokkos::create_mirror_view(Kokkos::HostSpace(), v);
  if (kIsCOrder<V> || !c_order) {
    r.array(h.data(), h.size(), what);
  } else {
    auto c = c_order_like(h);
    r.array(c.data(), c.size(), what);
    Kokkos::deep_copy(h, c);
  }
  Kokkos::deep_copy(v, h);
}

// The arrays of the refined solver over (cell, ..., block): the file holds the padded blocks (BlockShape)
// without the unused places of their rows. each(place in the array, place in the file) per row.
template <class Shape, class Each>
void each_block_row(std::size_t size, const Each& each) {
  for (std::size_t b = 0, k = 0; b < size / Shape::cells; ++b)
    for (int n = 0; n < Shape::rows; ++n, k += Shape::p)
      each(b * Shape::cells + Shape::first - 1 + n * Shape::row, k);
}
template <class Shape, class V>
void write_blocks(CheckpointWriter& w, const V& v) {
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  std::vector<typename V::non_const_value_type> file(h.size() / Shape::cells * Shape::rows * Shape::p);
  each_block_row<Shape>(h.size(), [&](auto a, auto k) { std::copy_n(h.data() + a, Shape::p, &file[k]); });
  w.array(file.data(), file.size());
}
template <class Shape, class V>
void read_blocks(CheckpointReader& r, const V& v, const std::string& what) {
  const auto h = Kokkos::create_mirror_view(Kokkos::HostSpace(), v);
  std::vector<typename V::non_const_value_type> file(h.size() / Shape::cells * Shape::rows * Shape::p);
  r.array(file.data(), file.size(), what);
  each_block_row<Shape>(h.size(), [&](auto a, auto k) { std::copy_n(&file[k], Shape::p, h.data() + a); });
  Kokkos::deep_copy(v, h);
}

}  // namespace lattiflow::detail
