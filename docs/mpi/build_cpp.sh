#!/usr/bin/env bash
# Compile docs/mpi/mpi_checks.cpp (and the mutation library drop_halo.c)
# against an existing MPI build of Lattiflow, reusing that build's link line.
#
#   bash scripts/build.sh mpi --no-test      # once: the MPI build in build/mpi
#   bash docs/mpi/build_cpp.sh               # -> build/mpi/mpi_checks, build/mpi/libdrop_halo.so
#   bash docs/mpi/build_cpp.sh build/other   # another MPI build directory
#
# Run it inside the conda env of the build (conda activate LattiFlow).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
BUILD=$(cd "${1:-build/mpi}" && pwd)
SRC=$PWD/docs/mpi/mpi_checks.cpp
grep -q "LATTIFLOW_ENABLE_MPI:BOOL=ON" "$BUILD/CMakeCache.txt" ||
  { echo "$BUILD is not an MPI build (bash scripts/build.sh mpi --no-test)"; exit 1; }

# compiler, link flags and libraries of the test_mpi test (it links MPI too)
block=$(awk '/^build test_mpi:/{p=1;next} p&&/^build /{exit} p' "$BUILD/build.ninja")
get() { printf '%s\n' "$block" | sed -n "s/^  $1 = //p"; }
LINK_FLAGS=$(get LINK_FLAGS | sed 's/-Wl,--dependency-file=[^ ]*//')
LINK_LIBRARIES=$(get LINK_LIBRARIES)
LINKER=$(awk '/^rule CXX_EXECUTABLE_LINKER__test_mpi/{p=1;next} p&&/command =/{print;exit}' \
           "$BUILD/CMakeFiles/rules.ninja" | sed 's/.*&& \(.*\) \$FLAGS.*/\1/')
CXX=$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$BUILD/CMakeCache.txt")
MPI_INC=$(sed -n 's/^MPI_CXX_HEADER_DIR:PATH=//p' "$BUILD/CMakeCache.txt")
MPICC=$(dirname "$(sed -n 's/^MPIEXEC_EXECUTABLE:FILEPATH=//p' "$BUILD/CMakeCache.txt")")/mpicc

ROOT=$PWD
OBJ=$(mktemp --suffix=.o)
cd "$BUILD"  # the library paths are relative to the build directory
"$CXX" -O2 -std=c++20 -I"$ROOT/include" ${MPI_INC:+-I"$MPI_INC"} -c "$SRC" -o "$OBJ"
# shellcheck disable=SC2086
$LINKER -O2 $LINK_FLAGS "$OBJ" -o "$BUILD/mpi_checks" $LINK_LIBRARIES
rm -f "$OBJ"
"$MPICC" -shared -fPIC -O2 "$ROOT/docs/mpi/drop_halo.c" -o "$BUILD/libdrop_halo.so"
echo "built $BUILD/mpi_checks and $BUILD/libdrop_halo.so"
