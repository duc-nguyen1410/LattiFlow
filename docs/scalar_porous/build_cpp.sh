#!/usr/bin/env bash
# Compile docs/scalar_porous/scalar_porous_example.cpp against an existing LattiFlow
# build (made by scripts/build.sh), reusing that build's link line.
#
#   bash docs/scalar_porous/build_cpp.sh                  # build dir: build/release
#   bash docs/scalar_porous/build_cpp.sh build/debug
#   ./build/release/scalar_porous_example
#
# Run it inside the conda env of the build (conda activate LattiFlow). Your own
# program needs only the header and the lattiflow::lattiflow CMake target;
# this script just avoids a CMake project for one file.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
BUILD=$(cd "${1:-build/release}" && pwd)
SRC=$PWD/docs/scalar_porous/scalar_porous_example.cpp
OUT=${2:-$BUILD/scalar_porous_example}   # optional 2nd argument: output file

# compiler, link flags and libraries of the lattiflow_cavity example
block=$(awk '/^build lattiflow_cavity:/{p=1;next} p&&/^build /{exit} p' "$BUILD/build.ninja")
get() { printf '%s\n' "$block" | sed -n "s/^  $1 = //p"; }
LINK_FLAGS=$(get LINK_FLAGS | sed 's/-Wl,--dependency-file=[^ ]*//')
LINK_LIBRARIES=$(get LINK_LIBRARIES)
LINKER=$(awk '/^rule CXX_EXECUTABLE_LINKER__lattiflow_cavity/{p=1;next} p&&/command =/{print;exit}' \
           "$BUILD/CMakeFiles/rules.ninja" | sed 's/.*&& \(.*\) \$FLAGS.*/\1/')
CXX=$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$BUILD/CMakeCache.txt")

ROOT=$PWD
OBJ=$(mktemp --suffix=.o)
cd "$BUILD"  # the library paths are relative to the build directory
"$CXX" -O2 -std=c++20 -I"$ROOT/include" -c "$SRC" -o "$OBJ"
# shellcheck disable=SC2086
$LINKER -O2 $LINK_FLAGS "$OBJ" -o "$OUT" $LINK_LIBRARIES
rm -f "$OBJ"
echo "built $OUT"
