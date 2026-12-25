#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <path/to/asset.cpp> [output.so]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$1"
BASENAME="$(basename "$SRC" .cpp)"
BUILD_DIR="${SIERRA_BUILD_DIR:-$ROOT_DIR/build}"
OUT="${2:-$BUILD_DIR/assets/${BASENAME}.so}"
mkdir -p "$(dirname "$OUT")"

CXX="${CXX:-clang++}"
if ! command -v "$CXX" >/dev/null 2>&1; then
  CXX="g++"
fi

if [ ! -f "$BUILD_DIR/libsierra_core.so" ]; then
  echo "libsierra_core.so not found in $BUILD_DIR; build Big Sky first with cmake." >&2
  exit 1
fi

# Compile and link separately, because the compile cache holds objects only.
CCACHE="$("$ROOT_DIR/scripts/ccache_path.sh")"
OBJ="$(mktemp --suffix=.o)"
trap 'rm -f "$OBJ"' EXIT
CCACHE_BASEDIR="$ROOT_DIR" ${CCACHE:+"$CCACHE"} "$CXX" -std=c++20 -O3 -march=native -fPIC \
  -Wall -Wextra -Wno-unused-parameter \
  -I"$ROOT_DIR/include" \
  -c "$SRC" -o "$OBJ"
"$CXX" -shared "$OBJ" \
  -L"$BUILD_DIR" -lsierra_core \
  -Wl,-rpath,"\$ORIGIN/..:$BUILD_DIR" \
  -o "$OUT"

echo "Built $OUT"
