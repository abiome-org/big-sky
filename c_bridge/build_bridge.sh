#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${ROOT_DIR}/build"

# Locate prebuilt libsierra_core.so: prefer $BIGSKY_BUILD_DIR, then local ./build.
SIERRA_CORE_DIR=""
if [[ -n "${BIGSKY_BUILD_DIR:-}" && -f "${BIGSKY_BUILD_DIR}/libsierra_core.so" ]]; then
    SIERRA_CORE_DIR="${BIGSKY_BUILD_DIR}"
elif [[ -f "${OUT_DIR}/libsierra_core.so" ]]; then
    SIERRA_CORE_DIR="${OUT_DIR}"
else
    echo "ERROR: Could not locate libsierra_core.so in ./build or \$BIGSKY_BUILD_DIR" >&2
    exit 1
fi

CXX="${CXX:-clang++}"
CC="${CC:-clang}"

mkdir -p "${OUT_DIR}"

BRIDGE_SO="${OUT_DIR}/libsierra_asset_bridge.so"
BRIDGE_SO_TMP="${OUT_DIR}/libsierra_asset_bridge.so.tmp.$$"
TEST_BIN="${OUT_DIR}/test_sierra_bridge"
TEST_BIN_TMP="${OUT_DIR}/test_sierra_bridge.tmp.$$"

echo "[c_bridge] Building ${BRIDGE_SO} (linking libsierra_core.so from ${SIERRA_CORE_DIR})"
"${CXX}" -std=c++20 -O3 -Wall -Wextra -fPIC -shared \
    -I"${ROOT_DIR}/include" \
    -I"${SCRIPT_DIR}" \
    "${SCRIPT_DIR}/sierra_asset_bridge.cpp" \
    -L"${SIERRA_CORE_DIR}" -lsierra_core -ldl -lpthread \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"${SIERRA_CORE_DIR}" \
    -o "${BRIDGE_SO_TMP}"
mv -f "${BRIDGE_SO_TMP}" "${BRIDGE_SO}"

echo "[c_bridge] Building ${TEST_BIN}"
"${CC}" -std=c11 -O2 -Wall -Wextra \
    -I"${SCRIPT_DIR}" \
    "${SCRIPT_DIR}/test_bridge.c" \
    -L"${OUT_DIR}" -lsierra_asset_bridge -lm \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"${OUT_DIR}" \
    -Wl,-rpath,"${SIERRA_CORE_DIR}" \
    -o "${TEST_BIN_TMP}"
mv -f "${TEST_BIN_TMP}" "${TEST_BIN}"

echo "[c_bridge] Running ${TEST_BIN}"
"${TEST_BIN}"
