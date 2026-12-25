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

# Locate Embree 4.4.0
EMBREE_ROOT=""
if [[ -n "${EMBREE_DIR:-}" && -f "${EMBREE_DIR}/lib/libembree4.so" ]]; then
    EMBREE_ROOT="${EMBREE_DIR}"
elif [[ -f "${ROOT_DIR}/third_party/embree-4.4.0/lib/libembree4.so" ]]; then
    EMBREE_ROOT="${ROOT_DIR}/third_party/embree-4.4.0"
else
    echo "ERROR: Could not locate third_party/embree-4.4.0/lib/libembree4.so (set EMBREE_DIR)" >&2
    exit 1
fi

# Locate Intel OIDN 2.3.3
OIDN_ROOT=""
if [[ -n "${OIDN_DIR:-}" && -f "${OIDN_DIR}/lib/libOpenImageDenoise.so" ]]; then
    OIDN_ROOT="${OIDN_DIR}"
elif [[ -f "${ROOT_DIR}/third_party/oidn-2.3.3/lib/libOpenImageDenoise.so" ]]; then
    OIDN_ROOT="${ROOT_DIR}/third_party/oidn-2.3.3"
else
    echo "ERROR: Could not locate third_party/oidn-2.3.3/lib/libOpenImageDenoise.so (set OIDN_DIR)" >&2
    exit 1
fi

CC="${CC:-clang}"
CXX="${CXX:-clang++}"

mkdir -p "${OUT_DIR}"

EMBREE_OIDN_SO="${OUT_DIR}/libbigsky_embree_oidn.so"
EMBREE_OIDN_SO_TMP="${OUT_DIR}/libbigsky_embree_oidn.so.tmp.$$"
SCENE_BRIDGE_SO="${OUT_DIR}/libsierra_scene_bridge.so"
SCENE_BRIDGE_SO_TMP="${OUT_DIR}/libsierra_scene_bridge.so.tmp.$$"
TEST_BIN="${OUT_DIR}/test_sierra_scene_bridge"
TEST_BIN_TMP="${OUT_DIR}/test_sierra_scene_bridge.tmp.$$"

echo "[scene_bridge] Building ${EMBREE_OIDN_SO} (Embree=${EMBREE_ROOT}, OIDN=${OIDN_ROOT})"
"${CC}" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared \
    -I"${SCRIPT_DIR}" \
    -I"${EMBREE_ROOT}/include" \
    -I"${OIDN_ROOT}/include" \
    "${SCRIPT_DIR}/embree_oidn_bridge.c" \
    -L"${EMBREE_ROOT}/lib" -L"${OIDN_ROOT}/lib" \
    -Wl,--no-as-needed -lembree4 -lOpenImageDenoise -lm -lpthread -ldl \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"${EMBREE_ROOT}/lib" \
    -Wl,-rpath,"${OIDN_ROOT}/lib" \
    -o "${EMBREE_OIDN_SO_TMP}"
mv -f "${EMBREE_OIDN_SO_TMP}" "${EMBREE_OIDN_SO}"

echo "[scene_bridge] Building ${SCENE_BRIDGE_SO} (libsierra_core=${SIERRA_CORE_DIR})"
"${CXX}" -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared \
    -I"${ROOT_DIR}/include" \
    -I"${SCRIPT_DIR}" \
    "${SCRIPT_DIR}/sierra_scene_bridge.cpp" \
    -L"${OUT_DIR}" -L"${SIERRA_CORE_DIR}" -L"${EMBREE_ROOT}/lib" -L"${OIDN_ROOT}/lib" \
    -Wl,--no-as-needed -lsierra_core -lbigsky_embree_oidn -lembree4 -lOpenImageDenoise -ldl -lpthread \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"${SIERRA_CORE_DIR}" \
    -Wl,-rpath,"${EMBREE_ROOT}/lib" \
    -Wl,-rpath,"${OIDN_ROOT}/lib" \
    -o "${SCENE_BRIDGE_SO_TMP}"
mv -f "${SCENE_BRIDGE_SO_TMP}" "${SCENE_BRIDGE_SO}"

echo "[scene_bridge] Building ${TEST_BIN}"
"${CC}" -std=c11 -O2 -Wall -Wextra -Werror \
    -I"${SCRIPT_DIR}" \
    "${SCRIPT_DIR}/test_scene_bridge.c" \
    -L"${OUT_DIR}" -lsierra_scene_bridge -lbigsky_embree_oidn -lm -lpthread \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"${OUT_DIR}" \
    -Wl,-rpath,"${SIERRA_CORE_DIR}" \
    -Wl,-rpath,"${EMBREE_ROOT}/lib" \
    -Wl,-rpath,"${OIDN_ROOT}/lib" \
    -o "${TEST_BIN_TMP}"
mv -f "${TEST_BIN_TMP}" "${TEST_BIN}"

echo "[scene_bridge] Running ${TEST_BIN}"
"${TEST_BIN}"
