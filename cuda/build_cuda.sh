#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/build/libbigsky_cuda.so}"
TEST_BIN="$ROOT/build/test_bigsky_cuda"
SIERRA_TEST_BIN="$ROOT/build/test_cuda_sierra"
OPTICS_TEST_BIN="$ROOT/build/test_wave_optics"
mkdir -p "$(dirname "$OUT")"

find_nvcc() {
  if [[ -n "${NVCC:-}" && -x "$NVCC" ]]; then
    echo "$NVCC"; return 0
  fi
  if command -v nvcc >/dev/null 2>&1; then
    command -v nvcc; return 0
  fi
  for cand in \
    "${CUDA_HOME:-}/bin/nvcc" \
    "${CUDA_PATH:-}/bin/nvcc" \
    /usr/local/cuda/bin/nvcc \
    /opt/cuda/bin/nvcc; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      echo "$cand"; return 0
    fi
  done
  return 1
}

NVCC_BIN="$(find_nvcc)" || {
  echo "error: nvcc not found (set NVCC=/path/to/nvcc or CUDA_HOME)" >&2
  exit 1
}

CUDA_ROOT="$(cd "$(dirname "$NVCC_BIN")/.." && pwd)"
ARCH="${BIGSKY_CUDA_ARCH:-sm_86}"

TMP_DIR="$(mktemp -d "$ROOT/build/cuda.XXXXXX")"
TMP_OUT="$OUT.tmp.$$"
TMP_TEST="$TEST_BIN.tmp.$$"
TMP_SIERRA_TEST="$SIERRA_TEST_BIN.tmp.$$"
TMP_OPTICS_TEST="$OPTICS_TEST_BIN.tmp.$$"
trap 'rm -rf "$TMP_DIR"; rm -f "$TMP_OUT" "$TMP_TEST" "$TMP_SIERRA_TEST" "$TMP_OPTICS_TEST"' EXIT

CC_BIN="${CC:-cc}"
NVCC_FLAGS=(-O3 --split-compile=8 -arch="$ARCH" -Xcompiler "-fPIC,-Wall,-Wextra" -I"$ROOT/cuda")

echo "Building $OUT with $NVCC_BIN (-arch=$ARCH, static cudart)..."
PIDS=()
for unit in trace physics post; do
  "$NVCC_BIN" "${NVCC_FLAGS[@]}" -c "$ROOT/cuda/bigsky_cuda_$unit.cu" -o "$TMP_DIR/$unit.o" & PIDS+=($!)
done
"$NVCC_BIN" "${NVCC_FLAGS[@]}" -use_fast_math -c "$ROOT/cuda/bigsky_cuda_sierra.cu" -o "$TMP_DIR/sierra.o" & PIDS+=($!)
"$NVCC_BIN" "${NVCC_FLAGS[@]}" -use_fast_math -c "$ROOT/cuda/bigsky_cuda_optics_v3.cu" -o "$TMP_DIR/optics_v3.o" & PIDS+=($!)
# The same file holds the OptiX programs, which the driver compiles from PTX at run time.
"$NVCC_BIN" "${NVCC_FLAGS[@]}" -use_fast_math -ptx -DSIERRA_OPTIX_PROGRAMS \
  "$ROOT/cuda/bigsky_cuda_sierra.cu" -o "$TMP_DIR/optix.ptx" & PIDS+=($!)
for pid in "${PIDS[@]}"; do wait "$pid"; done

"$CC_BIN" -c -x assembler - -o "$TMP_DIR/optix_ptx.o" <<EOF
.section .rodata
.globl kSierraOptixPtx, kSierraOptixPtxEnd
.hidden kSierraOptixPtx, kSierraOptixPtxEnd
kSierraOptixPtx:
.incbin "$TMP_DIR/optix.ptx"
kSierraOptixPtxEnd:
.section .note.GNU-stack, "", @progbits
EOF

"$NVCC_BIN" -O3 -arch="$ARCH" --shared "$TMP_DIR"/*.o \
  -L"$CUDA_ROOT/lib" -L"$CUDA_ROOT/lib64" \
  -lcudart_static -lpthread -ldl -lrt \
  -o "$TMP_OUT"
rm -rf "$TMP_DIR"
mv -f "$TMP_OUT" "$OUT"

echo "Built $OUT ($(du -h "$OUT" | cut -f1))"
LDD_OUT="$(ldd "$OUT")"
echo "$LDD_OUT"
if echo "$LDD_OUT" | grep -q '\.venv'; then
  echo "error: $OUT links against a Python virtualenv shared library" >&2
  exit 1
fi
echo "Verified: self-contained runtime linkage in $OUT"

echo "Building $TEST_BIN with $CC_BIN..."
"$CC_BIN" -std=c11 -O3 -Wall -Wextra -Werror \
  -I"$ROOT/cuda" \
  "$ROOT/cuda/test_cuda.c" \
  -L"$(dirname "$OUT")" -Wl,-rpath,"$(dirname "$OUT")" \
  -lbigsky_cuda -lm \
  -o "$TMP_TEST"
mv -f "$TMP_TEST" "$TEST_BIN"

echo "Building $SIERRA_TEST_BIN with $CC_BIN..."
"$CC_BIN" -std=c11 -O3 -Wall -Wextra -Werror \
  -I"$ROOT/cuda" \
  -I"$ROOT/c_bridge" \
  -isystem "$ROOT/third_party/stb" \
  "$ROOT/cuda/test_cuda_sierra.c" \
  -L"$(dirname "$OUT")" -Wl,-rpath,"$(dirname "$OUT")" \
  -lbigsky_cuda -ldl -lm \
  -o "$TMP_SIERRA_TEST"
mv -f "$TMP_SIERRA_TEST" "$SIERRA_TEST_BIN"
echo "Building $OPTICS_TEST_BIN with $CC_BIN..."
"$CC_BIN" -std=c11 -O3 -Wall -Wextra -Werror \
  -I"$ROOT/cuda" \
  "$ROOT/cuda/test_wave_optics.c" \
  -L"$(dirname "$OUT")" -Wl,-rpath,"$(dirname "$OUT")" \
  -lbigsky_cuda -lm \
  -o "$TMP_OPTICS_TEST"
mv -f "$TMP_OPTICS_TEST" "$OPTICS_TEST_BIN"
trap - EXIT

echo "Running $TEST_BIN..."
"$TEST_BIN"

echo "Running $OPTICS_TEST_BIN..."
"$OPTICS_TEST_BIN"

echo "Running $SIERRA_TEST_BIN..."
"$SIERRA_TEST_BIN"

CAUSAL_TEST_BIN="$ROOT/build/test_causal_field"
echo "Building and running $CAUSAL_TEST_BIN..."
"$CC_BIN" -std=c11 -O3 -Wall -Wextra -Werror -I"$ROOT/cuda" "$ROOT/cuda/test_causal_field.c" -lm -o "$CAUSAL_TEST_BIN"
"$CAUSAL_TEST_BIN"
