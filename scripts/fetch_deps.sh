#!/usr/bin/env bash
set -euo pipefail

for cmd in curl tar; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: required tool '$cmd' not found on PATH." >&2
    exit 1
  fi
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP_DIR="$ROOT_DIR/third_party"
mkdir -p "$TP_DIR/stb"

TMP_ROOT="$(mktemp -d "${TP_DIR}/.fetch.XXXXXX")"
trap 'rm -rf "$TMP_ROOT"' EXIT

EMBREE_VER="4.4.0"
EMBREE_DIR="$TP_DIR/embree-${EMBREE_VER}"
if [ ! -f "$EMBREE_DIR/include/embree4/rtcore.h" ]; then
  echo "Fetching Intel Embree ${EMBREE_VER}..."
  mkdir -p "$TMP_ROOT/embree"
  curl -fL --retry 3 "https://github.com/RenderKit/embree/releases/download/v${EMBREE_VER}/embree-${EMBREE_VER}.x86_64.linux.tar.gz" \
    | tar -xz -C "$TMP_ROOT/embree"
  rm -rf "$EMBREE_DIR"
  mv "$TMP_ROOT/embree" "$EMBREE_DIR"
fi

OIDN_VER="2.3.3"
OIDN_DIR="$TP_DIR/oidn-${OIDN_VER}"
if [ ! -f "$OIDN_DIR/include/OpenImageDenoise/oidn.h" ]; then
  echo "Fetching Intel OpenImageDenoise ${OIDN_VER}..."
  mkdir -p "$TMP_ROOT/oidn"
  curl -fL --retry 3 "https://github.com/RenderKit/oidn/releases/download/v${OIDN_VER}/oidn-${OIDN_VER}.x86_64.linux.tar.gz" \
    | tar -xz --strip-components=1 -C "$TMP_ROOT/oidn"
  rm -rf "$OIDN_DIR"
  mv "$TMP_ROOT/oidn" "$OIDN_DIR"
fi

STB_COMMIT="f1c79c02822848a9bed4315b12c8c8f3761e1296"
for hdr in stb_image_write.h stb_image.h; do
  if [ ! -f "$TP_DIR/stb/${hdr}" ]; then
    echo "Fetching ${hdr}..."
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/nothings/stb/${STB_COMMIT}/${hdr}" \
      -o "$TMP_ROOT/${hdr}"
    mv "$TMP_ROOT/${hdr}" "$TP_DIR/stb/${hdr}"
  fi
done

echo "Dependencies ready under $TP_DIR"
