#!/usr/bin/env bash
# Print the ccache that Big Sky builds compile through: an installed one, or a pinned static binary fetched once into
# the user's cache directory, where every checkout and worktree finds it. Prints nothing where neither is available,
# and the build then compiles without a cache.
set -euo pipefail

if command -v ccache; then
  exit 0
fi
[ "$(uname -sm)" = "Linux x86_64" ] || exit 0

NAME="ccache-4.14.4-linux-x86_64-musl-static"
SHA256="fd8e69ccb112308b60e4d2af96dab4f862f92118d115a10510bd6bfd8f52285b"
DIR="${XDG_CACHE_HOME:-$HOME/.cache}/bigsky"
if [ ! -x "$DIR/$NAME/ccache" ]; then
  mkdir -p "$DIR/$NAME"
  TMP="$(mktemp -d "$DIR/.fetch.XXXXXX")"
  trap 'rm -rf "$TMP"' EXIT
  if ! { curl -fsSL "https://github.com/ccache/ccache/releases/download/v4.14.4/$NAME.tar.xz" -o "$TMP/ccache.tar.xz" &&
         echo "$SHA256  $TMP/ccache.tar.xz" | sha256sum --check --quiet >&2 &&
         tar -xJf "$TMP/ccache.tar.xz" -C "$TMP" "$NAME/ccache" &&
         mv -f "$TMP/$NAME/ccache" "$DIR/$NAME/ccache"; }; then
    echo "Could not fetch ccache; compiling without a cache." >&2
    exit 0
  fi
fi
echo "$DIR/$NAME/ccache"
