#!/usr/bin/env bash
# Build the native bake command and print its absolute path.
#
# Usage: bash tools/build-bake.sh
#
# The command reads a bake plan or index rows as JSON on stdin and writes the
# result as JSON on stdout (exit 0 all done, 1 a bake failed, 2 bad invocation
# or input). Cargo progress and diagnostics stay on stderr, so a caller can do:
#
#   BAKE="$(bash tools/build-bake.sh)"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
case "$TARGET_DIR" in
  /*) ;;
  *) TARGET_DIR="$CALLER_PWD/$TARGET_DIR" ;;
esac

cd "$ROOT"
CARGO_TARGET_DIR="$TARGET_DIR" cargo build -p colina-asset --bin colina-bake

echo "$TARGET_DIR/debug/colina-bake"
