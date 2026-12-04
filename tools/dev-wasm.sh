#!/usr/bin/env bash
# Incremental wasm rebuild loop (viewport compile workflow).
#
# Two-terminal usage:
#   terminal A: COLINA_WASM_OUT=<front-end wasm dir> bash tools/dev-wasm.sh
#   terminal B: the front-end dev server, watching that directory
#
# Polls crate and asset sources and rebuilds with the `wasm-dev` profile
# (incremental on, zero debuginfo): per-crate rebuilds in seconds. A failed
# build keeps the previous package in place; the loop recovers on the next
# change.
#
# The poll stamp is touched before each build, so edits made during a build are
# picked up on the following pass and a failing build does not spin.
set -euo pipefail

cd "$(dirname "$0")/.."
STAMP="target/wasm-dev.stamp"
mkdir -p "$(dirname "$STAMP")"
touch "$STAMP"

while true; do
  changed=$(find crates assets \( -name '*.rs' -o -name '*.wgsl' -o -name '*.toml' \) \
    -newer "$STAMP" -print -quit)
  if [ -n "$changed" ]; then
    touch "$STAMP"
    echo "==> $(date +%H:%M:%S) change detected, rebuilding (wasm-dev)…"
    if bash tools/build-wasm.sh dev; then
      echo "==> $(date +%H:%M:%S) ok — the front-end can reload"
    else
      echo "==> build FAILED (previous package kept); waiting for the next change"
    fi
  fi
  sleep 1
done
