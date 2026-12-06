#!/usr/bin/env bash
# Script watchdog cross-host check: the watchdog rules hold on native and on
# wasm (Node). Two steps:
#
#   1. native (dev)     tests/watchdog.rs
#   2. wasm   (release) tests/watchdog.rs — wasm-bindgen-test under Node
#
# The wasm build of the binding imports the QuickJS clock from the host
# (`env.__rquickjs_host_now_us`); the hand-off package resolves that import
# through its env.js, and the Node test runner needs the same module on its
# search path. This script stages it in a temporary directory and points
# NODE_PATH at it; nothing is written into the repository.
#
# Dependencies: the wasm32-unknown-unknown target and `wasm-bindgen-test-runner`
# on PATH. Fail-closed: any missing dependency or red test exits non-zero.
set -euo pipefail

cd "$(dirname "$0")/.."

STAGE="$(mktemp -d -t colina-watchdog-check.XXXXXX)"
LOG="$(mktemp -t colina-watchdog-check.XXXXXX.log)"
trap 'rm -rf "$STAGE"; rm -f "$LOG"' EXIT

fail() {
  echo "FAIL watchdog-check: $1" >&2
  exit 1
}

rustup target list --installed 2>/dev/null | grep -qx 'wasm32-unknown-unknown' \
  || fail "the wasm32-unknown-unknown target is not installed (rustup target add wasm32-unknown-unknown)"
command -v wasm-bindgen-test-runner >/dev/null 2>&1 \
  || fail "wasm-bindgen-test-runner not found on PATH"

# Same contract as assets/js/env.js (an ES module), in the CommonJS form the
# Node runner loads.
cat >"$STAGE/env.js" <<'JS'
module.exports = {
  __rquickjs_host_now_us: () => Date.now() * 1000,
};
JS

step() {
  local name="$1"
  shift
  local t0
  t0=$(date +%s)
  if ! "$@" >"$LOG" 2>&1; then
    echo "FAIL watchdog-check: $name" >&2
    tail -15 "$LOG" >&2
    exit 1
  fi
  echo "ok $name ($(( $(date +%s) - t0 ))s)"
}

wasm_watchdog() {
  NODE_PATH="$STAGE" \
    cargo test --release --target wasm32-unknown-unknown -p colina-binding --test watchdog
}

step "native-dev watchdog" cargo test -p colina-binding --test watchdog
step "wasm-node-release watchdog" wasm_watchdog

echo "WATCHDOG CHECK OK: native(dev) + wasm(Node,release) pass tests/watchdog.rs"
