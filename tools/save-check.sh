#!/usr/bin/env bash
# Save-container cross-host check: one fixture, three host profiles, all
# compared byte for byte.
#
#   1. native (dev)      save_golden  — crates/colina-save/tests/save_golden.rs
#   2. native (release)  save_golden
#   3. wasm   (release)  save_golden  — wasm-bindgen-test under Node
#
# Dependencies: the wasm32-unknown-unknown target and `wasm-bindgen-test-runner`
# on PATH. The runner wiring itself lives in the local, untracked
# `.cargo/config.toml`; CI does not run this script yet.
#
# Regenerate the fixture (native only, never from wasm):
#   cargo test -p colina-save --test save_golden -- --ignored regenerate_golden
# Then record the reason in the DevLog and rerun this script.
#
# Fail-closed: any missing dependency or red test exits non-zero.
set -euo pipefail

cd "$(dirname "$0")/.."

GOLDEN="crates/colina-save/tests/fixtures/save_v1.bin"
LOG="$(mktemp -t colina-save-check.XXXXXX.log)"
trap 'rm -f "$LOG"' EXIT

fail() {
  echo "FAIL save-check: $1" >&2
  exit 1
}

# preflight ------------------------------------------------------------------
[ -f "$GOLDEN" ] || fail "missing fixture $GOLDEN"
if ! rustup target list --installed 2>/dev/null | grep -qx 'wasm32-unknown-unknown'; then
  fail "the wasm32-unknown-unknown target is not installed (rustup target add wasm32-unknown-unknown)"
fi
if ! command -v wasm-bindgen-test-runner >/dev/null 2>&1; then
  fail "wasm-bindgen-test-runner not found on PATH"
fi

# steps ----------------------------------------------------------------------
step() {
  local name="$1"
  shift
  local t0
  t0=$(date +%s)
  if ! "$@" >"$LOG" 2>&1; then
    echo "FAIL save-check: $name" >&2
    tail -15 "$LOG" >&2
    exit 1
  fi
  echo "ok $name ($(( $(date +%s) - t0 ))s)"
}

step "native-dev save_golden" \
  cargo test -p colina-save --test save_golden
step "native-release save_golden" \
  cargo test --release -p colina-save --test save_golden
step "wasm-node-release save_golden" \
  cargo test --release --target wasm32-unknown-unknown -p colina-save --test save_golden

echo "SAVE CHECK OK: native(dev) + native(release) + wasm(Node, release) == fixture"
