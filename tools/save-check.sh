#!/usr/bin/env bash
# Save check: native compares the three fixtures byte for byte; wasm checks
# that its own save and load round trips are reproducible on the same host
# (same build, same platform, same seed, same input), not that wasm matches
# the native fixtures. The world save is written at its current body version;
# the in-process v1 layout tests live in `colina-engine` (no binding fixture).
#
#   1. native (dev)      save_golden    — crates/colina-save/tests/save_golden.rs
#   2. native (release)  save_golden    — matches the container fixture
#   3. wasm   (release)  save_golden    — same-host reproducibility
#   4. native (dev)      world_save     — matches world_save_v2.bin
#   5. wasm   (release)  world_save     — same-host reproducibility
#   6. native (dev)      swarm_save     — matches swarm_save_v2.bin
#   7. wasm   (release)  swarm_save     — same-host reproducibility
#
# Dependencies: the wasm32-unknown-unknown target and `wasm-bindgen-test-runner`
# on PATH. The runner wiring itself lives in the local, untracked
# `.cargo/config.toml`; CI does not run this script yet.
#
# Regenerate the fixtures (native only, never from wasm):
#   cargo test -p colina-save --test save_golden -- --ignored regenerate_golden
#   cargo test -p colina-binding --test save_roundtrip -- --ignored regenerate_golden
#   cargo test -p colina-binding --test swarm_save_roundtrip -- --ignored regenerate_golden
# Then rerun this script and state the reason in the commit body.
#
# Fail-closed: any missing dependency or red test exits non-zero.
set -euo pipefail

cd "$(dirname "$0")/.."

GOLDEN="crates/colina-save/tests/fixtures/save_v1.bin"
WORLD_GOLDEN="crates/colina-binding/tests/fixtures/world_save_v2.bin"
SWARM_GOLDEN="crates/colina-binding/tests/fixtures/swarm_save_v2.bin"
LOG="$(mktemp -t colina-save-check.XXXXXX.log)"
STAGE="$(mktemp -d -t colina-save-check-env.XXXXXX)"
trap 'rm -rf "$STAGE"; rm -f "$LOG"' EXIT

fail() {
  echo "FAIL save-check: $1" >&2
  exit 1
}

# preflight ------------------------------------------------------------------
[ -f "$GOLDEN" ] || fail "missing fixture $GOLDEN"
[ -f "$WORLD_GOLDEN" ] || fail "missing fixture $WORLD_GOLDEN"
[ -f "$SWARM_GOLDEN" ] || fail "missing fixture $SWARM_GOLDEN"
if ! rustup target list --installed 2>/dev/null | grep -qx 'wasm32-unknown-unknown'; then
  fail "the wasm32-unknown-unknown target is not installed (rustup target add wasm32-unknown-unknown)"
fi
if ! command -v wasm-bindgen-test-runner >/dev/null 2>&1; then
  fail "wasm-bindgen-test-runner not found on PATH"
fi

# The wasm binding imports the QuickJS clock from the host; the Node test
# runner needs the same CommonJS module on its search path.
cat >"$STAGE/env.js" <<'JS'
module.exports = {
  __rquickjs_host_now_us: () => Date.now() * 1000,
};
JS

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

world_save_wasm() {
  NODE_PATH="$STAGE" \
    cargo test --release --target wasm32-unknown-unknown -p colina-binding --test save_roundtrip
}

swarm_save_wasm() {
  NODE_PATH="$STAGE" \
    cargo test --release --target wasm32-unknown-unknown -p colina-binding --test swarm_save_roundtrip
}

step "native-dev world_save" \
  cargo test -p colina-binding --test save_roundtrip
step "wasm-node-release world_save" world_save_wasm
step "native-dev swarm_save" \
  cargo test -p colina-binding --test swarm_save_roundtrip
step "wasm-node-release swarm_save" swarm_save_wasm

echo "SAVE CHECK OK: native save_golden(dev/release) / world_save / swarm_save == fixtures; wasm save_golden / world_save / swarm_save reproducible on the same host"
