#!/usr/bin/env bash
# Determinism check: native compares the checked-in goldens and baked fixtures
# bit for bit; wasm checks that two runs on the same host agree (same build,
# same platform, same seed, same input). Native and wasm are no longer
# required to match each other.
#
#   1. native (dev)      det_golden  — colina-engine/tests/det_golden.rs
#   2. native (dev)      det_script  — colina-binding/tests/det_script.rs
#   3. native (dev)      det_settle  — colina-binding/tests/det_settle.rs
#   4. native (dev)      det_fuzz    — colina-binding/tests/det_fuzz.rs
#   5. native (dev)      det_audio   — colina-audio/tests/det_audio.rs
#   6. native (release)  det_golden
#   7. wasm   (release)  det_golden  — wasm-bindgen-test under Node
#   8. wasm   (release)  det_script  — QuickJS clock import staged on NODE_PATH
#   9. wasm   (release)  det_settle  — QuickJS clock import staged on NODE_PATH
#  10. wasm   (release)  det_fuzz    — same staging as det_script
#  11. wasm   (release)  det_audio   — same staging as det_script
#  12. wasm   (release)  baked_bytes — colina-asset/tests/baked_bytes.rs
#
# Dependencies: the wasm32-unknown-unknown target and `wasm-bindgen-test-runner`
# on PATH. The runner wiring itself lives in the local, untracked
# `.cargo/config.toml`; CI does not run this script yet.
#
# Regenerate the goldens (native only, never from wasm):
#   cargo test -p colina-engine --test det_golden -- --ignored regenerate_golden
#   cargo test -p colina-binding --test det_script -- --ignored regenerate_golden
#   cargo test -p colina-binding --test det_settle -- --ignored regenerate_golden
#   cargo test -p colina-binding --test det_fuzz -- --ignored regenerate_golden
# Then rerun this script and state the reason in the commit body.
#
# Fail-closed: any missing dependency or red test exits non-zero.
set -euo pipefail

cd "$(dirname "$0")/.."

ENGINE_GOLDEN="crates/colina-engine/tests/fixtures/det_golden.txt"
SCRIPT_GOLDEN="crates/colina-binding/tests/fixtures/det_script_golden.txt"
SETTLE_GOLDEN="crates/colina-binding/tests/fixtures/det_settle_golden.txt"
FUZZ_GOLDEN="crates/colina-binding/tests/fixtures/det_fuzz_golden.txt"
AUDIO_GOLDEN="crates/colina-audio/tests/fixtures/det_audio_golden.txt"
LOG="$(mktemp -t colina-det-check.XXXXXX.log)"
STAGE="$(mktemp -d -t colina-det-check-env.XXXXXX)"
trap 'rm -rf "$STAGE"; rm -f "$LOG"' EXIT

# Same contract as the hand-off package's env.js (an ES module), in the
# CommonJS form the Node test runner loads. The script VM imports its clock.
cat >"$STAGE/env.js" <<'JS'
module.exports = {
  __rquickjs_host_now_us: () => Date.now() * 1000,
};
JS

fail() {
  echo "FAIL det-check: $1" >&2
  exit 1
}

# preflight ------------------------------------------------------------------
[ -f "$ENGINE_GOLDEN" ] || fail "missing golden file $ENGINE_GOLDEN"
[ -f "$SCRIPT_GOLDEN" ] || fail "missing golden file $SCRIPT_GOLDEN"
[ -f "$SETTLE_GOLDEN" ] || fail "missing golden file $SETTLE_GOLDEN"
[ -f "$FUZZ_GOLDEN" ] || fail "missing golden file $FUZZ_GOLDEN"
[ -f "$AUDIO_GOLDEN" ] || fail "missing golden file $AUDIO_GOLDEN"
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
    echo "FAIL det-check: $name" >&2
    tail -15 "$LOG" >&2
    exit 1
  fi
  echo "ok $name ($(( $(date +%s) - t0 ))s)"
}

step "native-dev det_golden" \
  cargo test -p colina-engine --test det_golden
step "native-dev det_script" \
  cargo test -p colina-binding --test det_script
step "native-dev det_settle" \
  cargo test -p colina-binding --test det_settle
step "native-dev det_fuzz" \
  cargo test -p colina-binding --test det_fuzz
step "native-dev det_audio" \
  cargo test -p colina-audio --test det_audio
step "native-release det_golden" \
  cargo test --release -p colina-engine --test det_golden
step "wasm-node-release det_golden" \
  cargo test --release --target wasm32-unknown-unknown -p colina-engine --test det_golden
step "wasm-node-release det_script" \
  env NODE_PATH="$STAGE" cargo test --release --target wasm32-unknown-unknown -p colina-binding --test det_script
step "wasm-node-release det_settle" \
  env NODE_PATH="$STAGE" cargo test --release --target wasm32-unknown-unknown -p colina-binding --test det_settle
step "wasm-node-release det_fuzz" \
  env NODE_PATH="$STAGE" cargo test --release --target wasm32-unknown-unknown -p colina-binding --test det_fuzz
step "wasm-node-release det_audio" \
  cargo test --release --target wasm32-unknown-unknown -p colina-audio --test det_audio
step "wasm-node-release baked_bytes" \
  cargo test --release --target wasm32-unknown-unknown -p colina-asset --test baked_bytes

echo "DET CHECK OK: native(dev) det_golden + det_script + det_settle + det_fuzz + det_audio, native(release) det_golden == goldens; wasm(Node) det_golden + det_script + det_settle + det_fuzz + det_audio reproducible on the same host; wasm(Node) baked_bytes == baked fixtures"
