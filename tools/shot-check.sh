#!/usr/bin/env bash
# Screenshot golden gate: every render end captures the same reference frame,
# and one Rust implementation checks the capture (structure + baseline PNG).
#
#   native-metal — the shared renderer offscreen on this machine's Metal
#                  backend, no window and no surface.
#   wasm-webgpu  — the hand-off wasm package (dev profile) in headless Chrome
#                  over WebGPU; the page hands the pixels to a local collector.
#
# The comparison lives in crates/colina-render/tests/shot_golden.rs and is an
# `#[ignore]` test, so `cargo test --workspace` and the L0 gate never need a
# GPU or a browser.
#
# Record or refresh a baseline only after an intentional rendering change:
#   1. run this script (a missing baseline is red and keeps the capture), or
#      run the native capture with COLINA_SHOT_OUT=<file>
#   2. COLINA_SHOT_CAPTURE=<file> cargo test -p colina-render --test shot_golden \
#        -- --ignored --exact --nocapture record_shot
#   3. rerun this script and record the reason in the DevLog.
#
# A capture whose actual backend is not the one this round requires is red;
# a software adapter is never substituted. Fail-closed: a missing Chrome,
# missing python3, missing baseline or failed check exits non-zero.
set -euo pipefail
cd "$(dirname "$0")/.."

CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
RUN="$(mktemp -d "${TMPDIR:-/tmp}/colina-shot.XXXXXX")"
STAGE="$RUN/package"
CHROME_PID=""
COLLECTOR=""
SUCCESS=0

stop_chrome() {
  if [ -n "$CHROME_PID" ]; then
    kill "$CHROME_PID" 2>/dev/null || true
    wait "$CHROME_PID" 2>/dev/null || true
    CHROME_PID=""
  fi
}

stop_collector() {
  if [ -n "$COLLECTOR" ]; then
    kill "$COLLECTOR" 2>/dev/null || true
    wait "$COLLECTOR" 2>/dev/null || true
    COLLECTOR=""
  fi
}

cleanup() {
  stop_chrome
  stop_collector
  if [ "$SUCCESS" -eq 1 ]; then
    rm -rf "$RUN"
  else
    echo "run directory kept: $RUN" >&2
  fi
}
trap cleanup EXIT

fail() {
  echo "FAIL shot-check: $1" >&2
  exit 1
}

# Preflight -----------------------------------------------------------------
[ -x "$CHROME" ] || fail "headless Chrome not found at $CHROME (set CHROME to override)"
command -v python3 >/dev/null 2>&1 || fail "python3 not on PATH"
command -v wasm-bindgen >/dev/null 2>&1 || fail "wasm-bindgen not on PATH"

# Native rounds: the same crate code path, offscreen on Metal ---------------
t0=$(date +%s)
if ! COLINA_SHOT_END=native-metal \
  cargo test -p colina-render --test shot_golden -- \
  --ignored --nocapture native_end_ 2>&1 | tee "$RUN/check-native.log"; then
  fail "native-metal golden check"
fi
echo "ok native-metal golden ($(( $(date +%s) - t0 ))s)"

# Build the hand-off package into the staging directory ----------------------
mkdir -p "$STAGE"
t0=$(date +%s)
if ! COLINA_WASM_OUT="$STAGE" bash tools/build-wasm.sh dev >"$RUN/build.log" 2>&1; then
  tail -30 "$RUN/build.log" >&2
  fail "wasm package build"
fi
cp tools/shot/index.html tools/shot/shot.js "$STAGE/"
echo "ok wasm package ($(( $(date +%s) - t0 ))s)"

# Serve the package and collect one capture --------------------------------
python3 -I tools/shot/collect.py \
  --root "$STAGE" \
  --out "$RUN/wasm-webgpu.shot" \
  --error "$RUN/harness-error.txt" \
  --port-file "$RUN/port" >"$RUN/collector.log" 2>&1 &
COLLECTOR=$!
for _ in $(seq 1 200); do
  [ -s "$RUN/port" ] && break
  if ! kill -0 "$COLLECTOR" 2>/dev/null; then
    tail -20 "$RUN/collector.log" >&2
    fail "collector did not start"
  fi
  sleep 0.05
done
[ -s "$RUN/port" ] || fail "collector did not report a port"
PORT="$(cat "$RUN/port")"

t0=$(date +%s)
"$CHROME" --headless=new --no-first-run --no-default-browser-check \
  --user-data-dir="$RUN/chrome-profile" --window-size=1280,720 \
  "http://127.0.0.1:$PORT/" >"$RUN/chrome.log" 2>&1 &
CHROME_PID=$!

deadline=$(( $(date +%s) + 120 ))
while [ ! -s "$RUN/wasm-webgpu.shot" ]; do
  if [ -s "$RUN/harness-error.txt" ]; then
    echo "--- harness error" >&2
    cat "$RUN/harness-error.txt" >&2
    tail -30 "$RUN/chrome.log" >&2
    fail "the harness could not capture the frame"
  fi
  if ! kill -0 "$CHROME_PID" 2>/dev/null; then
    tail -30 "$RUN/chrome.log" >&2
    fail "Chrome exited before a capture"
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    tail -30 "$RUN/chrome.log" >&2
    fail "timed out waiting for the capture"
  fi
  sleep 0.2
done
stop_chrome
stop_collector
echo "ok wasm capture ($(( $(date +%s) - t0 ))s)"

# Compare in Rust (structure + baseline) -----------------------------------
t0=$(date +%s)
if ! COLINA_SHOT_CAPTURE="$RUN/wasm-webgpu.shot" COLINA_SHOT_END=wasm-webgpu \
  cargo test -p colina-render --test shot_golden -- \
  --ignored --exact --nocapture web_shot_matches_baseline 2>&1 | tee "$RUN/check-wasm.log"; then
  fail "wasm-webgpu golden check"
fi
echo "ok wasm-webgpu golden ($(( $(date +%s) - t0 ))s)"

ENDS="native-metal wasm-webgpu"
SUCCESS=1
echo "SHOT CHECK OK: $ENDS"
