#!/usr/bin/env bash
# Dependency-DAG redline (AGENTS.md "architecture redlines"), extended to the
# merged workspace:
#   (a) colina-game dependency closure bans editor/egui (N/A until the crate lands);
#   (b) colina-engine closure bans VM/render/UI/wasm boundaries (engine core knows nothing above it);
#   (c) colina-binding closure bans render/UI/wasm boundaries (the VM facade sees only engine);
#   (d) colina-engine-wasm closure bans UI (wasm host has no UI; editor chrome lives on the TS side).
# Method: cargo tree resolves each crate's normal+build dependency closure; a denied hit = red.
set -euo pipefail
cd "$(dirname "$0")/.."

has_crate() {
  local metadata
  if ! metadata=$(cargo metadata --no-deps --format-version 1 2>/dev/null); then
    echo "FAIL redline: cargo metadata failed (fail closed): probe for $1" >&2
    CARGO_FAILED=1
    STATUS=1
    return 2
  fi
  # `grep -q` exits on the first match, so a pipeline producer would hit a
  # broken pipe and `pipefail` would report healthy cargo output as missing.
  grep -q "\"$1\"" <<<"$metadata"
}

STATUS=0
CARGO_FAILED=0

# (a) colina-game (explicit N/A pass when the crate has not landed yet)
if has_crate colina-game; then
  LEAKS=$(cargo tree -p colina-game -e normal,build --prefix none \
    | awk '{print $1}' | sort -u \
    | grep -E '^(colina-editor|egui|egui-wgpu|egui-winit|egui_dock|egui-notify|egui_extras|egui_commonmark)$' || true)
  if [ -n "$LEAKS" ]; then
    echo "FAIL redline-1(a): colina-game dependency closure contains editor/egui:" >&2
    echo "$LEAKS" >&2; STATUS=1
  else
    echo "PASS redline-1(a): colina-game dependency closure has no editor/egui"
  fi
elif [ "$CARGO_FAILED" -eq 0 ]; then
  echo "PASS redline-1(a) (N/A): workspace has no colina-game crate yet"
fi

# (b)(c)(d) main-line DAG: crate:deny regex
check_closure() {
  local crate="$1" deny="$2" label="$3"
  if ! has_crate "$crate"; then
    if [ "$CARGO_FAILED" -ne 0 ]; then
      return
    fi
    echo "PASS redline-1($label) (N/A): $crate does not exist yet"
    return
  fi
  local deps
  if ! deps=$(cargo tree -p "$crate" -e normal,build --prefix none 2>/dev/null); then
    echo "FAIL redline-1($label): cargo tree failed for $crate (fail closed)" >&2
    CARGO_FAILED=1
    STATUS=1
    return
  fi
  local leaks
  leaks=$(printf '%s\n' "$deps" \
    | awk '{print $1}' | sort -u | grep -E "$deny" || true)
  if [ -n "$leaks" ]; then
    echo "FAIL redline-1($label): $crate dependency closure contains denied entries:" >&2
    echo "$leaks" >&2; STATUS=1
  else
    echo "PASS redline-1($label): $crate dependency closure is clean"
  fi
}

VM_DENY='^(rquickjs|rquickjs-sys)$'
UPPER_DENY='^(wgpu|winit|egui|eframe|web-sys|wasm-bindgen|js-sys|colina-editor|colina-engine-wasm|colina-runtime)$'
UI_DENY='^(egui|eframe|colina-editor)$'

check_closure colina-engine      "$VM_DENY|$UPPER_DENY" b
check_closure colina-binding     "$UPPER_DENY"          c
check_closure colina-engine-wasm "$UI_DENY"             d

# (e) colina-engine must not depend on RNG / entropy crates directly. The full
#     closure cannot be checked: bevy pulls fastrand (bevy_tasks) and getrandom
#     (uuid) transitively, so only the direct dependencies are asserted.
DIRECT_RNG_DENY='^(rand|rand_core|getrandom|fastrand|wyhash|oorandom|nanorand)$'
if ! direct_deps=$(cargo tree -p colina-engine -e normal,build --depth 1 --prefix none 2>/dev/null); then
  echo "FAIL redline (e): cargo tree failed (fail closed)" >&2
  CARGO_FAILED=1
  STATUS=1
else
  direct_rng=$(printf '%s\n' "$direct_deps" \
    | awk '{print $1}' | sort -u | grep -E "$DIRECT_RNG_DENY" || true)
  if [ -n "$direct_rng" ]; then
    echo "FAIL redline (e): colina-engine directly depends on RNG/entropy crates:" >&2
    echo "$direct_rng" >&2; STATUS=1
  else
    echo "PASS redline (e): colina-engine has no direct RNG/entropy dependency"
  fi
fi

# Fail closed: a broken or missing cargo means nothing was actually checked.
if [ "$CARGO_FAILED" -ne 0 ]; then
  echo "FAIL redline: cargo failed, dependency closures were not verified (fail closed)" >&2
  STATUS=1
fi

exit "$STATUS"
