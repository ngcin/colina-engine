#!/usr/bin/env bash
# Dependency-DAG redline (AGENTS.md "architecture redlines"), extended to the
# merged workspace:
#   (a) colina-game dependency closure bans editor/egui (N/A until the crate lands);
#   (b) colina-engine closure bans VM/render/runtime-UI/wasm boundaries (engine core knows nothing above it);
#   (c) colina-binding closure bans render/runtime-UI/wasm boundaries (the VM facade sees only engine);
#   (d) colina-engine-wasm closure bans editor UI/chrome; runtime UI (`colina-ui`) is host display glue and is allowed.
#   (g) colina-save closure bans VM/render/UI/wasm boundaries (byte framing only; outside the main-line DAG);
#   (h) colina-render closure bans VM/UI (the renderer sees no script and no chrome; the wasm boundary is allowed);
#   (i) colina-asset's native-target closure bans VM/render/UI/wasm boundaries (pure data
#       + decode; hosts own IO and the GPU). Its wasm32 build intentionally reaches the
#       uuid `js` crypto backend (wasm-bindgen/js-sys), which the native check never sees.
#   (j) colina-text's closure bans VM/render/UI/wasm boundaries (fonts and shaping are
#       pure data and pure Rust; hosts own IO and the GPU).
#   (k) colina-ui's closure bans engine/render/VM/wasm/editor crates (the panel layer
#       is a leaf; it knows taffy and its own paint commands, nothing else).
#   (l) colina-fx's closure bans render/VM/runtime-UI/wasm boundaries (the
#       presentation particle pool knows the engine's burst shape and addressed
#       RNG, nothing above the core).
#   (m) colina-audio's default closure bans render/VM/runtime-UI/wasm boundaries
#       (the policy layer knows the engine's command shapes and addressed RNG,
#       nothing above the core) and the native output stack (kira/cpal/symphonia
#       sit behind the non-default `kira` feature).
#   (n) colina-host's closure bans platform, rendering and shell crates (the
#       runtime shared by the native and wasm hosts has no target dependency).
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

# (b)(c)(d)(k) main-line DAG: crate:deny regex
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
UPPER_DENY='^(wgpu|winit|egui|eframe|web-sys|wasm-bindgen|js-sys|colina-editor|colina-engine-wasm|colina-runtime|colina-render|colina-host)$'
HOST_DENY='^(wgpu|winit|egui|eframe|web-sys|wasm-bindgen|js-sys|colina-editor|colina-engine-wasm|colina-runtime|colina-render)$'
UI_DENY='^(egui|eframe|colina-editor)$'
# The runtime panel layer is a leaf above the renderer; only a host may own it.
PANEL_DENY='^colina-ui$'
# (k) pins the other direction: the panel crate reaches no engine or GPU crate.
PANEL_ISOLATION_DENY="$UPPER_DENY|$VM_DENY|^(colina-engine|colina-binding|colina-save|colina-asset|colina-text)$"
# (h) also bans the shared host runtime that sits beside the renderer.
RENDER_DENY="$VM_DENY|$UI_DENY|$PANEL_DENY|colina-host"
# (m) the native output stack is behind colina-audio's non-default `kira` feature.
AUDIO_OUTPUT_DENY='^(kira|cpal|symphonia.*)$'

check_closure colina-engine      "$VM_DENY|$UPPER_DENY|$PANEL_DENY" b
check_closure colina-binding     "$UPPER_DENY|$PANEL_DENY"          c
check_closure colina-engine-wasm "$UI_DENY"                         d
check_closure colina-save        "$VM_DENY|$UPPER_DENY|$PANEL_DENY" g
check_closure colina-render      "$RENDER_DENY"                     h
check_closure colina-asset       "$VM_DENY|$UPPER_DENY|$PANEL_DENY" i
check_closure colina-text        "$VM_DENY|$UPPER_DENY|$PANEL_DENY" j
check_closure colina-ui          "$PANEL_ISOLATION_DENY"            k
check_closure colina-fx          "$VM_DENY|$UPPER_DENY|$PANEL_DENY"  l
check_closure colina-audio       "$VM_DENY|$UPPER_DENY|$PANEL_DENY|$AUDIO_OUTPUT_DENY" m
check_closure colina-host        "$HOST_DENY"                         n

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

# (f) every path dependency resolves inside this repository. A path pointing
#     outside would tie the public build to a library that is not published
#     here (a private sibling checkout), and the repository would stop being
#     self-contained.
ROOT="$(pwd)"
if ! OUTSIDE=$(cargo metadata --format-version 1 2>/dev/null | python3 -I -c '
import json, os, sys
root = os.path.realpath(sys.argv[1])
bad = []
for pkg in json.load(sys.stdin)["packages"]:
    base = os.path.dirname(pkg["manifest_path"])
    for dep in pkg["dependencies"]:
        path = dep.get("path")
        if not path:
            continue
        resolved = os.path.realpath(path if os.path.isabs(path) else os.path.join(base, path))
        if resolved != root and not resolved.startswith(root + os.sep):
            bad.append("%s: %s -> %s" % (pkg["name"], dep["name"], resolved))
print("\n".join(bad))
' "$ROOT"); then
  echo "FAIL redline (f): cargo metadata failed (fail closed)" >&2
  CARGO_FAILED=1
  STATUS=1
elif [ -n "$OUTSIDE" ]; then
  echo "FAIL redline (f): a path dependency is not inside this repository:" >&2
  echo "$OUTSIDE" >&2
  STATUS=1
else
  echo "PASS redline (f): all path dependencies resolve inside this repository"
fi

# Fail closed: a broken or missing cargo means nothing was actually checked.
if [ "$CARGO_FAILED" -ne 0 ]; then
  echo "FAIL redline: cargo failed, dependency closures were not verified (fail closed)" >&2
  STATUS=1
fi

exit "$STATUS"
