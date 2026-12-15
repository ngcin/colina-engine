#!/usr/bin/env bash
# Build the wasm engine host and write the hand-off package a web front-end
# imports.
#
# Usage: bash tools/build-wasm.sh [release|dev]
#
#   release — shipping/size-gate profile: opt-level=z (trades code speed for
#             size, ~1 minute full build, no incremental)
#   dev     — incremental loop: profile `wasm-dev` (opt 1, zero debuginfo,
#             incremental; per-crate rebuilds in seconds; slightly larger
#             output, not size-gated)
#
# Output directory: $COLINA_WASM_OUT, else <repo>/dist/wasm/. A relative value
# is resolved against the caller's working directory. The package content is
# fixed and verified below:
#
#   colina_engine_wasm_bg.wasm        cargo build --target wasm32-unknown-unknown
#   colina_engine_wasm.js             wasm-bindgen --target web, env import rewritten
#   colina_engine_wasm.d.ts           wasm-bindgen
#   colina_engine_wasm_bg.wasm.d.ts   wasm-bindgen
#   env.js                            assets/js/env.js (QuickJS host clock import)
#   golden/det_golden.txt             crates/colina-engine/tests/fixtures
#   golden/det_script_golden.txt      crates/colina-binding/tests/fixtures
#   types/*.d.ts                      crates/colina-engine/bindings (generated payload types)
#   schema/host_payloads.schema.json  crates/colina-engine/schema (generated payload schema)
#   web/runtime.js                    assets/web/runtime.js (page embedding module)
#   web/runtime.d.ts                  assets/web/runtime.d.ts (its hand-written types)
#   web/index.html                    assets/web/index.html (page template)
#   manifest.txt                      engine commit, dirty flag, build profile
#
# Apple clang has no wasm backend, so the quickjs C sources are compiled through
# tools/zig-wasm-cc.sh (set ZIG or put zig on PATH).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"
TARGET="wasm32-unknown-unknown"
BIN="colina_engine_wasm"
MODE="${1:-release}"

case "$MODE" in
  release)
    PROFILE_DIR="release"
    # opt-level=z applies to the wasm build only: the native shipping runtime
    # keeps opt-level=3 (set in the workspace profile).
    export CARGO_PROFILE_RELEASE_OPT_LEVEL=z
    BUILD_ARGS=(--release)
    ;;
  dev)
    PROFILE_DIR="wasm-dev"
    BUILD_ARGS=(--profile wasm-dev)
    ;;
  *)
    echo "usage: $0 [release|dev]" >&2
    exit 2
    ;;
esac

OUT="${COLINA_WASM_OUT:-$ROOT/dist/wasm}"
case "$OUT" in
  /*) ;;
  *) OUT="$CALLER_PWD/$OUT" ;;
esac
# Override to isolate the wasm artifacts from the native build:
#   COLINA_WASM_TARGET_DIR=target/wasm-local bash tools/build-wasm.sh
TARGET_DIR="${COLINA_WASM_TARGET_DIR:-$ROOT/target}"

command -v wasm-bindgen >/dev/null 2>&1 \
  || { echo "error: wasm-bindgen not on PATH (cargo install wasm-bindgen-cli --version <Cargo.lock version>)" >&2; exit 1; }

cd "$ROOT"

env \
  CC_wasm32-unknown-unknown="$ROOT/tools/zig-wasm-cc.sh" \
  AR_wasm32-unknown-unknown="$ROOT/tools/zig-wasm-cc.sh" \
  CARGO_TARGET_DIR="$TARGET_DIR" \
  cargo build -p colina-engine-wasm "${BUILD_ARGS[@]}" --target "$TARGET"

# Assemble in a scratch directory so a failed step never leaves a half-updated
# hand-off package behind.
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/colina-wasm.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

wasm-bindgen \
  --target web \
  --out-dir "$STAGE" \
  --out-name "$BIN" \
  "$TARGET_DIR/$TARGET/$PROFILE_DIR/$BIN.wasm"

# rquickjs' wasm build imports exactly one host function (a microsecond clock).
# wasm-bindgen turns that into `import * as import1 from "env"` — a bare
# specifier neither the browser nor a bundler can resolve. Point it at a local
# copy shipped in the package.
cp "$ROOT/assets/js/env.js" "$STAGE/env.js"
perl -pi -e 's{from "env"}{from "./env.js"}' "$STAGE/$BIN.js"
if ! grep -q 'from "./env.js"' "$STAGE/$BIN.js"; then
  echo "error: env.js import rewrite failed (wasm-bindgen output changed?)" >&2
  exit 1
fi

# The hand-off ships the two native determinism goldens for reference; the web
# host checks its own same-host reproducibility rather than matching them.
mkdir -p "$STAGE/golden"
cp "$ROOT/crates/colina-engine/tests/fixtures/det_golden.txt" "$STAGE/golden/"
cp "$ROOT/crates/colina-binding/tests/fixtures/det_script_golden.txt" "$STAGE/golden/"

# The host payload types and their schema are generated from the engine sources
# and checked in; the package ships those files as they are. A missing artifact
# fails at the copy, so the package never silently loses a type.
mkdir -p "$STAGE/types" "$STAGE/schema"
TYPE_FILES=()
for source in "$ROOT"/crates/colina-engine/bindings/*.d.ts; do
  name="$(basename "$source")"
  cp "$source" "$STAGE/types/$name"
  TYPE_FILES+=("types/$name")
done
cp "$ROOT/crates/colina-engine/schema/host_payloads.schema.json" "$STAGE/schema/"

# The page-side runtime is plain ES modules, shipped as source: a page reads
# these three files as they are, and the runtime finds the glue one directory
# up from itself.
mkdir -p "$STAGE/web"
cp "$ROOT/assets/web/runtime.js" "$STAGE/web/"
cp "$ROOT/assets/web/runtime.d.ts" "$STAGE/web/"
cp "$ROOT/assets/web/index.html" "$STAGE/web/"

commit="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]; then
  tree="dirty"
else
  tree="clean"
fi
{
  echo "commit=$commit"
  echo "tree=$tree"
  echo "profile=$MODE"
} > "$STAGE/manifest.txt"

FILES=(
  "$BIN"_bg.wasm "$BIN.js" "$BIN.d.ts" "$BIN"_bg.wasm.d.ts env.js
  golden/det_golden.txt golden/det_script_golden.txt manifest.txt
  schema/host_payloads.schema.json "${TYPE_FILES[@]}"
  web/runtime.js web/runtime.d.ts web/index.html
)
for f in "${FILES[@]}"; do
  [ -f "$STAGE/$f" ] || { echo "error: package is missing $f" >&2; exit 1; }
done

# Publish: replace only the files this script owns; a neighbour in a shared
# output directory survives.
mkdir -p "$OUT/golden" "$OUT/types" "$OUT/schema" "$OUT/web"
for f in "${FILES[@]}"; do
  cp "$STAGE/$f" "$OUT/$f"
done

echo
echo "wasm package ($MODE) -> $OUT"
ls -lh "$OUT" "$OUT/golden" "$OUT/types" "$OUT/schema" "$OUT/web"
