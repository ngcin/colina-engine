#!/usr/bin/env bash
# Fast gate for development (the batch gate is tools/gate.sh): seconds when
# warm, cold-start excepted.
# Usage: bash tools/l0.sh colina-engine colina-binding
# Runs: repo-wide fmt --check + check + clippy(-D warnings) + test for the
# affected crate subset.
# A subset that names colina-engine-wasm or colina-render also gets the wasm32
# clippy: their web modules only exist on that target.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -eq 0 ]; then
  echo "usage: $0 <crate>...  (e.g. $0 colina-engine colina-binding)" >&2
  exit 2
fi

t0=$(date +%s)
pkgs=()
for c in "$@"; do
  pkgs+=(-p "$c")
done
cargo fmt --all --check
cargo check -q "${pkgs[@]}"
cargo clippy "${pkgs[@]}" --all-targets -- -D warnings
cargo test -q "${pkgs[@]}"
# host.rs / renderer.rs exist only on wasm32: a native L0 never sees them.
case " $* " in
  *" colina-engine-wasm "*) cargo clippy -p colina-engine-wasm --target wasm32-unknown-unknown -- -D warnings ;;
esac
# colina-render's browser capture readback is a future only on wasm32; the
# native L0 never compiles that path.
case " $* " in
  *" colina-render "*) cargo clippy -p colina-render --target wasm32-unknown-unknown -- -D warnings ;;
esac
# colina-asset's UUID v7 uses the uuid `js` backend on wasm32; a native lint
# never sees that configuration.
case " $* " in
  *" colina-asset "*) cargo clippy -p colina-asset --target wasm32-unknown-unknown -- -D warnings ;;
esac
# colina-audio's native output sink (kira/cpal) is a non-default feature; a
# default L0 never compiles it. A subset naming colina-runtime or colina-audio
# also lints the runner's kira feature branch.
case " $* " in
  *" colina-audio "*)
    cargo clippy -p colina-audio --features kira --all-targets -- -D warnings
    cargo test -p colina-audio --features kira
    ;;
esac
case " $* " in
  *" colina-audio "*|*" colina-runtime "*)
    cargo clippy -p colina-runtime --features kira --all-targets -- -D warnings
    ;;
esac
echo "L0 OK: $* ($(( $(date +%s) - t0 ))s)"
