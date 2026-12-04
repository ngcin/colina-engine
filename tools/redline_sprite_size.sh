#!/usr/bin/env bash
# Sprite-size redline: the legacy `Scale` render-size component must stay gone
# from the main-line crates (renamed to `SpriteSize`; CI runs this).
set -euo pipefail
cd "$(dirname "$0")/.."
roots=(crates/colina-engine crates/colina-binding crates/colina-runtime crates/colina-engine-wasm)
hits=$(grep -rnw 'Scale' "${roots[@]}" --include='*.rs' || true)
if [ -n "$hits" ]; then
  echo "FAIL sprite-size redline: legacy Scale component still present:" >&2
  echo "$hits" >&2
  exit 1
fi
echo "PASS sprite-size redline: no legacy Scale component"
