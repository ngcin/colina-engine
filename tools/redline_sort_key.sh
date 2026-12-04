#!/usr/bin/env bash
# Render-ordering redline: the render sort key must never use runtime Entity ids or
# archetype order. `ordering.rs` owns the key; it may not mention Entity at all.
set -euo pipefail
cd "$(dirname "$0")/.."

hits=$(grep -nE '\bEntity\b' crates/colina-engine/src/ordering.rs || true)
if [ -n "$hits" ]; then
  echo "FAIL ordering redline: render key references Entity:" >&2
  echo "$hits" >&2
  exit 1
fi
echo "PASS ordering redline: render key has no Entity reference"
