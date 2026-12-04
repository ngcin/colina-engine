#!/usr/bin/env bash
# One-shot L0 gate (AGENTS "hard discipline": <30s budget before save/commit,
# cold-start excepted).
# Usage: bash tools/l0.sh colina-engine colina-binding
# Runs: repo-wide fmt --check + check + clippy(-D warnings) + test for the
# affected crate subset.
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
echo "L0 OK: $* ($(( $(date +%s) - t0 ))s)"
