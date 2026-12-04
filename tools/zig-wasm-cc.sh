#!/bin/sh
# zig wrapper for the wasm32-unknown-unknown C toolchain on Apple hosts, where
# clang has no wasm backend. The local cargo config (tools/cargo-config.toml)
# uses it as both CC and AR.
#
# cc mode: cc-rs passes the GCC triple (--target=wasm32-unknown-unknown, or
# -target <triple>), which zig rejects; drop it and target wasm32-freestanding.
# -fno-sanitize=undefined: zig cc injects UBSan probes by default, and the wasm
# tier is linked by rust-lld without a UBSan runtime, which leaves undefined
# symbols behind.
# ar mode: cc-rs calls the archiver with its operation word first.
#
# zig is taken from $ZIG, else from PATH.
ZIG="${ZIG:-$(command -v zig 2>/dev/null || true)}"
if [ -z "$ZIG" ]; then
  echo "zig-wasm-cc: zig not found; set ZIG or put zig on PATH" >&2
  exit 1
fi

case "${1:-}" in
  ar|cq|cr|q|r|rcs|rs|s) exec "$ZIG" ar "$@" ;;
esac

args=""
skip=0
for a in "$@"; do
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  case "$a" in
    --target=*|-target=*) ;;            # dropped: the zig target is fixed
    -target|-triple) skip=1 ;;
    *) args="$args $(printf '%q' "$a")" ;;
  esac
done
# shellcheck disable=SC2086
eval exec '"$ZIG"' cc -target wasm32-freestanding -fno-sanitize=undefined $args
