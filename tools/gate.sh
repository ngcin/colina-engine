#!/usr/bin/env bash
# Batch close-out gate: everything that must be green before a batch is
# committed, as one command. Each group prints one verdict line and keeps its
# full output in target/gate/<group>.log, so a red run leaves a trace.
#
#   l0        fmt --check, clippy -D warnings on every target, the wasm32
#             clippy for the host crate (its host and renderer modules exist
#             only on that target), and the clippy of colina-audio's and
#             colina-runtime's kira features (their native audio paths exist
#             only behind that feature)
#   tests     cargo test --workspace, then colina-audio's kira feature
#   redlines  every tools/redline_*.sh
#   golden    tools/det-check.sh + tools/save-check.sh (native against the
#             determinism and save fixtures; wasm same-host reproducibility)
#             and the tile fixture generator --check
#
# Usage: bash tools/gate.sh                 all groups, in the order above
#        bash tools/gate.sh l0 tests        only these groups, any order
# A missing dependency or a red step fails its group and stops the gate.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TERM_COLOR=never

ALL=" l0 tests redlines golden "
LOGDIR=target/gate
mkdir -p "$LOGDIR"
T0=$(date +%s)
verdicts=

group_l0() {
  cargo fmt --all --check || return 1
  cargo clippy --workspace --all-targets -- -D warnings || return 1
  # colina-audio's native output sink is a non-default feature.
  cargo clippy -p colina-audio --features kira --all-targets -- -D warnings || return 1
  # The runner's kira branch compiles only with that feature on.
  cargo clippy -p colina-runtime --features kira --all-targets -- -D warnings || return 1
  # host.rs and renderer.rs exist only on wasm32: a native lint never sees them.
  cargo clippy -p colina-engine-wasm --target wasm32-unknown-unknown -- -D warnings || return 1
}

group_tests() {
  cargo test --workspace || return 1
  # colina-audio's native output sink is a non-default feature.
  cargo test -p colina-audio --features kira
}

group_redlines() {
  local s
  for s in tools/redline_*.sh; do
    echo "== $s"
    bash "$s" || return 1
  done
}

group_golden() {
  bash tools/det-check.sh || return 1
  bash tools/save-check.sh || return 1
  python3 tools/make-tile-fixtures.py --check || return 1
}

detail_tests() {
  awk '/^test result:/ {
         n++
         for (i = 1; i < NF; i++) {
           if ($i == "passed;") p += $(i - 1)
           else if ($i == "failed;") f += $(i - 1)
           else if ($i == "ignored;") g += $(i - 1)
         }
       }
       END { printf "%d targets, %d passed, %d failed, %d ignored", n, p, f, g }' "$LOGDIR/tests.log"
}

detail_redlines() {
  echo "$(ls tools/redline_*.sh | wc -l | tr -d ' ') scripts"
}

run() {
  local name="$1" t0 secs line
  shift
  t0=$(date +%s)
  if "$@" >"$LOGDIR/$name.log" 2>&1; then
    secs=$(( $(date +%s) - t0 ))
    line="$name (${secs}s"
    if declare -F "detail_$name" >/dev/null; then
      line="$line: $(detail_"$name")"
    fi
    line="$line)"
    echo "ok $line"
    verdicts="$verdicts, $line"
  else
    echo "FAIL $name ($(( $(date +%s) - t0 ))s): last lines of $LOGDIR/$name.log" >&2
    tail -30 "$LOGDIR/$name.log" >&2
    exit 1
  fi
}

if [ $# -eq 0 ]; then
  set -- l0 tests redlines golden
fi
for g in "$@"; do
  case "$ALL" in
    *" $g "*) ;;
    *) echo "usage: $0 [l0] [tests] [redlines] [golden]" >&2; exit 2 ;;
  esac
done
for g in "$@"; do
  case "$g" in
    l0) run l0 group_l0 ;;
    tests) run tests group_tests ;;
    redlines) run redlines group_redlines ;;
    golden) run golden group_golden ;;
  esac
done

echo "GATE OK ($(( $(date +%s) - T0 ))s): ${verdicts#, }"
