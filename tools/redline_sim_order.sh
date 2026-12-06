#!/usr/bin/env bash
# Simulation schedule redline: engine simulation systems live in the audited
# `Sim` schedule only.
#
#   (a) exactly one `add_systems(` call site in the four main-line src trees,
#       and it must live in crates/colina-engine/src/world.rs;
#   (b) no ordering / condition / executor escape hatches in main-line src
#       (allowed in comments only);
#   (c) no `Math.random(` in assets/scripts/*.js — use `engine.rand` instead;
#       lines carrying the `presentational-rng:` marker are exempt;
#   (d) no non-deterministic sources (RNG crates, wall clock) in the engine.
#
# Matches ignore everything after `//` on a line. Every check runs; any failure
# prints its hit lines to stderr and the script exits 1. Works with BSD and GNU
# grep/awk.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC_DIRS=(
  crates/colina-engine/src
  crates/colina-binding/src
  crates/colina-runtime/src
  crates/colina-engine-wasm/src
)

STATUS=0

fail() {
  echo "FAIL $*" >&2
  STATUS=1
}

# Preflight: the greps below are silent on a missing directory, and silence is
# not evidence of a clean tree.
for dir in "${SRC_DIRS[@]}" assets/scripts; do
  [ -d "$dir" ] || fail "sim_order: missing directory $dir"
done

# Prints matching lines with `//` comments stripped (empty when there is no hit).
# BSD awk rejects grep-style escapes such as `\(`, so the strip-and-rematch uses
# sed/grep -E instead of a dynamic awk regex.
matches() {
  local pat="$1"
  shift
  grep -rnE --include='*.rs' "$pat" "$@" 2>/dev/null \
    | sed -E 's@//.*@@' \
    | grep -E "$pat" \
    || true
}

hits() {
  matches "$1" "${SRC_DIRS[@]}"
}

# (a) A single registration point: any second call site could bypass the audit.
add_calls=$(hits 'add_systems\(')
add_count=$(printf '%s\n' "$add_calls" | awk 'NF { n++ } END { print n + 0 }')
if [ "$add_count" -ne 1 ]; then
  fail "sim_order(a): expected exactly 1 add_systems( call site in main-line src, found $add_count:"
  printf '%s\n' "$add_calls" | grep . >&2 || true
else
  case "$add_calls" in
    crates/colina-engine/src/world.rs:*)
      echo "PASS sim_order(a): single add_systems( call site in colina-engine/src/world.rs"
      ;;
    *)
      fail "sim_order(a): the only add_systems( call site must be crates/colina-engine/src/world.rs, found:"
      echo "$add_calls" >&2
      ;;
  esac
fi

# (b) Ordering must stay inside the audited `Sim` schedule. `ambiguous_with_all`
# is graph state the audit has to read, so only its configuration call forms are
# forbidden; every other escape hatch is forbidden as a raw token.
ORDER_DENY='run_if|\.after\(|\.before\(|after_soft|before_soft|\.ambiguous_with\(|\.ambiguous_with_all\(|chain_weak|chain_ignore_deferred|MultiThreadedExecutor|MainThreadExecutor|\.in_set\(|configure_sets|shuffle_seed'
order_hits=$(hits "$ORDER_DENY")
if [ -n "$order_hits" ]; then
  fail "sim_order(b): ordering/condition/executor escape hatch in main-line src:"
  echo "$order_hits" >&2
else
  echo "PASS sim_order(b): no ordering/condition/executor escape hatches in main-line src"
fi

# (c) `Math.random` is stateful and time-seeded; simulation scripts draw from
# `engine.rand(domain, key)` instead.
rng_hits=$(grep -rnE --include='*.js' 'Math\.random\(' assets/scripts 2>/dev/null \
  | sed -E 's@//.*@@' \
  | grep -E 'Math\.random\(' \
  | grep -v 'presentational-rng:' \
  || true)
if [ -n "$rng_hits" ]; then
  fail "sim_order(c): Math.random( in assets/scripts (use engine.rand(domain, key)):"
  echo "$rng_hits" >&2
else
  echo "PASS sim_order(c): no Math.random( in assets/scripts"
fi

# (d) The deterministic simulation may not touch wall clock or persistent RNG state.
# The script VM counts too: user scripts run inside the fixed-step simulation,
# so a wall-clock read there (a deadline on the script watchdog, say) makes the
# same replay diverge between hosts.
NONDET_DENY='(^|[^A-Za-z0-9_])rand::|rand_core|thread_rng|SmallRng|StdRng|fastrand|getrandom|SystemTime::now|Instant::now'
nondet_hits=$(matches "$NONDET_DENY" crates/colina-engine/src crates/colina-binding/src)
if [ -n "$nondet_hits" ]; then
  fail "sim_order(d): non-deterministic source in colina-engine/src or colina-binding/src:"
  echo "$nondet_hits" >&2
else
  echo "PASS sim_order(d): colina-engine and colina-binding have no non-deterministic source"
fi

exit "$STATUS"
