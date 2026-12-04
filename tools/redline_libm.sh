#!/usr/bin/env bash
# Deterministic-math redline (AGENTS.md "architecture redlines"): sim paths must
# not call platform libm directly -- use the pure-Rust libm crate or hand-written LUTs.
# This is a grep gate; the regex is deliberately strict
# (false positives -> switch to libm/LUT, no accommodations).
#   Banned = transcendentals without correct rounding (no cross-platform bit-level guarantee):
#        sin cos tan asin acos atan atan2 sinh cosh tanh exp exp2 ln log log2 log10
#        powf cbrt hypot exp_m1 ln_1p
#   Allowed = IEEE-754 exact ops (bit-deterministic): sqrt powi abs floor ceil round min max fma,
#        std::fXX::consts constants
#   Exempt = inline comment `// libm-exempt: <reason>` (outside sim paths, e.g. one-off
#        presentation-domain-only scripts)
set -euo pipefail
cd "$(dirname "$0")/.."

FUNS='sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|exp|exp2|ln|log|log2|log10|powf|cbrt|hypot|exp_m1|ln_1p'

HITS=$(grep -RInE --include='*.rs' \
  -e "(std::)?f(32|64)::(${FUNS})\(" \
  -e "\.(${FUNS})\(" \
  crates 2>/dev/null || true)

if [ -n "$HITS" ]; then
  # Allowed forms: libm crate prefix (libm::sin etc.), LUT-named hand-written
  # functions, and registered exemption lines
  VIOLATIONS=$(echo "$HITS" | grep -Ev 'libm::|libm-exempt|lut' || true)
  if [ -n "$VIOLATIONS" ]; then
    echo "FAIL redline-4: sim path suspected direct platform libm use (switch to pure-Rust libm/LUT; if truly presentation-domain/exact math add // libm-exempt: <reason>):" >&2
    echo "$VIOLATIONS" >&2
    exit 1
  fi
fi
echo "PASS redline-4: no direct platform libm use"
