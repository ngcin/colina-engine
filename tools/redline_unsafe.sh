#!/usr/bin/env bash
# Centralized unsafe audit (AGENTS.md "architecture redlines").
# Rule: every unsafe use site (block / fn / impl / attr, judged after stripping
# line comments) must carry a registered comment `// unsafe-reason: <reason>`
# within the 3 lines above it (same line counts); unregistered = red.
# Known limitation: the word unsafe inside block comments (/* */) is not
# stripped and may cause false positives -- fix by using line comments or registering.
# Status: the engine crates carry registered sites (zero-copy SoA views); the
# registry is reviewed per change.
set -euo pipefail
cd "$(dirname "$0")/.."

STATUS=0
while IFS= read -r -d '' file; do
  awk -v file="$file" '
    {
      code = $0
      sub(/\/\/.*/, "", code)   # strip line comments before judging whether unsafe is code
      lines[NR] = code
      orig[NR] = $0
    }
    END {
      bad = 0
      for (i = 1; i <= NR; i++) {
        if (lines[i] ~ /(^|[^A-Za-z0-9_])unsafe([^A-Za-z0-9_]|$)/) {
          ok = 0
          for (j = (i > 3 ? i - 3 : 1); j <= i; j++)
            if (orig[j] ~ /unsafe-reason:/) { ok = 1; break }
          if (!ok) { print file ":" i ": " orig[i]; bad = 1 }
        }
      }
      exit bad
    }
  ' "$file" || STATUS=1
done < <(find crates -name '*.rs' -print0 2>/dev/null)

if [ "$STATUS" -ne 0 ]; then
  echo "FAIL redline-5: unregistered unsafe found (add // unsafe-reason: <reason> within the 3 lines above)" >&2
  exit 1
fi
echo "PASS redline-5: all unsafe sites registered (or none)"
