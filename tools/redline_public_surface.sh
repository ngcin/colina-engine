#!/usr/bin/env bash
# Redline: this repository is public and self-contained. Its tracked files must
# not carry private identifiers (internal card and rule numbers, internal
# document paths), machine-specific paths, references to the private
# applications that consume the engine, or the previous project name. Code
# comments state the constraint itself instead of citing an internal document.
#
# Fails closed: a missing dependency (git) is an error, not a pass.
set -euo pipefail
cd "$(dirname "$0")/.."

STATUS=0
SELF=tools/redline_public_surface.sh

# Internal numbering schemes and the previous name. The boundaries keep hex
# strings, versions and identifiers from matching by accident.
ID='(B[0-9]+|B-merge-[0-9]+|G[0-9]+[A-Z]?-[0-9A-Z]+|P[0-9]-[A-Z](-[0-9]+)?|ADR-[0-9]+|W-[0-9]+|M[0-9](\.[0-9])?-[A-Za-z]+|moreal)'
PRIVATE_PATHS='(/Users/|/home/[a-z]|ngcin|apps/|editor-ui|zengine|docs/)'

# `-I` skips binary assets (fonts, golden fixtures): they cannot carry prose,
# and git's "binary file matches" report names no readable identifier.
echo "== private identifiers, previous name, machine and private-application paths"
if HITS=$(git grep -IinE "(^|[^A-Za-z0-9_])${ID}([^A-Za-z0-9_]|$)|${PRIVATE_PATHS}" -- . ":!$SELF"); then
  echo "$HITS" >&2
  echo "FAIL public-surface: private identifiers or paths in tracked files (lines above)" >&2
  STATUS=1
else
  echo "PASS public-surface: no private identifiers, previous name, machine or private-application paths"
fi

echo "== references that climb above the repository root"
if HITS=$(git grep -InE '\.\./\.\./\.\./\.\./' -- crates assets tools ':!tools/redline_public_surface.sh'); then
  echo "$HITS" >&2
  echo "FAIL public-surface: a path escapes the repository root (lines above)" >&2
  STATUS=1
else
  echo "PASS public-surface: no path escapes the repository root"
fi

# The engine is standalone: it must not be written around one private consumer.
# No consumer runtime names and no host API names that only make sense for that
# consumer. A host is any UI application; the engine stays neutral.
echo "== private consumer coupling"
COUPLING='(Electron|create_editor|(^|[^A-Za-z0-9_])Editor([^A-Za-z0-9_]|$))'
if HITS=$(git grep -InE "$COUPLING" -- . ":!$SELF"); then
  echo "$HITS" >&2
  echo "FAIL public-surface: private consumer coupling in tracked files (lines above)" >&2
  STATUS=1
else
  echo "PASS public-surface: no private consumer coupling"
fi

exit "$STATUS"
