#!/usr/bin/env bash
# Save roundtrip microbench gate: run the criterion bench, then assert the
# judged operating point.
#
# The payload is generated inside crates/colina-save/benches/save.rs and asserts
# its raw postcard encoding is at least 10 MiB. The bench prints the measured
# size as one `save-bench: raw payload ...` line.
#
# Pass rule: all five benchmark rows exist under
# target/criterion/save/<id>/new/estimates.json and the roundtrip_l3 median is
# below 100 ms. This is an L3 check: run it at batch close, never in the
# unit-test gate.
#
# Fail-closed: a missing row, a missing payload line or a median at or above
# the threshold exits non-zero with a red line.
set -euo pipefail

cd "$(dirname "$0")/.."

LOG="$(mktemp -t colina-bench-save.XXXXXX.log)"
trap 'rm -f "$LOG"' EXIT

fail() {
  echo "FAIL bench-save: $1" >&2
  exit 1
}

command -v python3 >/dev/null 2>&1 || fail "python3 is required to read the criterion estimates"

# step: benchmark ------------------------------------------------------------
if ! cargo bench -p colina-save --bench save 2>&1 | tee "$LOG" | grep "time:" >/dev/null; then
  tail -20 "$LOG" >&2
  fail "cargo bench produced no measurements"
fi

grep -qE 'save-bench: raw payload [0-9]+ bytes \(gate >= [0-9]+\)' "$LOG" \
  || fail "the payload size marker line is missing (bench setup assertion bypassed?)"

# step: gate -----------------------------------------------------------------
python3 - <<'PY'
import glob
import json
import os
import sys

IDS = [
    "roundtrip_l3",
    "roundtrip_l1",
    "encode_only_l3",
    "decode_only_l3",
    "postcard_only_entities",
]
THRESHOLD_MS = 100.0

rows = {}
for est_path in sorted(glob.glob("target/criterion/save/*/new/estimates.json")):
    bench = os.path.basename(os.path.dirname(os.path.dirname(est_path)))
    try:
        with open(est_path, encoding="utf-8") as f:
            estimate = json.load(f)
        rows[bench] = estimate["median"]["point_estimate"] / 1e6
    except (OSError, json.JSONDecodeError, KeyError) as err:
        print(f"FAIL bench-save: cannot read {est_path}: {err}")
        sys.exit(1)

missing = [bench for bench in IDS if bench not in rows]
if missing:
    print(f"FAIL bench-save: criterion rows missing {missing}")
    sys.exit(1)

median_ms = rows["roundtrip_l3"]
if median_ms >= THRESHOLD_MS:
    print(f"FAIL bench-save: roundtrip_l3 median {median_ms:.1f} ms (>= {THRESHOLD_MS:.0f})")
    sys.exit(1)

print(f"PASS save-bench: roundtrip_l3 median {median_ms:.1f} ms (< {THRESHOLD_MS:.0f})")
PY
