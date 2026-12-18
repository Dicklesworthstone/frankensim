# Helper of scripts/ci/checkout_constellation.sh (run as python3 -I json_row.py ...).
import json
import sys

library, verdict, expected, actual, detail = sys.argv[1:]
print(json.dumps({
    "check": "constellation-checkout",
    "constellation": library,
    "verdict": verdict,
    "expected_head": expected,
    "actual_head": actual,
    "detail": detail,
}, separators=(",", ":")))
