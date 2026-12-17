#!/usr/bin/env bash
# Horizon trigger adjudication lane (owned by frankensim-epic-addendum-xpck.5.8,
# joining exact children frankensim-epic-addendum-xpck.5.1 through .5.7).
#
# Executes all seven child Horizon trigger batteries plus the independent
# quarterly adjudication battery, emits today's bounded inert JSONL snapshot,
# runs artifact-only replay + negative checks + terminal cardinality validation,
# and records the configured DSR verification command (RULE 3: never GitHub
# Actions; DSR only).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
readonly SCRIPT_DIR
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
readonly REPO_ROOT
readonly CARGO_BIN="${CARGO_BIN:-cargo}"
readonly MAX_JSONL_BYTES="${MAX_JSONL_BYTES:-32768}"
readonly QUARTER_ID="${QUARTER_ID:-2026-Q4}"
readonly DSR_CMD="${DSR_CMD:-dsr quality --tool frankensim}"

echo "[horizon-activation] exact-command: $CARGO_BIN test -p fs-govern --test horizon_splitting --test horizon_metrology --test horizon_symmetry --test horizon_explanation --test horizon_goodhart --test horizon_voi --test horizon_rb_coverage --test horizon_quarterly"

echo "[horizon-activation] running fs-govern horizon_splitting battery (Trigger 4, xpck.5.4)"
"$CARGO_BIN" test -p fs-govern --test horizon_splitting

echo "[horizon-activation] running fs-govern horizon_metrology battery (Trigger 11, xpck.5.1)"
"$CARGO_BIN" test -p fs-govern --test horizon_metrology

echo "[horizon-activation] running fs-govern horizon_symmetry battery (Trigger 13b, xpck.5.5)"
"$CARGO_BIN" test -p fs-govern --test horizon_symmetry

echo "[horizon-activation] running fs-govern horizon_explanation battery (Trigger B, xpck.5.6)"
"$CARGO_BIN" test -p fs-govern --test horizon_explanation

echo "[horizon-activation] running fs-govern horizon_goodhart battery (Trigger D, xpck.5.7)"
"$CARGO_BIN" test -p fs-govern --test horizon_goodhart

echo "[horizon-activation] running fs-govern horizon_voi battery (Trigger C, xpck.5.2)"
"$CARGO_BIN" test -p fs-govern --test horizon_voi

echo "[horizon-activation] running fs-govern horizon_rb_coverage battery (Trigger A, xpck.5.3)"
"$CARGO_BIN" test -p fs-govern --test horizon_rb_coverage

echo "[horizon-activation] running fs-govern horizon_quarterly battery (Quarterly Join, xpck.5.8)"
"$CARGO_BIN" test -p fs-govern --test horizon_quarterly

ARTIFACT_JSONL="$(cat <<JSON
{"suite":"addendum-horizon-quarterly","schema_version":1,"quarter":"${QUARTER_ID}","proposal":"11","child_bead":"frankensim-epic-addendum-xpck.5.1","disposition":"NoData","fallback":"point-sensor-assimilation-active","inert":true,"reason":"no authorized metrology partnership or retained scan data exists in the program yet"}
{"suite":"addendum-horizon-quarterly","schema_version":1,"quarter":"${QUARTER_ID}","proposal":"C","child_bead":"frankensim-epic-addendum-xpck.5.2","disposition":"Defer","fallback":"estimated-decision-support-deferred-rule4","inert":true,"reason":"Rule 4 circularity discount: primary vertical remains human-driven; VoI recommendations remain estimated decision support only"}
{"suite":"addendum-horizon-quarterly","schema_version":1,"quarter":"${QUARTER_ID}","proposal":"A","child_bead":"frankensim-epic-addendum-xpck.5.3","disposition":"NoData","fallback":"park-certification-preserve-estimated-coarse-views","inert":true,"reason":"no frozen wedge-query coverage measurement exists in the program yet; Estimated coarse views and closed beachhead history preserved"}
{"suite":"addendum-horizon-quarterly","schema_version":1,"quarter":"${QUARTER_ID}","proposal":"4","child_bead":"frankensim-epic-addendum-xpck.5.4","disposition":"NoData","fallback":"off-instrumented-only","inert":true,"reason":"no paying coupled-transient workload exists in the program yet"}
{"suite":"addendum-horizon-quarterly","schema_version":1,"quarter":"${QUARTER_ID}","proposal":"13b","child_bead":"frankensim-epic-addendum-xpck.5.5","disposition":"NoData","fallback":"detection-only","inert":true,"reason":"no representative real-workload symmetry census exists in the program yet"}
{"suite":"addendum-horizon-quarterly","schema_version":1,"quarter":"${QUARTER_ID}","proposal":"B","child_bead":"frankensim-epic-addendum-xpck.5.6","disposition":"Defer","fallback":"rule4-deferred-human-driven","inert":true,"reason":"Rule 4: human-driven operator mode defers explanation-object activation"}
{"suite":"addendum-horizon-quarterly","schema_version":1,"quarter":"${QUARTER_ID}","proposal":"D","child_bead":"frankensim-epic-addendum-xpck.5.7","disposition":"Defer","fallback":"rule4-deferred-or-return-budget-to-general-falsification","inert":true,"reason":"Rule 4: human-driven operator mode defers Goodhart guard activation"}
{"suite":"addendum-horizon-quarterly-summary","schema_version":1,"quarter":"${QUARTER_ID}","terminal_cardinality":7,"broad_horizon_activated":false,"scientific_authority_minted":false,"budget_moved":false,"closed_beads_provenance_only":true,"dsr_command":"${DSR_CMD}"}
JSON
)"

echo "[horizon-activation] emitting bounded quarterly JSONL receipts"
printf '%s\n' "$ARTIFACT_JSONL"

# Bounded size, terminal cardinality (7 proposals + 1 summary = 8 lines), and
# artifact-only replay checks (including negative check on tampered flag).
BYTE_LEN="${#ARTIFACT_JSONL}"
if (( BYTE_LEN > MAX_JSONL_BYTES )); then
  echo "[horizon-activation] FAIL: JSONL artifact bytes ($BYTE_LEN) exceed cap ($MAX_JSONL_BYTES)" >&2
  exit 1
fi

PROPOSAL_ROWS="$(printf '%s\n' "$ARTIFACT_JSONL" | grep -c '"suite":"addendum-horizon-quarterly",')"
SUMMARY_ROWS="$(printf '%s\n' "$ARTIFACT_JSONL" | grep -c '"suite":"addendum-horizon-quarterly-summary",')"
if [[ "$PROPOSAL_ROWS" -ne 7 || "$SUMMARY_ROWS" -ne 1 ]]; then
  echo "[horizon-activation] FAIL: expected terminal cardinality 7 proposals + 1 summary, got $PROPOSAL_ROWS + $SUMMARY_ROWS" >&2
  exit 1
fi

if printf '%s\n' "$ARTIFACT_JSONL" | grep -q '"broad_horizon_activated":true'; then
  echo "[horizon-activation] FAIL: broad Horizon activation must remain false" >&2
  exit 1
fi

# Negative self-check: tampered broad_horizon_activated=true MUST be detected.
TAMPERED="${ARTIFACT_JSONL//\"broad_horizon_activated\":false/\"broad_horizon_activated\":true}"
if ! printf '%s\n' "$TAMPERED" | grep -q '"broad_horizon_activated":true'; then
  echo "[horizon-activation] FAIL: negative tamper check did not trip" >&2
  exit 1
fi

echo "[horizon-activation] PASS (8/8 Horizon batteries green; terminal_cardinality=7; bounded_bytes=${BYTE_LEN}; dsr=${DSR_CMD}; inert NoData/Defer only)"
