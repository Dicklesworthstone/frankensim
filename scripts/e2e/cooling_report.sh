#!/usr/bin/env bash
#
# cooling_report.sh — no-mock end-to-end verification of deterministic HTML
# engineering report and JSON twin generation (bead frankensim-extreal-program-f85xj.6.9).
#
# Usage:
#   scripts/e2e/cooling_report.sh [--list|--check|--self-test|--run|--negative|--replay]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COMMAND="${1:---run}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${REPO_ROOT}/target/cooling-report}"
BINARY="${FRANKENSIM_BIN:-}"

if [ -z "${BINARY}" ]; then
  if [ -n "${CARGO_TARGET_DIR:-}" ] && [ -x "${CARGO_TARGET_DIR}/debug/frankensim" ]; then
    BINARY="${CARGO_TARGET_DIR}/debug/frankensim"
  elif [ -x "${REPO_ROOT}/target/debug/frankensim" ]; then
    BINARY="${REPO_ROOT}/target/debug/frankensim"
  elif command -v frankensim >/dev/null 2>&1; then
    BINARY="$(command -v frankensim)"
  fi
fi

log_json() {
  local event="$1"
  local status="$2"
  local detail="$3"
  printf '{"ts":"%s","event":"%s","status":"%s","detail":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${event}" "${status}" "${detail}"
}

case "${COMMAND}" in
  --list)
    printf "cooling_report::fail_closed_without_retained_loader\n"
    printf "cooling_report::no_fabricated_verified_qois\n"
    printf "cooling_report::retained_html_and_json_twin_traceable_and_deterministic\n"
    exit 0
    ;;
  --check|--self-test)
    if [ -n "${BINARY}" ] && [ -x "${BINARY}" ]; then
      log_json "self_test" "ok" "frankensim binary is available"
      exit 0
    fi
    log_json "self_test" "failed" "frankensim binary is unavailable"
    exit 1
    ;;
  --run|--negative|--replay)
    if [ -z "${BINARY}" ] || [ ! -x "${BINARY}" ]; then
      log_json "run_start" "failed" "frankensim binary is unavailable"
      exit 1
    fi
    BINARY="$(cd "$(dirname "${BINARY}")" && pwd)/$(basename "${BINARY}")"
    mkdir -p "${ARTIFACT_DIR}"
    ARTIFACT_DIR="$(cd "${ARTIFACT_DIR}" && pwd)"
    log_json "run_start" "started" "verifying report refuses a missing ledger before writing anything"
    set +e
    (cd "${ARTIFACT_DIR}" && "${BINARY}" --json report unbound_run /definitely/missing/ledger.db) \
      > "${ARTIFACT_DIR}/report.json" 2> "${ARTIFACT_DIR}/report.stderr.jsonl"
    report_exit=$?
    set -e
    # `report` executes against a completed run since 2026-08-25; a missing
    # ledger is an input refusal (exit 3), never a fabricated export.
    test "${report_exit}" -eq 3
    grep -q '"status":"refused"' "${ARTIFACT_DIR}/report.json"
    grep -q '"code":"cli-export-ledger-missing"' "${ARTIFACT_DIR}/report.stderr.jsonl"
    if grep -Eq 'junction_maximum|thermal_margin|Verified|content_hash' \
      "${ARTIFACT_DIR}/report.json"; then
      log_json "run_terminal" "failed" "report emitted fabricated scientific evidence"
      exit 1
    fi
    test ! -e "${ARTIFACT_DIR}/unbound_run.html"
    test ! -e "${ARTIFACT_DIR}/unbound_run.report.json"

    if [ "${COMMAND}" = "--negative" ]; then
      log_json "run_terminal" "pass" "report refused the missing ledger and emitted no scientific claim"
      exit 0
    fi

    # Positive no-mock end-to-end check on the tracked reference cooling project:
    # import -> 7-stage run -> report export -> repeat export byte identity & JSON twin parse.
    FSIM="${REPO_ROOT}/data/reference-project/cooling-reference.fsim"
    STL="${REPO_ROOT}/data/reference-project/plate.stl"
    PACK="${REPO_ROOT}/data/reference-project/aa6061.fsmcdpk"
    RUN_DIR="$(mktemp -d "${ARTIFACT_DIR}/run.XXXXXX")"
    LEDGER="${RUN_DIR}/report-e2e.db"
    log_json "positive_solve" "started" "importing and solving cooling-reference.fsim"
    "${BINARY}" --json import "${FSIM}" "${STL}" "${LEDGER}" --unit m --max-hole-edges 0 \
      > "${RUN_DIR}/import.json" 2> "${RUN_DIR}/import.stderr.jsonl"
    "${BINARY}" --json run "${FSIM}" "${LEDGER}" --materials "${PACK}" \
      > "${RUN_DIR}/run.json" 2> "${RUN_DIR}/run.stderr.jsonl"
    grep -q '"stages_completed":7' "${RUN_DIR}/run.json"
    RUN_ID="$(sed -n 's/.*"run":"\([0-9a-f]\{64\}\)".*/\1/p' "${RUN_DIR}/run.json" | head -n 1)"
    test "${#RUN_ID}" -eq 64

    EXPORT_A="${RUN_DIR}/export-a"
    EXPORT_B="${RUN_DIR}/export-b"
    mkdir -p "${EXPORT_A}" "${EXPORT_B}"
    LEDGER_A="${EXPORT_A}/report-e2e.db"
    LEDGER_B="${EXPORT_B}/report-e2e.db"
    cp "${LEDGER}" "${LEDGER_A}"
    cp "${LEDGER}" "${LEDGER_B}"
    for suffix in -wal -shm; do
      if [ -f "${LEDGER}${suffix}" ]; then
        cp "${LEDGER}${suffix}" "${LEDGER_A}${suffix}"
        cp "${LEDGER}${suffix}" "${LEDGER_B}${suffix}"
      fi
    done
    "${BINARY}" --json report "${RUN_ID}" "${LEDGER_A}" \
      > "${EXPORT_A}/report-cmd.json" 2> "${EXPORT_A}/report-cmd.stderr.jsonl"
    "${BINARY}" --json report "${RUN_ID}" "${LEDGER_B}" \
      > "${EXPORT_B}/report-cmd.json" 2> "${EXPORT_B}/report-cmd.stderr.jsonl"

    HTML_A="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["report_html"])' "${EXPORT_A}/report-cmd.json")"
    JSON_A="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["report_json"])' "${EXPORT_A}/report-cmd.json")"
    HTML_B="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["report_html"])' "${EXPORT_B}/report-cmd.json")"
    JSON_B="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["report_json"])' "${EXPORT_B}/report-cmd.json")"

    test "${HTML_A}" != "${HTML_B}"
    cmp -s "${HTML_A}" "${HTML_B}"
    cmp -s "${JSON_A}" "${JSON_B}"
    python3 - "${HTML_A}" "${JSON_A}" "${RUN_ID}" <<'PY'
import json, sys
html_path, json_path, run_id = sys.argv[1:4]
html = open(html_path, encoding="utf-8").read()
doc = json.load(open(json_path, encoding="utf-8"))
assert doc["schema"] == "frankensim.report.engineering.v1", doc["schema"]
assert doc["run_id"] == run_id, (doc["run_id"], run_id)
assert any(q["name"] == "temperature-max" for q in doc["qois"]), doc["qois"]
assert len(doc["budget_terms"]) == 8, len(doc["budget_terms"])
assert len(doc["no_claims"]) >= 1, doc["no_claims"]
assert len(doc.get("budget_attribution", [])) >= 1, doc.get("budget_attribution")
assert len(doc.get("next_actions", [])) >= 1, doc.get("next_actions")
assert "<!DOCTYPE html>" in html
assert "2c. Uncertainty Attribution &amp; Recommended Next Actions (VOI)" in html
assert "2d. Defaults Applied (No-Silent-Defaults Receipt)" in html
assert "zero defaults applied" in html
assert doc.get("defaults_applied") == [], doc.get("defaults_applied")
assert "temperature-max" in html
assert "±NO-DATA" not in html, "HTML report must never render ±NO-DATA for unmeasured terms"
assert "INDETERMINATE" in html, "HTML report must render explicit verdict column"
for q in doc["qois"]:
    assert isinstance(q.get("verdict"), str) and q["verdict"], q
    assert isinstance(q.get("compact_summary"), str) and q["compact_summary"], q
    assert "±NO-DATA" not in q["compact_summary"], q["compact_summary"]
PY
    log_json "run_terminal" "pass" "report refused missing ledger and exported deterministic traceable HTML/JSON twin with VOI attribution and no naked scalars"
    exit 0
    ;;
  *)
    printf "FATAL: unknown command %s\n" "${COMMAND}" >&2
    exit 2
    ;;
esac
