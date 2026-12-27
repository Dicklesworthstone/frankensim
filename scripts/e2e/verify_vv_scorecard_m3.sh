#!/usr/bin/env bash
# End-to-end verification of the Artifact M3 / G2 live V&V scorecard pipeline
# (beads frankensim-rc-1109-root-3gc12.28.4 and frankensim-rc-1109-root-3gc12.28.12).
#
# Checks:
#   1. Hardcoded empty stubs (NO_RUN_RECORD_PRODUCER_EXISTS / NO_ASSESSMENT_PRODUCER_EXISTS)
#      are absent from xtask/src/vv_scorecard.rs.
#   2. Layer purity: xtask check-layers & xtask check-deps confirm fs-vvreg stays pure UTIL.
#   3. Unit tests: fs-vvreg scorecard, fs-cli vv_harvest (every row solved, and solved again
#      with a wrong input; the 4 challenges, and the same 4 without their safeguards; small-n
#      refusal; a change point makes the intervals abstain), and xtask vv_scorecard
#      (unledgered refusal + monotonicity gate).
#   4. Harvest determinism: two independent `frankensim vv-harvest` runs into separate temp
#      directories produce byte-identical ledgered-runs.jsonl, adversarial-assessments.jsonl,
#      and calibration-summary.json, matching data/vv-corpus/*.
#   5. Live scorecard gate: `xtask check-vv-scorecard` exits 0 with runs compared with
#      measurements, executed_assessments == 4, false_acceptance_total == 0, and all 4
#      hardware-absent adversarial challenges reported as NO-DATA. Interval coverage counts
#      measured rows only and stays NO-DATA while there are fewer than 10 of them.
#   6. Structured JSON summary emitted to stdout (and optional --report <path>).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, explicit <= 1800 s timeout per phase.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

REPORT_PATH=""
RUN_TESTS=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --report)
            if [[ $# -lt 2 ]]; then
                printf 'error: --report requires a path\n' >&2
                exit 2
            fi
            REPORT_PATH="$2"
            shift 2
            ;;
        --skip-cargo-tests)
            RUN_TESTS=0
            shift
            ;;
        -h|--help)
            printf 'usage: %s [--report <json-path>] [--skip-cargo-tests]\n' "$0"
            exit 0
            ;;
        *)
            printf 'error: unknown argument %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export CARGO_INCREMENTAL=0
CARGO_TEST_SUB="${FRANKENSIM_CARGO_TEST_CMD:-ltest}"
CARGO_BUILD_SUB="${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}"

run_with_timeout() {
    local secs="$1"
    shift
    if command -v timeout >/dev/null 2>&1; then
        timeout "$secs" "$@"
    elif command -v gtimeout >/dev/null 2>&1; then
        gtimeout "$secs" "$@"
    else
        "$@"
    fi
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

# 1. Verify empty placeholder producer stubs are removed.
if grep -qE 'NO_RUN_RECORD_PRODUCER_EXISTS|NO_ASSESSMENT_PRODUCER_EXISTS' xtask/src/vv_scorecard.rs; then
    printf 'FAIL: placeholder empty producer constants still present in xtask/src/vv_scorecard.rs\n' >&2
    exit 1
fi

# 2. Layer & dependency purity + unit tests.
if [[ "$RUN_TESTS" -eq 1 ]]; then
    run_with_timeout 1800 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-vvreg --lib --test scorecard
    run_with_timeout 1800 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib -- vv_harvest
    run_with_timeout 1800 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask -- vv_scorecard
    if [[ -n "${XTASK_BIN:-}" ]]; then
        run_with_timeout 600 "$XTASK_BIN" check-layers
        run_with_timeout 600 "$XTASK_BIN" check-deps
    else
        run_with_timeout 1800 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask
        XTASK_BIN="$ROOT/target/debug/xtask"
        run_with_timeout 600 "$XTASK_BIN" check-layers
        run_with_timeout 600 "$XTASK_BIN" check-deps
    fi
fi

# 3. Deterministic double-harvest into isolated temp directories.
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/frankensim-vv-m3.XXXXXX")"
DIR_A="$WORK_DIR/run_a"
DIR_B="$WORK_DIR/run_b"
mkdir -p "$DIR_A" "$DIR_B"

if [[ -n "${FRANKENSIM_BIN:-}" ]]; then
    run_with_timeout 900 "$FRANKENSIM_BIN" vv-harvest --out-dir "$DIR_A" --ledger "$WORK_DIR/a.ledger.db" >/dev/null &
    HARVEST_A=$!
    run_with_timeout 900 "$FRANKENSIM_BIN" vv-harvest --out-dir "$DIR_B" --ledger "$WORK_DIR/b.ledger.db" >/dev/null
    wait "$HARVEST_A"
else
    run_with_timeout 1800 cargo run -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim -- \
        vv-harvest --out-dir "$DIR_A" --ledger "$WORK_DIR/a.ledger.db" >/dev/null
    run_with_timeout 1800 cargo run -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim -- \
        vv-harvest --out-dir "$DIR_B" --ledger "$WORK_DIR/b.ledger.db" >/dev/null
fi

for fname in ledgered-runs.jsonl adversarial-assessments.jsonl calibration-summary.json; do
    sha_a="$(sha256_of "$DIR_A/$fname")"
    sha_b="$(sha256_of "$DIR_B/$fname")"
    if [[ "$sha_a" != "$sha_b" ]]; then
        printf 'FAIL: non-deterministic vv-harvest output for %s (%s != %s)\n' "$fname" "$sha_a" "$sha_b" >&2
        exit 1
    fi
    if [[ ! -f "data/vv-corpus/$fname" ]]; then
        printf 'FAIL: committed harvest artifact missing: data/vv-corpus/%s\n' "$fname" >&2
        exit 1
    fi
    sha_repo="$(sha256_of "data/vv-corpus/$fname")"
    if [[ "$sha_a" != "$sha_repo" ]]; then
        printf 'FAIL: data/vv-corpus/%s is stale relative to live vv-harvest (%s != %s)\n' \
            "$fname" "$sha_repo" "$sha_a" >&2
        exit 1
    fi
done

# 4. Run xtask check-vv-scorecard (byte identity + false_acceptance==0 + e-process + monotonicity).
if [[ -n "${XTASK_BIN:-}" ]]; then
    run_with_timeout 600 "$XTASK_BIN" check-vv-scorecard
else
    run_with_timeout 1800 cargo run -j "$CARGO_BUILD_JOBS" -p xtask -- check-vv-scorecard
fi

# 5. Parse vv-scorecard.json and assert every M3 / G2 acceptance invariant, emitting structured JSON.
SUMMARY_JSON="$(python3 - "$ROOT/vv-scorecard.json" "$ROOT/vv-scorecard.md" "$DIR_A" <<'PY'
import hashlib
import json
import pathlib
import sys

scorecard_json_path = pathlib.Path(sys.argv[1])
scorecard_md_path = pathlib.Path(sys.argv[2])
harvest_dir = pathlib.Path(sys.argv[3])

data = json.loads(scorecard_json_path.read_text(encoding="utf-8"))
md_sha = hashlib.sha256(scorecard_md_path.read_bytes()).hexdigest()
json_sha = hashlib.sha256(scorecard_json_path.read_bytes()).hexdigest()

runs = int(data.get("ledgered_run_records", 0))
measured = int(data.get("runs_compared_with_measurements", 0))
executed_adv = int(data.get("executed_assessments", 0))
adv_block = data.get("adversarial", {})
adv_rows = adv_block.get("cases", [])
total_adv = len(adv_rows)
false_acc_obj = data.get("false_acceptance_total", {})
assert false_acc_obj.get("status") == "counted", f"expected counted false_acceptance_total, got {false_acc_obj}"
false_acc = int(false_acc_obj.get("count", -1))

assert runs >= 19, f"expected ledgered_run_records >= 19, got {runs}"
assert measured >= 4, f"expected at least 4 runs compared with measurements, got {measured}"
assert executed_adv == 4, f"expected executed_assessments == 4, got {executed_adv}"
assert total_adv == 8, f"expected 8 adversarial cases, got {total_adv}"
assert false_acc == 0, f"expected false_acceptance_total == 0, got {false_acc}"

no_data_adv = [r["id"] for r in adv_rows if r.get("verdict") == "NO-DATA"]
assert len(no_data_adv) == 4, f"expected 4 hardware-absent NO-DATA challenges, got {len(no_data_adv)}: {no_data_adv}"

cal = data.get("calibration")
assert isinstance(cal, dict), "missing M3/G2 calibration block in vv-scorecard.json"
conf = cal["conformal"]
eproc = cal["e_process"]
next_exp = cal["next_experiments"]

def parse_num(v, name):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, dict) and "display" in v and "bits" in v:
        return float(v["display"])
    raise AssertionError(f"{name} must be live numeric or display/bits object (not null), got {v!r}")

assert conf["recalibrating"] is False, "conformal must not be recalibrating on clean corpus"
conf_alpha = parse_num(conf["alpha"], "conformal.alpha")
conf_cov = conf["empirical_coverage"]
eproc_max_log = parse_num(eproc["max_log_e_value"], "e_process.max_log_e_value")
if measured < 1.0 / conf_alpha:
    assert conf_cov is None, f"{measured} measured rows cannot support a coverage of {conf_cov}"
else:
    conf_cov = parse_num(conf_cov, "conformal.empirical_coverage")
    assert conf_cov >= 1.0 - conf_alpha, (
        f"empirical_coverage {conf_cov} below 1-alpha={1.0 - conf_alpha}"
    )
assert eproc["any_rejected"] is False, "e-process must not reject on clean corpus"
for exp in next_exp:
    ratio = parse_num(exp["certified_optimality_ratio"], "certified_optimality_ratio")
    floor = parse_num(exp["theoretical_floor_ratio"], "theoretical_floor_ratio")
    assert ratio >= floor, f"next experiment {exp['candidate_id']} is below its optimality floor"

summary = {
    "schema": "frankensim.verify-vv-scorecard-m3.v1",
    "status": "pass",
    "dataset_total": data.get("dataset_total"),
    "ledgered_run_records": runs,
    "runs_compared_with_measurements": measured,
    "executed_adversarial_challenges": executed_adv,
    "hardware_absent_no_data_challenges": no_data_adv,
    "false_acceptance_total": false_acc,
    "conformal_alpha": conf_alpha,
    "conformal_empirical_coverage": conf_cov,
    "e_process_max_log_e": eproc_max_log,
    "e_process_any_rejected": eproc["any_rejected"],
    "next_experiments_count": len(next_exp),
    "vv_scorecard_md_sha256": md_sha,
    "vv_scorecard_json_sha256": json_sha,
    "harvest_sha256": {
        name: hashlib.sha256((harvest_dir / name).read_bytes()).hexdigest()
        for name in (
            "ledgered-runs.jsonl",
            "adversarial-assessments.jsonl",
            "calibration-summary.json",
        )
    },
}
print(json.dumps(summary, indent=2, sort_keys=True))
PY
)"

if [[ -n "$REPORT_PATH" ]]; then
    printf '%s\n' "$SUMMARY_JSON" > "$REPORT_PATH"
fi
printf '%s\n' "$SUMMARY_JSON"
