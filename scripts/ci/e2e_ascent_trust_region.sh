#!/usr/bin/env bash
#
# scripts/ci/e2e_ascent_trust_region.sh — Trust-region release no-mock E2E,
# fault replay, bounded V.3 JSONL logs, and exact-set join harness
# (bead frankensim-epic-ascent-7tv.25.6).
#
# Exact-set join over .25.1-.25.5 and lower-layer nonlinear solver handoff:
#   .25.1: crates/fs-ascent/src/trust/ + reverse_newton + trust_region_study_replay
#   .25.2: budget-exact Cx-aware trust-region adapter & atomic step publication
#   .25.3: scale-safe Steihaug & final-model roles + reconstructible ledger
#   .25.4: canonical resumable state, pause/migrate/fork & budget anti-reissuance
#   .25.5: independent Dd trust-region receipt/theorem/KKT checker
#          (crates/fs-ascent/tests/trust_region_authority.rs)
#
# Authority separation:
#   Focused unit/integration tests, this E2E harness, DSR release qualification
#   (`dsr quality --tool frankensim`), and mathematical theorem authority remain
#   explicitly distinct planes. A green E2E run never substitutes for DSR proof
#   or mathematical proof.
#
# Modes:
#   --list                  enumerate modes, joined suites, and hostile twins
#   --check                 verify exact-set join files and toolchain, no build
#   --self-test             verify twin registry, redaction, and tamper detection
#   --run smoke             bounded smoke battery (study replay + core checker)
#   --run full              full release-built battery across .25.1-.25.5 + twins
#   --negative CASE         execute one named hostile twin against real tests
#   --replay FILE|-         strictly verify retained V.3 JSONL receipt(s)
#   --output-dir DIR        artifact output directory (may appear anywhere)
#   --profile dev|release   build profile override (default: dev smoke / release full)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
readonly REPO_ROOT
readonly CARGO_BIN="${CARGO_BIN:-cargo}"
readonly RCH_BIN="${RCH_BIN:-rch}"
readonly WALL_DEADLINE_S="${FS_E2E_WALL_DEADLINE_S:-3500}"
readonly CARGO_JOBS="${FS_E2E_CARGO_JOBS:-2}"

SCHEMA_VERSION="frankensim.ascent-trust-region.e2e-receipt.v3"
MAX_LOG_RECORDS=2048

EXIT_OK=0
EXIT_USAGE=10
EXIT_ADMISSION=11
EXIT_EXECUTION=12
EXIT_VERIFY=13
EXIT_NEG_MISSED=14

OUT_DIR="${OUT_DIR_OVERRIDE:-${TMPDIR:-/tmp}/ascent-trust-region-e2e-$$}"
PROFILE_OVERRIDE="${FS_E2E_PROFILE:-}"
LOG_FILE=""
SEQ=0
RECORDS=0

redact_line() {
  local line="$1"
  line="${line//$REPO_ROOT/<repo>}"
  if [ -n "${TMPDIR:-}" ]; then
    line="${line//${TMPDIR%/}/<tmp>}"
  fi
  line="${line//\/tmp/<tmp>}"
  if [ -n "${HOME:-}" ]; then
    line="${line//$HOME/<home>}"
  fi
  printf '%s' "$line"
}

log() {
  SEQ=$((SEQ + 1))
  if [ "$RECORDS" -ge "$MAX_LOG_RECORDS" ]; then
    return 0
  fi
  RECORDS=$((RECORDS + 1))
  local stage="$1"
  local payload="$2"
  local raw="{\"schema\":\"$SCHEMA_VERSION\",\"seq\":$SEQ,\"stage\":\"$stage\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":$WALL_DEADLINE_S,$payload}"
  local line
  line="$(redact_line "$raw")"
  printf '%s\n' "$line"
  if [ -n "$LOG_FILE" ]; then
    printf '%s\n' "$line" >> "$LOG_FILE"
  fi
}

die() {
  local code="$1"
  local msg="$2"
  local repro="${3:-}"
  log "error" "\"class\":$code,\"message\":\"$msg\",\"repro\":\"$repro\""
  exit "$code"
}

JOINED_FILES=(
  "crates/fs-ascent/src/trust.rs"
  "crates/fs-ascent/src/trust/engine.rs"
  "crates/fs-ascent/src/trust/engine/krylov.rs"
  "crates/fs-ascent/src/trust/engine/preconditioner.rs"
  "crates/fs-ascent/src/trust/engine/range.rs"
  "crates/fs-ascent/src/trust/engine/budget_tests.rs"
  "crates/fs-ascent/src/trust/engine/krylov_tests.rs"
  "crates/fs-ascent/src/trust/engine/preconditioner_tests.rs"
  "crates/fs-ascent/src/trust/engine/range_tests.rs"
  "crates/fs-ascent/src/trust/engine/tests.rs"
  "crates/fs-ascent/tests/reverse_newton.rs"
  "crates/fs-ascent/tests/conductivity_newton.rs"
  "crates/fs-ascent/tests/projected_al.rs"
  "crates/fs-ascent/tests/trust_region_study_replay.rs"
  "crates/fs-ascent/tests/trust_region_authority.rs"
)

TWINS=(
  "seeded-red-mutation:refuses stale and resealed trust-region receipt mutations on Rosenbrock replay"
  "saddle-no-promotion:refuses promoting convergence at an indefinite saddle point to a local minimum"
  "mutation-matrix-precedence:enforces 24-case receipt/KKT/step/curvature mutation matrix and 12-level deterministic precedence"
  "pause-resume-fork-anti-reissuance:enforces pause/migrate/resume/fork ancestry and exact logical budget anti-reissuance"
  "honest-failure-preconditioner-refusal:validates malformed callback / preconditioner refusal and honest failure without promotion"
)

list_cases() {
  log "list" "\"modes\":[\"list\",\"check\",\"self-test\",\"run smoke\",\"run full\",\"negative\",\"replay\"],\"joined_beads\":[\"7tv.25.1\",\"7tv.25.2\",\"7tv.25.3\",\"7tv.25.4\",\"7tv.25.5\"],\"dsr_gate\":\"dsr quality --tool frankensim (separate authority plane)\""
  for f in "${JOINED_FILES[@]}"; do
    log "joined_artifact" "\"path\":\"<repo>/$f\""
  done
  for t in "${TWINS[@]}"; do
    local name="${t%%:*}"
    local desc="${t#*:}"
    log "twin" "\"name\":\"$name\",\"description\":\"$desc\""
  done
}

run_check() {
  log "check" "\"status\":\"validating exact-set join artifacts and toolchain\""
  if [ "$WALL_DEADLINE_S" -gt 3600 ] || [ "$WALL_DEADLINE_S" -lt 30 ]; then
    die "$EXIT_ADMISSION" "WALL_DEADLINE_S must be in [30, 3600] per RULE 1.1" "FS_E2E_WALL_DEADLINE_S=3500 scripts/ci/e2e_ascent_trust_region.sh --check"
  fi
  if [ "$CARGO_JOBS" -gt 8 ] || [ "$CARGO_JOBS" -lt 1 ]; then
    die "$EXIT_ADMISSION" "CARGO_JOBS must be in [1, 8] per RULE 1.1" "FS_E2E_CARGO_JOBS=2 scripts/ci/e2e_ascent_trust_region.sh --check"
  fi
  for rel in "${JOINED_FILES[@]}"; do
    if [ ! -f "$REPO_ROOT/$rel" ]; then
      die "$EXIT_ADMISSION" "missing exact-set joined artifact: $rel" "git ls-files $rel"
    fi
  done
  command -v "$RCH_BIN" >/dev/null 2>&1 || die "$EXIT_ADMISSION" "rch binary not found in PATH" "which rch"
  command -v jq >/dev/null 2>&1 || die "$EXIT_ADMISSION" "jq binary not found in PATH for receipt verification" "which jq"
  log "check" "\"status\":\"ok\",\"joined_files\":${#JOINED_FILES[@]},\"registered_twins\":${#TWINS[@]},\"profile_default_full\":\"release\""
}

exec_cargo_test() {
  local profile="$1"
  shift
  local profile_args=()
  if [ "$profile" = "release" ]; then
    profile_args+=(--release)
  else
    profile_args+=(--config 'profile.dev.debug=0' --config 'profile.test.debug=0' --config 'profile.dev.incremental=false')
  fi

  local rch_extra=()
  if [ -n "${RCH_EXEC_FLAGS:-}" ]; then
    # shellcheck disable=SC2206
    rch_extra=(${RCH_EXEC_FLAGS})
  fi

  (
    cd "$REPO_ROOT"
    RCH_REQUIRE_REMOTE=1 \
      RCH_SSH_CONTROL_PERSIST_SECS="${RCH_SSH_CONTROL_PERSIST_SECS:-120}" \
      RCH_SSH_SERVER_ALIVE_INTERVAL_SECS="${RCH_SSH_SERVER_ALIVE_INTERVAL_SECS:-15}" \
      RCH_SYNC_TIMEOUT_MS="${RCH_SYNC_TIMEOUT_MS:-900000}" \
      timeout -k 30 "$WALL_DEADLINE_S" \
      "$RCH_BIN" exec "${rch_extra[@]}" -- \
      "$CARGO_BIN" test --offline --no-fail-fast -j "$CARGO_JOBS" \
      "${profile_args[@]}" "$@"
  ) >&2
}

run_smoke() {
  local profile="${PROFILE_OVERRIDE:-dev}"
  log "smoke" "\"status\":\"start\",\"profile\":\"$profile\",\"suites\":[\"trust_region_study_replay\",\"trust_region_authority::g1_analytic\",\"trust_region_authority::g0_saddle\"]"

  exec_cargo_test "$profile" -p fs-ascent \
    --test trust_region_study_replay \
    --test trust_region_authority \
    -- \
    trust_region_study_replays_and_rejects_seeded_red_mutation \
    g1_analytic_spd_boundary_indefinite_and_rescaled_oracles_pass_independent_checker \
    g0_convergence_on_indefinite_saddle_cannot_promote_to_local_minimum \
    --nocapture \
    || die "$EXIT_EXECUTION" "trust_region smoke suite failed" "scripts/ci/e2e_ascent_trust_region.sh --run smoke"

  log "smoke" "\"status\":\"pass\",\"profile\":\"$profile\",\"repro\":\"scripts/ci/e2e_ascent_trust_region.sh --run smoke\""
}

run_negative() {
  local target="$1"
  local profile="${PROFILE_OVERRIDE:-dev}"
  log "negative" "\"case\":\"$target\",\"profile\":\"$profile\",\"action\":\"executing_hostile_twin\""
  case "$target" in
    list)
      list_cases
      ;;
    seeded-red-mutation)
      exec_cargo_test "$profile" -p fs-ascent --test trust_region_study_replay \
        trust_region_study_replays_and_rejects_seeded_red_mutation -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin seeded-red-mutation missed" "scripts/ci/e2e_ascent_trust_region.sh --negative seeded-red-mutation"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    saddle-no-promotion)
      exec_cargo_test "$profile" -p fs-ascent --test trust_region_authority \
        g0_convergence_on_indefinite_saddle_cannot_promote_to_local_minimum -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin saddle-no-promotion missed" "scripts/ci/e2e_ascent_trust_region.sh --negative saddle-no-promotion"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    mutation-matrix-precedence)
      exec_cargo_test "$profile" -p fs-ascent --test trust_region_authority \
        g0_comprehensive_mutation_matrix_and_deterministic_error_precedence -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin mutation-matrix-precedence missed" "scripts/ci/e2e_ascent_trust_region.sh --negative mutation-matrix-precedence"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    pause-resume-fork-anti-reissuance)
      exec_cargo_test "$profile" -p fs-ascent --test trust_region_authority \
        g4_checkpoint_pause_resume_fork_and_budget_anti_reissuance -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin pause-resume-fork-anti-reissuance missed" "scripts/ci/e2e_ascent_trust_region.sh --negative pause-resume-fork-anti-reissuance"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    honest-failure-preconditioner-refusal)
      exec_cargo_test "$profile" -p fs-ascent --test trust_region_authority \
        g4_honest_failure_and_preconditioner_refusal_validate_without_promotion -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin honest-failure-preconditioner-refusal missed" "scripts/ci/e2e_ascent_trust_region.sh --negative honest-failure-preconditioner-refusal"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    *)
      die "$EXIT_USAGE" "unknown negative case: $target" "scripts/ci/e2e_ascent_trust_region.sh --list"
      ;;
  esac
}

run_full() {
  local profile="${PROFILE_OVERRIDE:-release}"
  log "full" "\"status\":\"start\",\"profile\":\"$profile\",\"joined_beads\":[\"7tv.25.1\",\"7tv.25.2\",\"7tv.25.3\",\"7tv.25.4\",\"7tv.25.5\"]"

  log "full" "\"step\":\"lib_trust_engine\",\"beads\":[\"7tv.25.1\",\"7tv.25.2\",\"7tv.25.3\",\"7tv.25.4\"]"
  exec_cargo_test "$profile" -p fs-ascent --lib trust:: -- --nocapture \
    || die "$EXIT_EXECUTION" "fs-ascent --lib trust:: failed" "scripts/ci/e2e_ascent_trust_region.sh --run full"

  log "full" "\"step\":\"all_trust_region_integration_and_twins\",\"features\":[\"conduction-design\"],\"tests\":[\"reverse_newton\",\"conductivity_newton\",\"projected_al\",\"trust_region_study_replay\",\"trust_region_authority\"],\"twins_count\":${#TWINS[@]}"
  exec_cargo_test "$profile" -p fs-ascent \
    --features conduction-design \
    --test reverse_newton \
    --test conductivity_newton \
    --test projected_al \
    --test trust_region_study_replay \
    --test trust_region_authority \
    -- --nocapture \
    || die "$EXIT_EXECUTION" "trust-region integration, replay, or authority twin suite failed" "scripts/ci/e2e_ascent_trust_region.sh --run full"

  for t in "${TWINS[@]}"; do
    local name="${t%%:*}"
    log "negative" "\"case\":\"$name\",\"profile\":\"$profile\",\"outcome\":\"caught_in_full_suite\""
  done

  log "full" "\"status\":\"pass\",\"profile\":\"$profile\",\"dsr_note\":\"E2E pass is separate from dsr quality --tool frankensim and theorem authority\""
}

verify_receipt_stream() {
  local expected_schema="$SCHEMA_VERSION"
  jq -e -s --arg schema "$expected_schema" --argjson cap "$MAX_LOG_RECORDS" '
    . as $rows
    | ($rows | length > 0)
    and ($rows | length <= $cap)
    and all($rows[]; (type == "object")
        and (.schema == $schema)
        and ((.seq | type) == "number")
        and ((.stage | type) == "string")
        and (.authority_plane == "e2e")
        and ((.wall_deadline_no_claim_s | type) == "number")
        and ((tojson | test("/Users/|/home/|/var/folders/")) | not))
    and (([$rows[].seq] | length) == ([$rows[].seq] | unique | length))
    and ($rows[0].seq == 1)
    and (reduce range(1; ($rows | length)) as $i (true; . and ($rows[$i].seq > $rows[$i - 1].seq)))
    and ($rows[-1].stage == "terminal" and $rows[-1].status == "complete" and $rows[-1].exit_code == 0)
  ' >/dev/null 2>&1
}

run_replay() {
  local target="$1"
  log "replay" "\"target\":\"<artifact>\",\"action\":\"verifying_retained_v3_jsonl\""
  if [ "$target" = "-" ]; then
    verify_receipt_stream \
      || die "$EXIT_VERIFY" "corrupted, non-monotonic, unredacted, or incomplete receipt stream" "scripts/ci/e2e_ascent_trust_region.sh --replay -"
  else
    [ -f "$target" ] || die "$EXIT_USAGE" "receipt file not found" "scripts/ci/e2e_ascent_trust_region.sh --replay <file>"
    verify_receipt_stream < "$target" \
      || die "$EXIT_VERIFY" "corrupted, non-monotonic, unredacted, or incomplete receipt file" "scripts/ci/e2e_ascent_trust_region.sh --replay <file>"
  fi
  log "replay" "\"status\":\"verified\",\"verified_schema\":\"$SCHEMA_VERSION\""
}

run_self_test() {
  log "self-test" "\"action\":\"checking_registry_redaction_and_tamper_detection\""
  if [ "${#TWINS[@]}" -lt 5 ]; then
    die "$EXIT_VERIFY" "insufficient hostile twins registered" "scripts/ci/e2e_ascent_trust_region.sh --self-test"
  fi
  run_check

  # 1. Verify redaction strips host paths.
  local probe
  probe="$(redact_line "path=${REPO_ROOT}/foo home=${HOME:-/Users/probe}/bar tmp=/tmp/baz")"
  case "$probe" in
    *"<repo>/foo"*) ;;
    *) die "$EXIT_VERIFY" "repo path redaction self-test failed" "scripts/ci/e2e_ascent_trust_region.sh --self-test" ;;
  esac
  case "$probe" in
    *"<tmp>/baz"*) ;;
    *) die "$EXIT_VERIFY" "tmp path redaction self-test failed" "scripts/ci/e2e_ascent_trust_region.sh --self-test" ;;
  esac
  if printf '%s' "$probe" | grep -Eq '/Users/|/home/'; then
    die "$EXIT_VERIFY" "host path leaked past redactor" "scripts/ci/e2e_ascent_trust_region.sh --self-test"
  fi

  # 2. Verify valid synthetic V.3 stream passes replay checker.
  local valid_stream
  valid_stream="$(printf '%s\n%s\n' \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"check\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"ok\"}" \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":2,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0}")"
  printf '%s\n' "$valid_stream" | verify_receipt_stream \
    || die "$EXIT_VERIFY" "valid V.3 receipt stream rejected by replay verifier" "scripts/ci/e2e_ascent_trust_region.sh --self-test"

  # 3. Verify tampered streams are strictly rejected (wrong schema, non-monotonic seq, unredacted path, missing terminal).
  local bad_schema bad_seq bad_path bad_term
  bad_schema="{\"schema\":\"wrong.v1\",\"seq\":1,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0}"
  bad_seq="$(printf '%s\n%s\n' \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":2,\"stage\":\"check\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500}" \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0}")"
  bad_path="{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0,\"leak\":\"/Users/secret/x\"}"
  bad_term="{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"check\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500}"

  if printf '%s\n' "$bad_schema" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject tampered schema" "scripts/ci/e2e_ascent_trust_region.sh --self-test"
  fi
  if printf '%s\n' "$bad_seq" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject non-monotonic seq" "scripts/ci/e2e_ascent_trust_region.sh --self-test"
  fi
  if printf '%s\n' "$bad_path" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject unredacted host path" "scripts/ci/e2e_ascent_trust_region.sh --self-test"
  fi
  if printf '%s\n' "$bad_term" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject truncated non-terminal receipt" "scripts/ci/e2e_ascent_trust_region.sh --self-test"
  fi

  log "self-test" "\"status\":\"pass\",\"registered_twins\":${#TWINS[@]},\"tamper_checks\":4"
}

# --- Parse global options (--output-dir, --profile) in any position ---
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --output-dir)
      [ $# -ge 2 ] || die "$EXIT_USAGE" "--output-dir requires a directory" "scripts/ci/e2e_ascent_trust_region.sh --list"
      OUT_DIR="$2"
      shift 2
      ;;
    --profile)
      [ $# -ge 2 ] || die "$EXIT_USAGE" "--profile requires dev or release" "scripts/ci/e2e_ascent_trust_region.sh --list"
      case "$2" in
        dev|release) PROFILE_OVERRIDE="$2" ;;
        *) die "$EXIT_USAGE" "invalid profile: $2 (expected dev or release)" "scripts/ci/e2e_ascent_trust_region.sh --list" ;;
      esac
      shift 2
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [ "${#ARGS[@]}" -eq 0 ]; then
  echo "usage: $0 --list | --check | --self-test | --run smoke|full | --negative CASE | --replay FILE|- [--output-dir DIR] [--profile dev|release]" >&2
  exit "$EXIT_USAGE"
fi

MODE="${ARGS[0]}"

case "$MODE" in
  --list)
    list_cases
    ;;
  --check)
    run_check
    ;;
  --self-test)
    run_self_test
    ;;
  --run)
    SUBMODE="${ARGS[1]:-}"
    case "$SUBMODE" in
      smoke)
        mkdir -p "$OUT_DIR"
        LOG_FILE="$OUT_DIR/trust_region_e2e_smoke.jsonl"
        : > "$LOG_FILE"
        run_smoke
        ;;
      full)
        mkdir -p "$OUT_DIR"
        LOG_FILE="$OUT_DIR/trust_region_e2e_full.jsonl"
        : > "$LOG_FILE"
        run_full
        ;;
      *)
        die "$EXIT_USAGE" "unknown run mode: $SUBMODE" "scripts/ci/e2e_ascent_trust_region.sh --run smoke|full"
        ;;
    esac
    ;;
  --negative)
    [ "${#ARGS[@]}" -ge 2 ] || die "$EXIT_USAGE" "--negative requires a case name" "scripts/ci/e2e_ascent_trust_region.sh --list"
    run_negative "${ARGS[1]}"
    ;;
  --replay)
    [ "${#ARGS[@]}" -ge 2 ] || die "$EXIT_USAGE" "--replay requires a file path or -" "scripts/ci/e2e_ascent_trust_region.sh --replay <file>"
    run_replay "${ARGS[1]}"
    ;;
  *)
    die "$EXIT_USAGE" "unknown argument: $MODE" "scripts/ci/e2e_ascent_trust_region.sh --list"
    ;;
esac

log "terminal" "\"status\":\"complete\",\"exit_code\":0"
if [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
  verify_receipt_stream < "$LOG_FILE" \
    || die "$EXIT_VERIFY" "self-verification of emitted receipt failed" "scripts/ci/e2e_ascent_trust_region.sh --replay $LOG_FILE"
fi
exit "$EXIT_OK"
