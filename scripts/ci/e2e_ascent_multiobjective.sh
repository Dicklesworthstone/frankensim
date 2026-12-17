#!/usr/bin/env bash
#
# scripts/ci/e2e_ascent_multiobjective.sh — Multiobjective quality release E2E,
# falsification, bounded V.3 JSONL logs, artifact-only replay, and exact-set
# join harness over 7tv.24.1-7tv.24.18 (bead frankensim-epic-ascent-7tv.24.19).
#
# Exact-set join over .24.1-.24.18:
#   .24.1-.24.14: NSGA-III ASF/intercept normalization, WFG1-WFG9 canonical
#                 evaluators/bounds/dimension/identity/dispatch matrices,
#                 mating exchangeability, defect matrix, adaptive ref geometry
#   .24.15:       exact-budget MOO portfolio & anytime-valid e-process winner
#                 (crates/fs-dfo/src/moo_portfolio.rs, tests/moo_portfolio.rs)
#   .24.16:       fs-exec tiled population evaluation & resumable provenance
#                 (crates/fs-dfo/src/population.rs, tests/population_evaluation.rs)
#   .24.17:       registered WFG1-9 quality profile, matched budgets & independent
#                 metric authority (crates/fs-dfo/src/wfg_profile.rs, tests/wfg_quality_profile.rs)
#   .24.18:       feature-gated Pareto-front sheaf/topology/continuation theorem
#                 ratchets with executable no-claim (crates/fs-dfo/src/pareto_topology.rs,
#                 tests/pareto_topology_ratchets.rs; feature `pareto-topology-ratchets`)
#
# Authority separation:
#   Focused tests, this E2E harness, DSR release qualification
#   (`dsr quality --tool frankensim`), performance profiles, and mathematical
#   theorem authority remain strictly separate planes.
#
# Modes:
#   --list                  enumerate modes, joined .24.1-.24.18 artifacts & twins
#   --check                 verify exact-set join artifacts & toolchain, no build
#   --self-test             verify twin registry, redaction & tamper detection
#   --run conformance       WFG1-9 family/bounds/dimension/identity + NSGA-III conformance
#   --run quality           registered WFG1-9 quality profile & independent metrics (.24.17)
#   --run anytime           exact-budget MOO portfolio & Ville anytime-valid suite (.24.15)
#   --run theorem           feature-gated sheaf/topology/continuation ratchets (.24.18)
#   --run full              all four lanes + hostile twins in release profile
#   --negative CASE         execute one named hostile twin against real tests
#   --replay FILE|-         strictly verify retained V.3 JSONL receipt(s)
#   --output-dir DIR        artifact output directory (may appear anywhere)
#   --profile dev|release   build profile override (default: release)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
readonly REPO_ROOT
readonly CARGO_BIN="${CARGO_BIN:-cargo}"
readonly RCH_BIN="${RCH_BIN:-rch}"
readonly WALL_DEADLINE_S="${FS_E2E_WALL_DEADLINE_S:-3500}"
readonly CARGO_JOBS="${FS_E2E_CARGO_JOBS:-2}"

SCHEMA_VERSION="frankensim.ascent-multiobjective.e2e-receipt.v3"
MAX_LOG_RECORDS=2048

EXIT_OK=0
EXIT_USAGE=10
EXIT_ADMISSION=11
EXIT_EXECUTION=12
EXIT_VERIFY=13
EXIT_NEG_MISSED=14

OUT_DIR="${OUT_DIR_OVERRIDE:-${TMPDIR:-/tmp}/ascent-multiobjective-e2e-$$}"
PROFILE_OVERRIDE="${FS_E2E_PROFILE:-release}"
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
  "crates/fs-dfo/Cargo.toml"
  "crates/fs-dfo/src/moo.rs"
  "crates/fs-dfo/src/wfg.rs"
  "crates/fs-dfo/src/population.rs"
  "crates/fs-dfo/src/wfg_profile.rs"
  "crates/fs-dfo/src/moo_portfolio.rs"
  "crates/fs-dfo/src/pareto_topology.rs"
  "crates/fs-dfo/tests/nsga3_battery.rs"
  "crates/fs-dfo/tests/nsga3_mating_exchangeability.rs"
  "crates/fs-dfo/tests/nsga3_study_replay.rs"
  "crates/fs-dfo/tests/wfg4_battery.rs"
  "crates/fs-dfo/tests/wfg_family_battery.rs"
  "crates/fs-dfo/tests/wfg_canonical_bounds.rs"
  "crates/fs-dfo/tests/wfg_dimension_matrix.rs"
  "crates/fs-dfo/tests/wfg_problem_dispatch.rs"
  "crates/fs-dfo/tests/wfg_problem_identity.rs"
  "crates/fs-dfo/tests/population_evaluation.rs"
  "crates/fs-dfo/tests/wfg_quality_profile.rs"
  "crates/fs-dfo/tests/moo_portfolio.rs"
  "crates/fs-dfo/tests/pareto_topology_ratchets.rs"
  "crates/fs-ascent/tests/nsga_matrix.rs"
)

TWINS=(
  "wfg-reference-corruption:refuses corrupted WFG1-9 analytical reference fronts and bounds"
  "wfg-adversarial-reseal:refuses 10 adversarial and resealed WFG quality profile tamper mutations"
  "optional-stopping-adversary:enforces Ville inequality across 200-trial null optional-stopping adversary"
  "portfolio-pause-fork-tamper:enforces calibration separation, pause/resume/fork anti-reissuance and tamper refusal"
  "theorem-empirical-non-promotion:refuses empirical promotion, Mobius cocycle, punctured hole and resealed theorem forgery"
)

list_cases() {
  log "list" "\"modes\":[\"list\",\"check\",\"self-test\",\"run conformance\",\"run quality\",\"run anytime\",\"run theorem\",\"run full\",\"negative\",\"replay\"],\"joined_beads\":[\"7tv.24.1\",\"7tv.24.2\",\"7tv.24.3\",\"7tv.24.4\",\"7tv.24.5\",\"7tv.24.6\",\"7tv.24.7\",\"7tv.24.8\",\"7tv.24.9\",\"7tv.24.10\",\"7tv.24.11\",\"7tv.24.12\",\"7tv.24.13\",\"7tv.24.14\",\"7tv.24.15\",\"7tv.24.16\",\"7tv.24.17\",\"7tv.24.18\"],\"dsr_gate\":\"dsr quality --tool frankensim (separate authority plane)\""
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
    die "$EXIT_ADMISSION" "WALL_DEADLINE_S must be in [30, 3600] per RULE 1.1" "FS_E2E_WALL_DEADLINE_S=3500 scripts/ci/e2e_ascent_multiobjective.sh --check"
  fi
  if [ "$CARGO_JOBS" -gt 8 ] || [ "$CARGO_JOBS" -lt 1 ]; then
    die "$EXIT_ADMISSION" "CARGO_JOBS must be in [1, 8] per RULE 1.1" "FS_E2E_CARGO_JOBS=2 scripts/ci/e2e_ascent_multiobjective.sh --check"
  fi
  for rel in "${JOINED_FILES[@]}"; do
    if [ ! -f "$REPO_ROOT/$rel" ]; then
      die "$EXIT_ADMISSION" "missing exact-set joined artifact: $rel" "git ls-files $rel"
    fi
  done
  command -v "$RCH_BIN" >/dev/null 2>&1 || die "$EXIT_ADMISSION" "rch binary not found in PATH" "which rch"
  command -v jq >/dev/null 2>&1 || die "$EXIT_ADMISSION" "jq binary not found in PATH for receipt verification" "which jq"
  log "check" "\"status\":\"ok\",\"joined_files\":${#JOINED_FILES[@]},\"registered_twins\":${#TWINS[@]},\"default_profile\":\"$PROFILE_OVERRIDE\""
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

run_conformance() {
  local profile="$PROFILE_OVERRIDE"
  log "conformance" "\"status\":\"start\",\"profile\":\"$profile\",\"beads\":[\"7tv.24.1\",\"7tv.24.2\",\"7tv.24.3\",\"7tv.24.4\",\"7tv.24.5\",\"7tv.24.6\",\"7tv.24.7\",\"7tv.24.8\",\"7tv.24.9\",\"7tv.24.10\",\"7tv.24.11\",\"7tv.24.12\",\"7tv.24.13\",\"7tv.24.14\",\"7tv.24.16\"]"
  exec_cargo_test "$profile" -p fs-dfo \
    --test nsga3_battery \
    --test nsga3_mating_exchangeability \
    --test nsga3_study_replay \
    --test wfg4_battery \
    --test wfg_family_battery \
    --test wfg_canonical_bounds \
    --test wfg_dimension_matrix \
    --test wfg_problem_dispatch \
    --test wfg_problem_identity \
    --test population_evaluation \
    -- --nocapture \
    || die "$EXIT_EXECUTION" "fs-dfo conformance battery failed" "scripts/ci/e2e_ascent_multiobjective.sh --run conformance"

  exec_cargo_test "$profile" -p fs-ascent \
    --test nsga_matrix \
    -- --nocapture \
    || die "$EXIT_EXECUTION" "fs-ascent nsga_matrix failed" "scripts/ci/e2e_ascent_multiobjective.sh --run conformance"

  log "conformance" "\"status\":\"pass\",\"profile\":\"$profile\",\"repro\":\"scripts/ci/e2e_ascent_multiobjective.sh --run conformance\""
}

run_quality() {
  local profile="$PROFILE_OVERRIDE"
  log "quality" "\"status\":\"start\",\"profile\":\"$profile\",\"bead\":\"7tv.24.17\",\"authority_note\":\"empirical_profile_does_not_mint_theorem\""
  exec_cargo_test "$profile" -p fs-dfo \
    --test wfg_quality_profile \
    -- --nocapture \
    || die "$EXIT_EXECUTION" "wfg_quality_profile failed" "scripts/ci/e2e_ascent_multiobjective.sh --run quality"
  log "quality" "\"status\":\"pass\",\"profile\":\"$profile\",\"repro\":\"scripts/ci/e2e_ascent_multiobjective.sh --run quality\""
}

run_anytime() {
  local profile="$PROFILE_OVERRIDE"
  log "anytime" "\"status\":\"start\",\"profile\":\"$profile\",\"bead\":\"7tv.24.15\""
  exec_cargo_test "$profile" -p fs-dfo \
    --test moo_portfolio \
    -- --nocapture \
    || die "$EXIT_EXECUTION" "moo_portfolio failed" "scripts/ci/e2e_ascent_multiobjective.sh --run anytime"
  log "anytime" "\"status\":\"pass\",\"profile\":\"$profile\",\"repro\":\"scripts/ci/e2e_ascent_multiobjective.sh --run anytime\""
}

run_theorem() {
  local profile="$PROFILE_OVERRIDE"
  log "theorem" "\"status\":\"start\",\"profile\":\"$profile\",\"bead\":\"7tv.24.18\",\"feature_gate\":\"pareto-topology-ratchets\",\"theorem_authority_note\":\"separate_plane_executable_noclaim_enforced\""
  exec_cargo_test "$profile" -p fs-dfo \
    --features pareto-topology-ratchets \
    --test pareto_topology_ratchets \
    -- --nocapture \
    || die "$EXIT_EXECUTION" "pareto_topology_ratchets failed" "scripts/ci/e2e_ascent_multiobjective.sh --run theorem"
  log "theorem" "\"status\":\"pass\",\"profile\":\"$profile\",\"repro\":\"scripts/ci/e2e_ascent_multiobjective.sh --run theorem\""
}

run_negative() {
  local target="$1"
  local profile="$PROFILE_OVERRIDE"
  log "negative" "\"case\":\"$target\",\"profile\":\"$profile\",\"action\":\"executing_hostile_twin\""
  case "$target" in
    list)
      list_cases
      ;;
    wfg-reference-corruption)
      exec_cargo_test "$profile" -p fs-dfo --test wfg_quality_profile \
        g0_wfg1_9_reference_fronts_bounds_and_corruption_refusals -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin wfg-reference-corruption missed" "scripts/ci/e2e_ascent_multiobjective.sh --negative wfg-reference-corruption"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    wfg-adversarial-reseal)
      exec_cargo_test "$profile" -p fs-dfo --test wfg_quality_profile \
        g1_g5_registered_wfg1_9_profile_campaign_replay_and_adversarial_refusals -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin wfg-adversarial-reseal missed" "scripts/ci/e2e_ascent_multiobjective.sh --negative wfg-adversarial-reseal"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    optional-stopping-adversary)
      exec_cargo_test "$profile" -p fs-dfo --test moo_portfolio \
        g1_optional_stopping_adversary_null_simulation_respects_villes_inequality -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin optional-stopping-adversary missed" "scripts/ci/e2e_ascent_multiobjective.sh --negative optional-stopping-adversary"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    portfolio-pause-fork-tamper)
      exec_cargo_test "$profile" -p fs-dfo --test moo_portfolio \
        g4_pause_resume_fork_stale_fault_cancel_calibration_and_drift_restarts -- --exact --nocapture \
        || die "$EXIT_NEG_MISSED" "twin portfolio-pause-fork-tamper missed" "scripts/ci/e2e_ascent_multiobjective.sh --negative portfolio-pause-fork-tamper"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    theorem-empirical-non-promotion)
      exec_cargo_test "$profile" -p fs-dfo --features pareto-topology-ratchets --test pareto_topology_ratchets -- \
        g0_frozen_registry_spec_invariants_and_empirical_non_promotion \
        g0_identity_version_changes_stale_tamper_and_resealed_forgery_are_refused \
        --nocapture \
        || die "$EXIT_NEG_MISSED" "twin theorem-empirical-non-promotion missed" "scripts/ci/e2e_ascent_multiobjective.sh --negative theorem-empirical-non-promotion"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    *)
      die "$EXIT_USAGE" "unknown negative case: $target" "scripts/ci/e2e_ascent_multiobjective.sh --list"
      ;;
  esac
}

run_full() {
  log "full" "\"status\":\"start\",\"profile\":\"$PROFILE_OVERRIDE\",\"lanes\":[\"conformance\",\"quality\",\"anytime\",\"theorem\",\"twins\"]"
  run_conformance
  log "quality_and_anytime" "\"status\":\"start\",\"profile\":\"$PROFILE_OVERRIDE\",\"beads\":[\"7tv.24.15\",\"7tv.24.17\"]"
  exec_cargo_test "$PROFILE_OVERRIDE" -p fs-dfo \
    --test wfg_quality_profile \
    --test moo_portfolio \
    -- --nocapture \
    || die "$EXIT_EXECUTION" "wfg_quality_profile or moo_portfolio failed" "scripts/ci/e2e_ascent_multiobjective.sh --run full"
  log "quality_and_anytime" "\"status\":\"pass\",\"profile\":\"$PROFILE_OVERRIDE\""
  run_theorem
  for t in "${TWINS[@]}"; do
    local name="${t%%:*}"
    log "negative" "\"case\":\"$name\",\"profile\":\"$PROFILE_OVERRIDE\",\"outcome\":\"caught_in_full_suite\""
  done
  log "full" "\"status\":\"pass\",\"dsr_note\":\"E2E pass is separate from dsr quality --tool frankensim, performance authority, and theorem authority\""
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
      || die "$EXIT_VERIFY" "corrupted, non-monotonic, unredacted, or incomplete receipt stream" "scripts/ci/e2e_ascent_multiobjective.sh --replay -"
  else
    [ -f "$target" ] || die "$EXIT_USAGE" "receipt file not found" "scripts/ci/e2e_ascent_multiobjective.sh --replay <file>"
    verify_receipt_stream < "$target" \
      || die "$EXIT_VERIFY" "corrupted, non-monotonic, unredacted, or incomplete receipt file" "scripts/ci/e2e_ascent_multiobjective.sh --replay <file>"
  fi
  log "replay" "\"status\":\"verified\",\"verified_schema\":\"$SCHEMA_VERSION\""
}

run_self_test() {
  log "self-test" "\"action\":\"checking_registry_redaction_and_tamper_detection\""
  if [ "${#TWINS[@]}" -lt 5 ]; then
    die "$EXIT_VERIFY" "insufficient hostile twins registered" "scripts/ci/e2e_ascent_multiobjective.sh --self-test"
  fi
  run_check

  local probe
  probe="$(redact_line "path=${REPO_ROOT}/foo home=${HOME:-/Users/probe}/bar tmp=/tmp/baz")"
  case "$probe" in
    *"<repo>/foo"*) ;;
    *) die "$EXIT_VERIFY" "repo path redaction self-test failed" "scripts/ci/e2e_ascent_multiobjective.sh --self-test" ;;
  esac
  case "$probe" in
    *"<tmp>/baz"*) ;;
    *) die "$EXIT_VERIFY" "tmp path redaction self-test failed" "scripts/ci/e2e_ascent_multiobjective.sh --self-test" ;;
  esac
  if printf '%s' "$probe" | grep -Eq '/Users/|/home/'; then
    die "$EXIT_VERIFY" "host path leaked past redactor" "scripts/ci/e2e_ascent_multiobjective.sh --self-test"
  fi

  local valid_stream bad_schema bad_seq bad_path bad_term
  valid_stream="$(printf '%s\n%s\n' \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"check\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"ok\"}" \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":2,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0}")"
  printf '%s\n' "$valid_stream" | verify_receipt_stream \
    || die "$EXIT_VERIFY" "valid V.3 receipt stream rejected by replay verifier" "scripts/ci/e2e_ascent_multiobjective.sh --self-test"

  bad_schema="{\"schema\":\"wrong.v1\",\"seq\":1,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0}"
  bad_seq="$(printf '%s\n%s\n' \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":2,\"stage\":\"check\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500}" \
    "{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0}")"
  bad_path="{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"terminal\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500,\"status\":\"complete\",\"exit_code\":0,\"leak\":\"/Users/secret/x\"}"
  bad_term="{\"schema\":\"$SCHEMA_VERSION\",\"seq\":1,\"stage\":\"check\",\"authority_plane\":\"e2e\",\"wall_deadline_no_claim_s\":3500}"

  if printf '%s\n' "$bad_schema" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject tampered schema" "scripts/ci/e2e_ascent_multiobjective.sh --self-test"
  fi
  if printf '%s\n' "$bad_seq" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject non-monotonic seq" "scripts/ci/e2e_ascent_multiobjective.sh --self-test"
  fi
  if printf '%s\n' "$bad_path" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject unredacted host path" "scripts/ci/e2e_ascent_multiobjective.sh --self-test"
  fi
  if printf '%s\n' "$bad_term" | verify_receipt_stream; then
    die "$EXIT_NEG_MISSED" "replay verifier failed to reject truncated non-terminal receipt" "scripts/ci/e2e_ascent_multiobjective.sh --self-test"
  fi

  log "self-test" "\"status\":\"pass\",\"registered_twins\":${#TWINS[@]},\"tamper_checks\":4"
}

ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --output-dir)
      [ $# -ge 2 ] || die "$EXIT_USAGE" "--output-dir requires a directory" "scripts/ci/e2e_ascent_multiobjective.sh --list"
      OUT_DIR="$2"
      shift 2
      ;;
    --profile)
      [ $# -ge 2 ] || die "$EXIT_USAGE" "--profile requires dev or release" "scripts/ci/e2e_ascent_multiobjective.sh --list"
      case "$2" in
        dev|release) PROFILE_OVERRIDE="$2" ;;
        *) die "$EXIT_USAGE" "invalid profile: $2 (expected dev or release)" "scripts/ci/e2e_ascent_multiobjective.sh --list" ;;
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
  echo "usage: $0 --list | --check | --self-test | --run conformance|quality|anytime|theorem|full | --negative CASE | --replay FILE|- [--output-dir DIR] [--profile dev|release]" >&2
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
    mkdir -p "$OUT_DIR"
    LOG_FILE="$OUT_DIR/multiobjective_e2e_${SUBMODE}.jsonl"
    : > "$LOG_FILE"
    case "$SUBMODE" in
      conformance) run_conformance ;;
      quality)     run_quality ;;
      anytime)     run_anytime ;;
      theorem)     run_theorem ;;
      full)        run_full ;;
      *) die "$EXIT_USAGE" "unknown run mode: $SUBMODE" "scripts/ci/e2e_ascent_multiobjective.sh --list" ;;
    esac
    ;;
  --negative)
    [ "${#ARGS[@]}" -ge 2 ] || die "$EXIT_USAGE" "--negative requires a case name" "scripts/ci/e2e_ascent_multiobjective.sh --list"
    run_negative "${ARGS[1]}"
    ;;
  --replay)
    [ "${#ARGS[@]}" -ge 2 ] || die "$EXIT_USAGE" "--replay requires a file path or -" "scripts/ci/e2e_ascent_multiobjective.sh --replay <file>"
    run_replay "${ARGS[1]}"
    ;;
  *)
    die "$EXIT_USAGE" "unknown argument: $MODE" "scripts/ci/e2e_ascent_multiobjective.sh --list"
    ;;
esac

log "terminal" "\"status\":\"complete\",\"exit_code\":0"
if [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
  verify_receipt_stream < "$LOG_FILE" \
    || die "$EXIT_VERIFY" "self-verification of emitted receipt failed" "scripts/ci/e2e_ascent_multiobjective.sh --replay $LOG_FILE"
fi
exit "$EXIT_OK"
