#!/usr/bin/env bash
# Terminal release-built CBC exactness Gauntlet E2E runner
# (bead frankensim-epic-bedrock-6ys.20.10).
#
# Consumes every landed fs-rand CBC contribution without reimplementing them:
# schedule/layout admission, fallible storage, limb microcursors, transactional
# execution, canonical state/resume/fork/cross-ISA policy, separately admitted
# certified execution, first-component theorem, linked chain audit, and metered
# zero-allocation certificate checking.
#
# Modes:
#   --list              enumerate modes and hostile twins, run nothing
#   --check             verify toolchain, crate surfaces, and script hygiene
#   --self-test         verify runner failure-detection against live hostile twins
#   --run smoke         bounded release smoke study + artifact replay + CBC tests
#   --run full          full release study + all CBC suites + all hostile twins
#   --negative CASE     execute one named hostile twin for real (or 'list')
#   --replay DIR        artifact-only replay verification over a study directory
#   --output-dir DIR    override artifact output directory
#
# EXIT CLASSES: 0 ok; 40 usage; 41 pipeline failure; 42 verification failure;
#               43 negative twin NOT detected.

set -u -o pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
readonly REPO_ROOT
readonly CARGO_BIN="${CARGO_BIN:-cargo}"
readonly PROBE="cbc_e2e_probe"
readonly JOBS="${CBC_E2E_JOBS:-4}"
readonly TEST_THREADS="${CBC_E2E_TEST_THREADS:-2}"
readonly TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
readonly PROBE_BIN="$TARGET_DIR/release/examples/$PROBE"
PROBE_BUILT=0

EXIT_OK=0; EXIT_USAGE=40; EXIT_PIPELINE=41; EXIT_VERIFY=42; EXIT_NEG_MISSED=43

OUT_DIR="${TMPDIR:-/tmp}/cbc-exact-e2e-artifacts"
LOG_FILE=""
SEQ=0
RECORDS=0

redact() {
  local s="$1"
  s="${s//$REPO_ROOT/<repo>}"
  s="${s//${TMPDIR:-/tmp}/<tmp>}"
  s="${s//$HOME/<home>}"
  printf '%s' "${s:0:4096}"
}

log() {
  SEQ=$((SEQ + 1))
  [ "$RECORDS" -ge 256 ] && return 0
  RECORDS=$((RECORDS + 1))
  local raw="{\"schema\":\"cbc-e2e-v3\",\"suite\":\"cbc-exact-e2e\",\"seq\":$SEQ,\"stage\":\"$1\",$2}"
  local line
  line="$(redact "$raw")"
  echo "$line"
  [ -n "$LOG_FILE" ] && echo "$line" >> "$LOG_FILE"
  return 0
}

die() {
  log "error" "\"class\":$1,\"message\":\"$2\",\"repro\":\"$3\""
  exit "$1"
}

need() {
  command -v "$1" >/dev/null 2>&1 || die "$EXIT_USAGE" "$1 required" "install $1"
}

TWINS=(
  "budget-one-under:refuses one-under base, certified, and checker work budgets before execution"
  "certificate-tamper:refuses disconnected prefix chains and corrupted winning score limbs"
  "stale-mixed-identity:refuses cross-budget certified admissions and swapped checker certificates"
  "fork-budget-reissuance:refuses over-partitioned fork budgets and duplicate continuation token replay"
  "cross-isa-strict-refusal:refuses cross-pointer-width canonical state under StrictSameTarget"
  "cancel-and-poison:enforces entry-cancel precedence at allowance=0 and terminal poll-panic poison"
)

cargo_offline_args() {
  if [ "${CBC_E2E_ONLINE:-0}" = "1" ]; then
    printf '%s' ""
  else
    printf '%s' "--offline"
  fi
}

cargo_build_subcmd() {
  if [ "${CBC_E2E_LOCAL:-0}" = "1" ]; then
    printf '%s' "lbuild"
  else
    printf '%s' "build"
  fi
}

cargo_test_subcmd() {
  if [ "${CBC_E2E_LOCAL:-0}" = "1" ]; then
    printf '%s' "ltest"
  else
    printf '%s' "test"
  fi
}

ensure_probe_built() {
  if [ "$PROBE_BUILT" -eq 1 ] && [ -x "$PROBE_BIN" ]; then
    return 0
  fi
  local offline build_cmd
  offline="$(cargo_offline_args)"
  build_cmd="$(cargo_build_subcmd)"
  # Build the release probe binary ONCE; subsequent study/replay/negative calls
  # execute the compiled binary directly with zero redundant cargo/RCH overhead.
  # shellcheck disable=SC2086
  "$CARGO_BIN" "$build_cmd" --release $offline --jobs "$JOBS" \
    -p fs-rand --example "$PROBE" \
    || die "$EXIT_PIPELINE" "failed to build release probe binary" \
           "cargo build --release -p fs-rand --example $PROBE"
  [ -x "$PROBE_BIN" ] || die "$EXIT_PIPELINE" "release probe binary missing after build" \
                             "ls <target>/release/examples/$PROBE"
  PROBE_BUILT=1
}

probe() {
  ensure_probe_built
  local out
  out="$("$PROBE_BIN" "$@")" \
    || die "$EXIT_PIPELINE" "probe invocation failed: $*" \
           "cargo run --release -p fs-rand --example $PROBE -- $*"
  while IFS= read -r raw_line; do
    [ -z "$raw_line" ] && continue
    local clean_line
    clean_line="$(redact "$raw_line")"
    echo "$clean_line"
    [ -n "$LOG_FILE" ] && echo "$clean_line" >> "$LOG_FILE"
  done <<< "$out"
}

probe_negative() {
  local case_name="$1"
  ensure_probe_built
  "$PROBE_BIN" negative "$case_name" \
    || die "$EXIT_NEG_MISSED" "hostile twin NOT detected: $case_name" \
           "./scripts/ci/e2e_cbc_exact.sh --negative $case_name"
}

run_cbc_tests() {
  local mode="$1"
  local offline test_cmd
  offline="$(cargo_offline_args)"
  test_cmd="$(cargo_test_subcmd)"
  local targets=(
    --test cbc_admission
    --test cbc_budgeted_lattice
    --test cbc_cert
    --test cbc_certificate_execution
    --test cbc_exec
    --test cbc_fallible_storage
    --test cbc_limb_cursor
    --test cbc_schedule_layout
    --test cbc_state_replay
  )
  if [ "$mode" = "full" ]; then
    targets+=(--lib)
  fi
  log "tests" "\"profile\":\"$mode\",\"jobs\":$JOBS,\"test_threads\":$TEST_THREADS,\"detail\":\"running release fs-rand CBC suites\""
  # shellcheck disable=SC2086
  RUST_TEST_THREADS="$TEST_THREADS" "$CARGO_BIN" "$test_cmd" --release $offline --jobs "$JOBS" \
    -p fs-rand "${targets[@]}" \
    || die "$EXIT_PIPELINE" "release fs-rand CBC test suite failed ($mode)" \
           "cargo test --release -p fs-rand ${targets[*]}"
}

list_cases() {
  log "list" "\"modes\":[\"list\",\"check\",\"self-test\",\"run smoke\",\"run full\",\"negative\",\"replay\"]"
  for t in "${TWINS[@]}"; do
    local name="${t%%:*}"
    local desc="${t#*:}"
    log "twin" "\"name\":\"$name\",\"description\":\"$desc\""
  done
}

run_check() {
  log "check" "\"detail\":\"verifying toolchain and CBC crate surfaces\""
  need "$CARGO_BIN"
  local required=(
    "crates/fs-rand/src/cbc.rs"
    "crates/fs-rand/src/cbc_limb.rs"
    "crates/fs-rand/src/cbc_exec.rs"
    "crates/fs-rand/src/cbc_state.rs"
    "crates/fs-rand/src/cbc_cert.rs"
    "crates/fs-rand/src/qmc.rs"
    "crates/fs-rand/examples/cbc_e2e_probe.rs"
    "crates/fs-rand/tests/cbc_certificate_execution.rs"
    "crates/fs-rand/tests/cbc_state_replay.rs"
    "crates/fs-rand/tests/cbc_budgeted_lattice.rs"
    "crates/fs-rand/CONTRACT.md"
  )
  for rel in "${required[@]}"; do
    [ -f "$REPO_ROOT/$rel" ] || die "$EXIT_USAGE" "missing required surface: $rel" "ls $rel"
  done
  log "check" "\"status\":\"pass\",\"surfaces\":${#required[@]},\"jobs\":$JOBS,\"test_threads\":$TEST_THREADS"
}

run_self_test() {
  log "self-test" "\"detail\":\"verifying live hostile twin detection\""
  local count="${#TWINS[@]}"
  [ "$count" -ge 6 ] || die "$EXIT_VERIFY" "insufficient hostile twins registered" "./scripts/ci/e2e_cbc_exact.sh --self-test"
  probe_negative "budget-one-under"
  probe_negative "certificate-tamper"
  log "self-test" "\"status\":\"pass\",\"registered_twins\":$count,\"falsifier_path\":\"live\""
}

run_smoke() {
  mkdir -p "$OUT_DIR"
  log "smoke" "\"detail\":\"emitting release CBC smoke study artifacts\",\"artifacts_dir\":\"<artifacts>\""
  probe emit-study "$OUT_DIR" smoke
  log "smoke" "\"detail\":\"running artifact-only replay verification\""
  probe verify-artifacts "$OUT_DIR"
  run_cbc_tests smoke
  log "smoke" "\"status\":\"pass\",\"authority\":\"provisional-until-committed-dsr-seal\""
}

run_full() {
  mkdir -p "$OUT_DIR"
  log "full" "\"detail\":\"emitting release CBC full study artifacts\",\"artifacts_dir\":\"<artifacts>\""
  probe emit-study "$OUT_DIR" full
  log "full" "\"detail\":\"running artifact-only replay verification\""
  probe verify-artifacts "$OUT_DIR"
  run_cbc_tests full
  log "full" "\"detail\":\"executing all registered hostile twins for real\""
  for t in "${TWINS[@]}"; do
    local name="${t%%:*}"
    probe_negative "$name"
    log "negative" "\"case\":\"$name\",\"outcome\":\"caught\""
  done
  log "full" "\"status\":\"pass\",\"authority\":\"provisional-until-committed-dsr-seal\""
}

run_negative() {
  local target="$1"
  case "$target" in
    list) list_cases ;;
    budget-one-under|certificate-tamper|stale-mixed-identity|fork-budget-reissuance|cross-isa-strict-refusal|cancel-and-poison)
      log "negative" "\"case\":\"$target\",\"detail\":\"executing live hostile twin\""
      probe_negative "$target"
      log "negative" "\"case\":\"$target\",\"outcome\":\"caught\""
      ;;
    *)
      die "$EXIT_USAGE" "unknown negative case: $target" "./scripts/ci/e2e_cbc_exact.sh --negative list"
      ;;
  esac
}

run_replay() {
  local dir="$1"
  [ -d "$dir" ] || die "$EXIT_USAGE" "replay directory not found" "./scripts/ci/e2e_cbc_exact.sh --replay <dir>"
  log "replay" "\"detail\":\"verifying retained artifacts without re-running construction\",\"artifacts_dir\":\"<artifacts>\""
  probe verify-artifacts "$dir"
  log "replay" "\"status\":\"verified\""
}

# --- Argument parsing (allows --output-dir before or after mode) ---
MODE=""
MODE_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output-dir)
      [ $# -ge 2 ] || die "$EXIT_USAGE" "--output-dir requires DIR" "$0 --output-dir <dir> --run smoke"
      OUT_DIR="$2"
      shift 2
      ;;
    --list|--check|--self-test)
      MODE="$1"
      shift
      ;;
    --run|--negative|--replay)
      [ $# -ge 2 ] || die "$EXIT_USAGE" "$1 requires an argument" "$0 $1 <arg>"
      MODE="$1"
      MODE_ARG="$2"
      shift 2
      ;;
    *)
      die "$EXIT_USAGE" "unknown argument: $1" "$0 --list"
      ;;
  esac
done

if [ -z "$MODE" ]; then
  echo "usage: $0 --list | --check | --self-test | --run smoke|full | --negative CASE|list | --replay DIR [--output-dir DIR]" >&2
  exit "$EXIT_USAGE"
fi

case "$MODE" in
  --list)      list_cases ;;
  --check)     run_check ;;
  --self-test) run_self_test ;;
  --run)
    case "$MODE_ARG" in
      smoke) mkdir -p "$OUT_DIR"; LOG_FILE="$OUT_DIR/runner.jsonl"; : > "$LOG_FILE"; run_smoke ;;
      full)  mkdir -p "$OUT_DIR"; LOG_FILE="$OUT_DIR/runner.jsonl"; : > "$LOG_FILE"; run_full ;;
      *)     die "$EXIT_USAGE" "--run requires smoke|full" "$0 --run smoke" ;;
    esac
    ;;
  --negative)  run_negative "$MODE_ARG" ;;
  --replay)    run_replay "$MODE_ARG" ;;
esac

exit "$EXIT_OK"
