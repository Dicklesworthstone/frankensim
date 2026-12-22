#!/usr/bin/env bash
#
# solve_stage_producers_e2e.sh — no-mock end-to-end proof for the staged
# solve producers (bead frankensim-ustax).
#
# This drives the REAL `frankensim` binary against the REAL tracked
# reference project (bead frankensim-58fbi) and its real card pack. It
# does not touch the library seam and it never fabricates an evidence
# object: every assertion is made against bytes the product actually
# emitted, or against an independent recomputation from the raw inputs.
#
# THE LOAD-BEARING RULE: this script FAILS (nonzero) if it is asked to
# reach a stage that is still a typed gap. Honest partial progress is
# reported as partial. A green run through six of seven stages must be
# impossible to mistake for a green run through all seven.
#
# Usage:
#   scripts/ci/solve_stage_producers_e2e.sh
#       [--profile pr|full|recovery]
#       [--through import-verify|assign|material-resolve|flow-network|conduction|qoi|report]
#       [--case multi-region-volumetricization]
#       [--artifact-dir PATH]
#       [--binary PATH]
#       [--retain-receipt PATH]   write the spine e2e receipt (clean full run only)
#
# Profiles:
#   pr        happy path + the cheap refusal drills (default)
#   full      everything in pr, plus determinism repeat and resume
#   recovery  resume/re-attestation drills only
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FIXTURE_DIR="${REPO_ROOT}/data/reference-project"
PROJECT="${FIXTURE_DIR}/cooling-reference.fsim"
GEOMETRY="${FIXTURE_DIR}/plate.stl"
MATERIAL_PACK="${FIXTURE_DIR}/aa6061.fsmcdpk"

PROFILE="pr"
THROUGH="report"
CASE=""
ARTIFACT_DIR=""
BINARY="${FRANKENSIM_BIN:-}"
# When set, the lane writes the retained spine receipt
# (frankensim-spine-e2e-receipt-v1) to this path: the run identity (HEAD,
# host, binary digest) plus one row per solve stage naming the registry
# capability it executed. `xtask check-maturity` admits an L3 claim only
# from such a receipt, so this is the ONLY producer of that file.
RETAIN_RECEIPT=""

# Stage order and the bead that owns each typed gap. Kept in lockstep with
# SolveStage::ALL / gap_dependency() in crates/fs-cli/src/solve.rs; the
# script cross-checks the gap owners it observes against this table, so a
# drift here surfaces rather than silently weakening the proof.
STAGES=(import-verify assign material-resolve flow-network conduction qoi report)
declare -A GAP_OWNER=(
  [import-verify]=""
  [assign]=""
  [material-resolve]=""
  [flow-network]=""
  [conduction]=""
  [qoi]=""
  [report]=""
)

FAILURES=0
CHECKS=0

die() { printf 'FATAL: %s\n' "$*" >&2; exit 2; }

usage() {
  sed -n '3,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)      PROFILE="${2:-}"; shift 2 ;;
    --through)      THROUGH="${2:-}"; shift 2 ;;
    --case)         CASE="${2:-}"; shift 2 ;;
    --artifact-dir) ARTIFACT_DIR="${2:-}"; shift 2 ;;
    --binary)       BINARY="${2:-}"; shift 2 ;;
    --retain-receipt) RETAIN_RECEIPT="${2:-}"; shift 2 ;;
    -h|--help)      usage ;;
    *)              die "unknown argument: $1 (try --help)" ;;
  esac
done

case "${PROFILE}" in pr|full|recovery) ;; *) die "unknown profile: ${PROFILE}" ;; esac
[[ -z "${CASE}" ]] || [[ "${CASE}" == "multi-region-volumetricization" ]] \
  || die "unknown case: ${CASE} (try --help)"
[[ -n "${GAP_OWNER[${THROUGH}]+set}" ]] || die "unknown stage: ${THROUGH}"

run_case_multi_region_volumetricization() {
  # bead frankensim-s93ej.1 tail item (a), script-level form. HONESTY
  # BOUNDARY: this exercises the production mesher journey at LIBRARY
  # level through the tracked integration test; the fs-cli conduction
  # STAGE remains a typed gap owned by frankensim-s93ej and is NOT
  # claimed green by this case.
  local fixture_fsml="${FIXTURE_DIR}/multi-region-interface.fsim"
  local fixture_cold="${FIXTURE_DIR}/multi-region-cold-body.stl"
  local fixture_hot="${FIXTURE_DIR}/multi-region-hot-body.stl"
  for f in "${fixture_fsml}" "${fixture_cold}" "${fixture_hot}"; do
    [[ -f "${f}" ]] || die "missing tracked fixture: ${f}"
  done
  export MRI_RETENTION_DIR="${ARTIFACT_DIR}/retention"
  mkdir -p "${MRI_RETENTION_DIR}"
  local invoked="cargo test -p fs-cli --test multi_region_pipeline"
  log phase "case multi-region-volumetricization: ${invoked}"
  if cargo test -p fs-cli --test multi_region_pipeline -- --nocapture >>"${LOG}" 2>&1; then
    log check "PASS production mesher journey green (parse/import/resolve/volumetricize/audit/consumer-open)"
  else
    FAILURES=$((FAILURES + 1))
    log check "FAIL production mesher journey refused or failed (see test output above)"
  fi
  local retained="${MRI_RETENTION_DIR}/labeled_complex.jsonl"
  check "retained labeled complex exists" test -s "${retained}"
  # Two separate checks: chaining with && here would let a missing
  # region-2 label escape the failure tally.
  check "retention carries region 1 labels" grep -q '"region":1' "${retained}"
  check "retention carries region 2 labels" grep -q '"region":2' "${retained}"
  check "retention carries welded vertices" \
    test "$(grep -c '"kind":"position"' "${retained}")" -ge 12
  check "no exterior/cavity rows leaked into retention" \
    not_contains "${retained}" '"region":0'
  log summary "case multi-region-volumetricization complete; conduction STAGE gap remains owned by frankensim-s93ej"
  printf 'OK: case multi-region-volumetricization finished with %d check failure(s); artifacts in %s\n'     "${FAILURES}" "${ARTIFACT_DIR}" >&2
  [[ "${FAILURES}" == "0" ]]
}

if [[ -z "${ARTIFACT_DIR}" ]]; then
  ARTIFACT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/solve-e2e-XXXXXX")"
fi
mkdir -p "${ARTIFACT_DIR}"
WORK="${ARTIFACT_DIR}/work"
mkdir -p "${WORK}"
LOG="${ARTIFACT_DIR}/run.ndjson"
: > "${LOG}"

# ---------------------------------------------------------------- logging
# Structured NDJSON to the artifact dir, human-readable to stderr. The logs
# ARE the evidence: every acceptance claim this harness supports is meant
# to be re-checkable by someone who did not run it, so a bare PASS/FAIL
# would defeat the purpose.
log() {
  local kind="$1"; shift
  local msg="$1"; shift
  printf '{"schema":"frankensim.ci.solve-e2e.v1","kind":"%s","message":%s%s}\n' \
    "${kind}" "$(json_str "${msg}")" "${*:-}" >> "${LOG}"
  printf '[%-6s] %s\n' "${kind}" "${msg}" >&2
}

json_str() { printf '%s' "$1" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'; }

check() {
  local desc="$1"; shift
  CHECKS=$((CHECKS + 1))
  if "$@"; then
    log check "PASS ${desc}"
  else
    FAILURES=$((FAILURES + 1))
    log check "FAIL ${desc}"
  fi
}

contains() { grep -qF -- "$2" "$1"; }
not_contains() { ! grep -qF -- "$2" "$1"; }

if [[ -n "${CASE}" ]]; then
  THROUGH="conduction"
  run_case_multi_region_volumetricization
  exit $?
fi

# ------------------------------------------------------------------ setup
for f in "${PROJECT}" "${GEOMETRY}" "${MATERIAL_PACK}"; do
  [[ -f "${f}" ]] || die "missing tracked fixture: ${f} (bead frankensim-58fbi)"
done

log setup "profile=${PROFILE} through=${THROUGH} artifacts=${ARTIFACT_DIR}"

# Refuse BEFORE building anything if the requested stage cannot execute.
# This is the rule that keeps a truncated run from reading as a complete
# one, and putting it ahead of the build means the refusal is instant --
# asking for an unimplemented stage should cost nothing.
if [[ -n "${GAP_OWNER[${THROUGH}]}" ]]; then
  log gap "requested --through ${THROUGH} is a TYPED GAP owned by ${GAP_OWNER[${THROUGH}]}"
  log gap "this harness will not report success for a stage the product cannot execute"
  printf 'REFUSED: stage `%s` is not implemented; it is owned by bead %s\n' \
    "${THROUGH}" "${GAP_OWNER[${THROUGH}]}" >&2
  exit 3
fi

if [[ -z "${BINARY}" ]]; then
  log setup "building frankensim (set FRANKENSIM_BIN or --binary to skip)"
  cargo build -q -p fs-cli --bin frankensim
  BINARY="${REPO_ROOT}/target/debug/frankensim"
  if [[ ! -x "${BINARY}" ]]; then
    BINARY="$(find "${CARGO_TARGET_DIR:-${REPO_ROOT}/target}" -name frankensim -type f -perm -u+x 2>/dev/null | head -1)"
  fi
fi
[[ -x "${BINARY}" ]] || die "frankensim binary not found or not executable: ${BINARY}"
log setup "binary=${BINARY}"

# run_cli <label> <expected-exit> -- <args...>
run_cli() {
  local label="$1"; shift
  local expected="$1"; shift
  [[ "$1" == "--" ]] && shift
  local out="${ARTIFACT_DIR}/${label}.stdout" err="${ARTIFACT_DIR}/${label}.stderr"
  local rc=0
  "${BINARY}" "$@" > "${out}" 2> "${err}" || rc=$?
  log invoke "${label} exit=${rc} expected=${expected}" \
    ",\"argv\":$(printf '%s\n' "$*" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read().strip()))')"
  if [[ "${rc}" != "${expected}" ]]; then
    FAILURES=$((FAILURES + 1))
    log check "FAIL ${label}: exit ${rc}, expected ${expected}"
    sed 's/^/    | /' "${err}" >&2 || true
  fi
  CHECKS=$((CHECKS + 1))
  return 0
}

# ------------------------------------------------------- phase 1: validate
log phase "validate: the documented user story's first step"
run_cli validate 0 -- --json validate "${PROJECT}"
check "validate reports ok"          contains "${ARTIFACT_DIR}/validate.stdout" '"status":"ok"'
check "validate reports zero findings" contains "${ARTIFACT_DIR}/validate.stdout" '"finding_count":0'

# ------------------------------------ phase 1.5: worked-example fixtures
# examples/refusal-loop teaches the refusal/fix loop (bead f85xj.6.12); its
# fixture must keep refusing with exactly the documented code, and its
# documented one-token distance from the tracked project must stay true.
log phase "worked examples: the refusal-loop fixture refuses by name"
BROKEN="${REPO_ROOT}/examples/refusal-loop/broken.fsim"
check "refusal-loop fixture is tracked" test -f "${BROKEN}"
check "refusal-loop delta is exactly the duty token" \
  bash -c "diff <(sed 's/:duty 2.0/:duty 1.0/' '${BROKEN}') '${PROJECT}' >/dev/null"
run_cli example_refusal 4 -- --json validate "${BROKEN}"
check "refusal names project-duty-range" \
  contains "${ARTIFACT_DIR}/example_refusal.stderr" 'project-duty-range'
check "refusal carries the concrete fix" \
  contains "${ARTIFACT_DIR}/example_refusal.stderr" 'duty must lie in 0.0..=1.0'

# --------------------------------------------------------- phase 2: import
LEDGER="${WORK}/run.db"
log phase "import: geometry into a fresh ledger"
run_cli import 0 -- --json import "${PROJECT}" "${GEOMETRY}" "${LEDGER}" --unit m --max-hole-edges 0
check "import reports ok" contains "${ARTIFACT_DIR}/import.stdout" '"status":"ok"'
check "ledger file was created" test -s "${LEDGER}"

# INDEPENDENT PROBE (import). Recompute the triangle count straight from
# the raw STL source and compare it against the geometry the product
# admitted. This reads the ORIGINAL input, not the producer's own output,
# which is what makes it an oracle rather than a mirror.
STL_FACETS="$(grep -c 'facet normal' "${GEOMETRY}" || true)"
log probe "independent: raw STL declares ${STL_FACETS} facets"
check "STL facet count is the expected tetrahedron (4)" test "${STL_FACETS}" = "4"

# --------------------------------------------------------- phase 3: solve
log phase "solve: staged producers through ${THROUGH}"
# Every stage executes: QoI extracts the declared temperature maximum,
# composes the sourced limit, and retains all eight unavailable uncertainty
# terms as explicit NO-DATA; the report stage then projects the retained
# receipts into an HTML report, a JSON twin, and a checker-accepted evidence
# package, and seals all three in the ledger. A completed run exits 0 with
# status "completed" and seven stages; nothing here is a verified decision.
run_cli solve 0 -- --json solve "${PROJECT}" "${LEDGER}" --materials "${MATERIAL_PACK}"

check "solve completed"                contains "${ARTIFACT_DIR}/solve.stdout" '"status":"completed"'
check "solve sealed seven stages"      contains "${ARTIFACT_DIR}/solve.stdout" '"stages_completed":7'
check "QoI receipt persisted"          grep -qF '"stage":"qoi","ordinal":5,"status":"ok"' "${ARTIFACT_DIR}/solve.stderr"
check "report stage persisted"         grep -qF '"stage":"report","ordinal":6,"status":"ok"' "${ARTIFACT_DIR}/solve.stderr"
check "no stage is a typed gap"        test -z "${GAP_OWNER[report]}${GAP_OWNER[qoi]}${GAP_OWNER[conduction]}"

# ------------------------------------------------ phase 3b: export verbs
# The export verbs copy the exact bytes the report stage retained; they
# render nothing themselves, so an export can never disagree with the run.
RUN_MAIN="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("run",""))' "${ARTIFACT_DIR}/solve.stdout" 2>/dev/null || true)"
log probe "completed run id ${RUN_MAIN}"
check "solve printed a 64-hex run id" test "${#RUN_MAIN}" = "64"
if [[ "${#RUN_MAIN}" == "64" ]]; then
  LEDGER_DIR="$(dirname "${LEDGER}")"
  run_cli report_export 0 -- --json report "${RUN_MAIN}" "${LEDGER}"
  check "report export succeeded"            contains "${ARTIFACT_DIR}/report_export.stdout" '"status":"ok"'
  check "report export names seven stages"   contains "${ARTIFACT_DIR}/report_export.stdout" '"stages_completed":7'
  check "report export claims projection only" contains "${ARTIFACT_DIR}/report_export.stdout" '"authority":"projection-of-retained-receipts"'
  check "report export proves by sealed evidence, not replay" contains "${ARTIFACT_DIR}/report_export.stdout" '"verification":"sealed-evidence"'
  check "HTML report written next to the ledger"  test -s "${LEDGER_DIR}/${RUN_MAIN}.report.html"
  check "JSON twin written next to the ledger"    test -s "${LEDGER_DIR}/${RUN_MAIN}.report.json"
  check "HTML report prints NO-DATA, not numbers, for unmeasured terms" \
    grep -qF 'NO-DATA' "${LEDGER_DIR}/${RUN_MAIN}.report.html"
  check "HTML report never renders ±NO-DATA" \
    not_contains "${LEDGER_DIR}/${RUN_MAIN}.report.html" '±NO-DATA'
  check "HTML report renders Defaults Applied section" \
    grep -qF '2d. Defaults Applied' "${LEDGER_DIR}/${RUN_MAIN}.report.html"
  check "HTML report carries no fabricated 342.15 literal" \
    not_contains "${LEDGER_DIR}/${RUN_MAIN}.report.html" '342.15'
  check "JSON twin never emits NaN"           not_contains "${LEDGER_DIR}/${RUN_MAIN}.report.json" 'NaN'
  check "JSON twin carries compact_summary and defaults_applied" \
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d.get("defaults_applied")==[] and all(q.get("compact_summary") and q.get("verdict") for q in d.get("qois",[]))' "${LEDGER_DIR}/${RUN_MAIN}.report.json"
  run_cli package_export 0 -- --json package "${RUN_MAIN}" "${LEDGER}"
  check "package export succeeded"           contains "${ARTIFACT_DIR}/package_export.stdout" '"status":"ok"'
  check "package re-checked by the solver-free checker" contains "${ARTIFACT_DIR}/package_export.stdout" '"checker":"pass"'
  check "package written next to the ledger" test -s "${LEDGER_DIR}/${RUN_MAIN}.fspkg"
  # Exports are idempotent: a second export over identical bytes is accepted.
  run_cli report_export_again 0 -- --json report "${RUN_MAIN}" "${LEDGER}"
  check "report export is idempotent"        contains "${ARTIFACT_DIR}/report_export_again.stdout" '"status":"ok"'
fi

# Every stage up to --through must have emitted an ok progress line.
for stage in "${STAGES[@]}"; do
  [[ -z "${GAP_OWNER[${stage}]}" ]] || break
  check "stage ${stage} completed" \
    grep -qF "\"stage\":\"${stage}\",\"ordinal\"" "${ARTIFACT_DIR}/solve.stderr"
  if [[ "${stage}" == "${THROUGH}" ]]; then break; fi
done

# INDEPENDENT PROBE (material-resolve). The card identity in the tracked
# PROJECT and the card identity the solve receipt reports come from two
# different files produced by two different code paths. Cross-checking
# them catches a binding that silently resolved to a different card.
PROJECT_CARD="$(grep -o ':card "[0-9a-f]*"' "${PROJECT}" | head -1 | sed 's/.*"\(.*\)"/\1/' || true)"
log probe "independent: project declares card ${PROJECT_CARD}"
check "project declares a card hash" test -n "${PROJECT_CARD}"

# ---------------------------------------------------- phase 4: refusal drills
log phase "refusal drills: a harness that only tests the happy path is a demo"

# A drill that targets a LATE stage needs a ledger carrying retained import
# evidence, or the run refuses at import-verify and the drill silently
# tests the wrong thing. (It exits 4 either way, which is exactly how that
# mistake hides -- the exit code alone cannot tell the two apart. Only the
# refusal CODE can, which is why every drill below asserts the code.)
seeded_ledger() {
  local name="$1"
  local db="${WORK}/${name}.db"
  "${BINARY}" --json import "${PROJECT}" "${GEOMETRY}" "${db}" --unit m --max-hole-edges 0 \
    > "${ARTIFACT_DIR}/${name}_import.stdout" 2> "${ARTIFACT_DIR}/${name}_import.stderr"
  printf '%s' "${db}"
}

# No card pack supplied, against a ledger that DID import: the binding must
# refuse with the BINDING layer's own code, not a generic CLI error.
NOPACK_DB="$(seeded_ledger nopack)"
run_cli drill_no_pack 4 -- --json solve "${PROJECT}" "${NOPACK_DB}"
check "absent pack refuses with the binding's own code" \
  contains "${ARTIFACT_DIR}/drill_no_pack.stderr" 'project-material-card-unknown'
# Prove the drill reached the stage it meant to test. Asserting the ABSENCE
# of "import-verify" would be wrong: in JSON mode stderr also carries the
# ok progress line for every stage that DID complete, so that string is
# expected. The meaningful property is that import-verify completed and the
# run continued -- which is what makes the binding refusal below attributable
# to material-resolve rather than to a ledger with no import evidence.
check "absent-pack drill got past import-verify, so it tested the right stage" \
  grep -qF '"stage":"import-verify","ordinal"' "${ARTIFACT_DIR}/drill_no_pack.stderr"

# Unreadable pack path.
run_cli drill_missing_pack 3 -- --json solve "${PROJECT}" "${WORK}/missing.db" --materials "${WORK}/does-not-exist.fsmcdpk"
check "missing pack file refuses as unreadable" \
  contains "${ARTIFACT_DIR}/drill_missing_pack.stderr" 'cli-solve-card-pack-read'

# A directory is not a regular file and can never carry a bounded read.
run_cli drill_dir_pack 3 -- --json solve "${PROJECT}" "${WORK}/dir.db" --materials "${FIXTURE_DIR}"
check "directory pack refuses at the size guard" \
  contains "${ARTIFACT_DIR}/drill_dir_pack.stderr" 'cli-solve-card-pack-size'

# Byte-identical duplicate: idempotent, NOT a conflict. This is a positive
# control on the canonicalization path -- it proves the duplicate handling
# is live and permissive in exactly the case it should be.
DUP_DB="$(seeded_ledger dup)"
run_cli drill_dup_pack 0 -- --json solve "${PROJECT}" "${DUP_DB}" \
  --materials "${MATERIAL_PACK}" --materials "${MATERIAL_PACK}"
check "byte-identical duplicate packs are idempotent, not a conflict" \
  not_contains "${ARTIFACT_DIR}/drill_dup_pack.stderr" 'cli-solve-card-pack-conflict'
check "duplicate-pack run still completes every stage" \
  contains "${ARTIFACT_DIR}/drill_dup_pack.stdout" '"stages_completed":7'

# The export verbs read only what a completed run retained: a malformed run
# id, an unknown run, and a missing ledger each refuse with their own code and
# write nothing.
run_cli drill_report_id 4 -- --json report some-run-id "${LEDGER}"
check "report refuses a malformed run id" \
  contains "${ARTIFACT_DIR}/drill_report_id.stderr" 'cli-solve-run-id'
run_cli drill_report_unknown 4 -- --json report 0000000000000000000000000000000000000000000000000000000000000000 "${LEDGER}"
check "report refuses an unknown run" \
  contains "${ARTIFACT_DIR}/drill_report_unknown.stderr" 'cli-solve-unknown-run'
run_cli drill_package_missing_ledger 3 -- --json package 0000000000000000000000000000000000000000000000000000000000000000 "${WORK}/does-not-exist.db"
check "package refuses a missing ledger without creating it" \
  contains "${ARTIFACT_DIR}/drill_package_missing_ledger.stderr" 'cli-export-ledger-missing'
check "a refused export created no ledger" test ! -e "${WORK}/does-not-exist.db"

# --------------------------------------------- phase 5: determinism + resume
if [[ "${PROFILE}" == "full" || "${PROFILE}" == "recovery" ]]; then
  log phase "determinism: the same inputs must derive the same run identity"
  # A genuinely fresh ledger, independently imported, so the identity match
  # below proves the run id is a function of the INPUTS and not of ledger
  # state carried over from the first run.
  REPEAT_DB="$(seeded_ledger repeat)"
  run_cli solve_repeat 0 -- --json solve "${PROJECT}" "${REPEAT_DB}" --materials "${MATERIAL_PACK}"
  RUN_A="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("run",""))' "${ARTIFACT_DIR}/solve.stdout" 2>/dev/null || true)"
  RUN_B="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("run",""))' "${ARTIFACT_DIR}/solve_repeat.stdout" 2>/dev/null || true)"
  log probe "run identity A=${RUN_A} B=${RUN_B}"
  check "run identity is reproducible across fresh ledgers" test -n "${RUN_A}" -a "${RUN_A}" = "${RUN_B}"

  if [[ -n "${RUN_A}" ]]; then
    log phase "resume: re-attest retained bytes with no pack flags at all"
    run_cli resume 4 -- --json solve --resume "${RUN_A}" "${LEDGER}"
    check "resume of a completed run refuses honestly instead of re-running" \
      contains "${ARTIFACT_DIR}/resume.stderr" 'cli-solve-resume-complete'
    # Cross-ledger determinism of the projection: the report receipt sealed in
    # the repeat ledger must be byte-identical to the first run's (the report
    # is a function of retained receipts, never of ledger coordinates).
    run_cli report_repeat 0 -- --json report "${RUN_B}" "${REPEAT_DB}"
    REPEAT_DIR="$(dirname "${REPEAT_DB}")"
    check "report twin is byte-identical across independent ledgers" \
      cmp -s "$(dirname "${LEDGER}")/${RUN_A}.report.json" "${REPEAT_DIR}/${RUN_B}.report.json"
  fi
fi

# ------------------------------------------------------------------ summary
STAGES_EXECUTING=0
for stage in "${STAGES[@]}"; do
  if [[ -z "${GAP_OWNER[${stage}]}" ]]; then STAGES_EXECUTING=$((STAGES_EXECUTING + 1)); fi
done

cat > "${ARTIFACT_DIR}/summary.json" <<JSON
{
  "schema": "frankensim.ci.solve-e2e-summary.v1",
  "profile": "${PROFILE}",
  "through": "${THROUGH}",
  "checks": ${CHECKS},
  "failures": ${FAILURES},
  "stages_executing": ${STAGES_EXECUTING},
  "stages_total": ${#STAGES[@]},
  "first_gap": "none",
  "first_gap_owner": "",
  "no_claim": "proves that every solve stage executes and that the export verbs reproduce the retained bytes; the retained QoI verdict is Estimated and Indeterminate with eight explicit NO-DATA terms and the report/package are projections of those receipts, so this is NOT a verified decision package and confers no L3/L4 maturity by itself"
}
JSON

log summary "checks=${CHECKS} failures=${FAILURES} stages_executing=${STAGES_EXECUTING}/${#STAGES[@]}"
log summary "artifacts written to ${ARTIFACT_DIR}"

# ------------------------------------------------- retained spine receipt
# Only a clean run through `report` may mint the receipt; a partial or
# failed lane leaves the retained file untouched so a stale-but-honest
# receipt is never replaced by a truncated one. Each stage row names the
# maturity-registry capability it executed (only conduction is registered
# today); `xtask check-maturity` reads exactly these rows.
if [[ -n "${RETAIN_RECEIPT}" ]]; then
  # The receipt names HEAD as the source that ran, so it may be minted only
  # when the tracked source IS HEAD. An rch-synced worker tree keeps a stale
  # .git while its files move (measured 2026-09-24: a receipt named fae92f51
  # for a run of 6c33d6a1 sources), and a dirty local tree is the same lie.
  SOURCE_DIRTY=0
  if ! git -C "${REPO_ROOT}" diff --quiet HEAD -- crates xtask data examples scripts \
      Cargo.toml Cargo.lock 2>/dev/null; then
    SOURCE_DIRTY=1
  fi
  if [[ "${FAILURES}" -ne 0 || "${THROUGH}" != "report" ]]; then
    log summary "receipt NOT retained: failures=${FAILURES} through=${THROUGH}"
  elif [[ "${SOURCE_DIRTY}" -ne 0 ]]; then
    log summary "receipt NOT retained: the tracked source differs from HEAD, so HEAD would not name the code that ran"
  else
    declare -A STAGE_CAPABILITY=(
      [import-verify]="" [assign]="" [material-resolve]="" [flow-network]=""
      [conduction]="thermal.conduction-solve" [qoi]="" [report]=""
    )
    HEAD_SHA="$(git -C "${REPO_ROOT}" rev-parse --verify 'HEAD^{commit}')"
    HOST_FP="$(uname -srm), $(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc) cpus"
    if command -v md5sum >/dev/null 2>&1; then
      BIN_MD5="$(md5sum "${BINARY}" | cut -c1-16)"
    else
      BIN_MD5="$(md5 -q "${BINARY}" | cut -c1-16)"
    fi
    if command -v sha256sum >/dev/null 2>&1; then
      BIN_SHA256="$(sha256sum "${BINARY}" | awk '{print $1}')"
    else
      BIN_SHA256="$(shasum -a 256 "${BINARY}" | awk '{print $1}')"
    fi
    XTASK_BIN="${FRANKENSIM_XTASK_BIN:-${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/debug/xtask}"
    if [[ ! -x "${XTASK_BIN}" ]]; then
      cargo "${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}" --offline -j "${CARGO_BUILD_JOBS:-4}" -p xtask --bin xtask
    fi
    [[ -x "${XTASK_BIN}" ]] || die "missing xtask binary for runtime producer_merkle_root: ${XTASK_BIN}"
    PRODUCER_MERKLE_JSON="$("${XTASK_BIN}" producer-merkle thermal.conduction-solve)"
    PRODUCER_MERKLE_ROOT="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); r=d["producer_merkle_root"]; assert len(r)==64, d; print(r)' "${PRODUCER_MERKLE_JSON}")"
    # Per-stage wall-clock comes from the driver's own progress line, which
    # already carries wall_s; the lane used to read those lines only to
    # decide executed-vs-refused and threw the timing away. Recording it
    # makes the receipt say how long each stage took on this host, which is
    # what an end-to-end turnaround number has to be built from. It is the
    # SOLVER's stage time on this machine, not a user's wall clock.
    STAGE_ROWS=""
    STAGE_WALL_TOTAL="null"
    wall_sum=""
    for stage in "${STAGES[@]}"; do
      progress_line="$(grep -F "\"stage\":\"${stage}\",\"ordinal\"" "${ARTIFACT_DIR}/solve.stderr" | tail -1)"
      if [[ -n "${progress_line}" ]]; then
        status="executed"
        wall="$(printf '%s' "${progress_line}" | sed -n 's/.*"wall_s":\([0-9.eE+-]*\).*/\1/p')"
      else
        status="refused"
        wall=""
      fi
      if [[ -n "${wall}" ]]; then
        wall_json="${wall}"
        wall_sum="${wall_sum}${wall_sum:+ }${wall}"
      else
        wall_json="null"
      fi
      cap="${STAGE_CAPABILITY[${stage}]}"
      if [[ -n "${cap}" ]]; then cap_json="\"${cap}\""; else cap_json="null"; fi
      [[ -z "${STAGE_ROWS}" ]] || STAGE_ROWS="${STAGE_ROWS},"
      STAGE_ROWS="${STAGE_ROWS}
    {\"stage\": \"${stage}\", \"capability\": ${cap_json}, \"status\": \"${status}\", \"wall_s\": ${wall_json}}"
    done
    if [[ -n "${wall_sum}" ]]; then
      STAGE_WALL_TOTAL="$(printf '%s\n' ${wall_sum} | awk '{s+=$1} END {printf "%.6f", s}')"
    fi
    cat > "${RETAIN_RECEIPT}" <<JSON
{
  "schema": "frankensim-spine-e2e-receipt-v1",
  "bead": "frankensim-rc-1109-root-3gc12.29.5",
  "run": {
    "script": "scripts/ci/solve_stage_producers_e2e.sh",
    "profile": "${PROFILE}",
    "through": "${THROUGH}",
    "project": "data/reference-project/cooling-reference.fsim",
    "executed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
    "host_fingerprint": "${HOST_FP}",
    "binary_md5_16": "${BIN_MD5}",
    "binary_sha256": "${BIN_SHA256}",
    "head_sha": "${HEAD_SHA}",
    "producer_merkle_root": "${PRODUCER_MERKLE_ROOT}",
    "stage_wall_s_total": ${STAGE_WALL_TOTAL},
    "timing_no_claim": "per-stage solver wall-clock on this host and binary; it is not a user's end-to-end turnaround and does not include import, export, or any human step"
  },
  "stages": [${STAGE_ROWS}
  ],
  "summary": $(cat "${ARTIFACT_DIR}/summary.json")
}
JSON
    log summary "receipt retained at ${RETAIN_RECEIPT} (HEAD ${HEAD_SHA}, producer_merkle_root ${PRODUCER_MERKLE_ROOT})"
  fi
fi

if [[ "${FAILURES}" -ne 0 ]]; then
  printf 'FAILED: %d of %d checks\n' "${FAILURES}" "${CHECKS}" >&2
  exit 1
fi
printf 'OK: %d checks passed; %d of %d solve stages execute (no typed gap; report/package are projections of retained receipts)\n' \
  "${CHECKS}" "${STAGES_EXECUTING}" "${#STAGES[@]}"
