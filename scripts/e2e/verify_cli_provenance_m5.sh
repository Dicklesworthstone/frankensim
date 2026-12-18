#!/usr/bin/env bash
# End-to-end verification for P0 Artifact M5 / G1 (beads
# frankensim-rc-1109-root-3gc12.28.17 and frankensim-rc-1109-root-3gc12.28.22):
#   1. `xtask check-cli-provenance` (unit tests including planted bypassing verb
#      negative control + live repo audit across ALL 28 physics CLI verbs in
#      crates/fs-cli/src/lib.rs + typestate markers in workflow_ledger.rs).
#   2. `fs-cli` `workflow_ledger::typestate_driver_tests` (typestate pipeline
#      UnverifiedInput -> AdmittedInput -> LedgerCommitted -> WitnessPackaged,
#      refusal atomicity, format-9 fs-checker verification, ArtifactGraphIds,
#      MerkleDagRunIdentity sensitivity, G0 meet-semilattice color composition).
#   3. `fs-cli` `workflow_fsim_lowering::tests` (lossless bidirectional JSON <->
#      .fsim lowering for cooling-cht and kitchen-run parsed by fs-fsim +
#      tamper-digest refusal negative control).
#   4. Live CLI round-trip on newly ledgered physics verb (`moist-air`) with
#      `--ledger`, verifying `frankensim package` (offline fs-checker),
#      `frankensim replay-audit` (clean), and zero-row refusal atomicity.
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, bounded timeouts.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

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

# 1. Build & test xtask check-cli-provenance (including planted bypass negative control).
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask cli_provenance -- --nocapture
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask
run_with_timeout 120 "$ROOT/target/debug/xtask" check-cli-provenance
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers

# 2. Unit tests for typestate LedgeredSolveDriver & lossless JSON<->.fsim lowering.
TYPESTATE_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib workflow_ledger::typestate_driver_tests -- --nocapture)"
printf '%s\n' "$TYPESTATE_OUT"
printf '%s\n' "$TYPESTATE_OUT" | grep -q "2 passed; 0 failed"

LOWERING_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib workflow_fsim_lowering::tests -- --nocapture)"
printf '%s\n' "$LOWERING_OUT"
printf '%s\n' "$LOWERING_OUT" | grep -q "2 passed; 0 failed"

# 3. Build frankensim CLI binary and run live ledger + package + replay-audit E2E on a newly ledgered verb.
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
CLI="$ROOT/target/debug/frankensim"
TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/frankensim-cli-prov-m5-XXXXXX")"
LEDGER_A="$TMPDIR/run_a.db"
LEDGER_B="$TMPDIR/run_b.db"
REFUSED_LEDGER="$TMPDIR/refused.db"

# Live refusal atomicity: invalid moist-air args with --ledger MUST NOT create a ledger file!
set +e
"$CLI" --json moist-air --bad-flag --ledger "$REFUSED_LEDGER" >/dev/null 2>&1
REFUSED_RC=$?
set -e
if [ "$REFUSED_RC" -eq 0 ]; then
    echo "ERROR: invalid moist-air invocation unexpectedly exited 0" >&2
    exit 1
fi
if [ -e "$REFUSED_LEDGER" ]; then
    echo "ERROR: refusal atomicity violated: $REFUSED_LEDGER created on non-zero exit" >&2
    exit 1
fi

# Live moist-air psychrometrics solve into two separate ledgers + package + replay-audit!
OUT_A="$("$CLI" --json moist-air --mode hw --pressure-pa 101325 --dry-k 298.15 --rh 0.5 --ledger "$LEDGER_A")"
OUT_B="$("$CLI" --json moist-air --mode hw --pressure-pa 101325 --dry-k 298.15 --rh 0.5 --ledger "$LEDGER_B")"

RUN_ID="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["ledger"]["run_id"])' "$OUT_A")"
RUN_ID_B="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["ledger"]["run_id"])' "$OUT_B")"
CLAIM_ID="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["ledger"]["artifact_graph"]["claim_id"])' "$OUT_A")"
if [ "$RUN_ID" != "$RUN_ID_B" ]; then
    echo "ERROR: non-deterministic run_id across identical ledgers: $RUN_ID vs $RUN_ID_B" >&2
    exit 1
fi

# Offline package verification (fs_checker::check) and replay-audit across independent ledgers!
PKG_OUT="$("$CLI" --json package "$RUN_ID" "$LEDGER_A")"
REPLAY_OUT="$("$CLI" --json replay-audit "$LEDGER_A" "$LEDGER_B")"
printf '%s\n' "$PKG_OUT" | grep -q '"checker":"pass"'
printf '%s\n' "$REPLAY_OUT" | grep -q '"status":"clean"'
printf '%s\n' "$REPLAY_OUT" | grep -q '"clean":true'

printf '{"schema":"frankensim.e2e.verify-cli-provenance-m5.v1","status":"pass","run_id":"%s","claim_id":"%s","checks":["xtask_cli_provenance_unit","check-cli-provenance","check-layers","workflow_ledger_typestate_driver","workflow_fsim_lowering_bidirectional","live_cli_moist_air_ledger_package_replay_audit_atomicity"]}\n' "$RUN_ID" "$CLAIM_ID"
