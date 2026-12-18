#!/usr/bin/env bash
# End-to-end verification for P0 Artifact G10 (beads
# frankensim-rc-1109-root-3gc12.28.31 and frankensim-rc-1109-root-3gc12.28.37):
#   1. Layer-L0 `fs-exec::hindsight` unit tests (`CancelSchedule`,
#      `HindsightTape` replay determinism, `fs-detaudit` `DivergenceLocator`
#      synthetic divergence catch, stratified budget fallback).
#   2. Cross-crate `fs-cli --test hindsight_cancellation_g10` sweeping
#      deterministic cancellation checkpoints across `fs-ledger` WAL atomic
#      commits + format-9 `EvidencePackage` + planted torn-write corruption
#      negative control, `fs-ad::revolve::checkpointed_adjoint_spilling`
#      cancel-and-resume bit-exactness + 1-ULP negative control, `fs-ivl`
#      Krawczyk contraction cancel-and-resume, and live CLI `cooling-cht`,
#      `kitchen-run`, and `frankensim run` replay-audit + refusal atomicity.
#   3. `xtask check-layers` and `xtask check-deps` (0 violations across 169 crates).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, bounded timeouts.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export CARGO_INCREMENTAL=0
CARGO_TEST_SUB="${FRANKENSIM_CARGO_TEST_CMD:-ltest}"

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

# 1. Layer-L0 fs-exec::hindsight unit suite (must run >= 3 tests).
EXEC_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-exec --lib hindsight -- --nocapture)"
printf '%s\n' "$EXEC_OUT"
printf '%s\n' "$EXEC_OUT" | grep -q "3 passed; 0 failed"

# 2. Cross-crate G10 fault-injection integration suite (must run 3 tests).
G10_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test hindsight_cancellation_g10 -- --nocapture)"
printf '%s\n' "$G10_OUT"
printf '%s\n' "$G10_OUT" | grep -q "3 passed; 0 failed"

# 3. Verify layer & dependency hygiene.
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-deps

printf '%s\n' '{"schema":"frankensim.e2e.verify-hindsight-cancellation-g10.v1","status":"pass","checks":["fs-exec_hindsight_unit","fs-ledger_wal_atomic_sweep_zero_torn","fs-ad_revolve_cancel_resume_bit_exact","fs-ivl_krawczyk_and_cli_workflows","xtask_check_layers","xtask_check_deps"]}'
