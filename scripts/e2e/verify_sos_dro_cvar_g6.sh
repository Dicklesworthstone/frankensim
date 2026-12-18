#!/usr/bin/env bash
# End-to-end verification for Artifact G6 (beads frankensim-rc-1109-root-3gc12.28.33
# and frankensim-rc-1109-root-3gc12.28.39):
#   1. Layer-L4 `fs-sos::barrier` Putinar Positivstellensatz SOS certification
#      with Alefeld-Mayer interval Cholesky over ALL 6 Gram blocks (3 remainders
#      + 3 Putinar multipliers) and negative controls rejecting (a) non-SOS
#      Putinar multiplier, (b) non-PSD remainder Gram, (c) naive z^T Q z barrier.
#   2. Layer-L3 `fs-system::sos_barrier` zero-allocation runtime evaluator tested
#      in BOTH debug and `--release` modes (strictly asserting <= 30 ns/eval in
#      release across all 4 flagship safety barriers!).
#   3. `xtask check-layers` proving zero `L3 -> L4` dependency edge (`fs-system`
#      does NOT depend on `fs-sos`).
#   4. Cross-layer L6 `fs-cli::sos_barrier_roundtrip` certifying all 4 flagship
#      envelopes offline in L4 `fs-sos` and matching L3 `FLAGSHIP_BARRIERS`.
#   5. Layer-L6 `fs-cli::study_assembly::dro_cvar` wiring L4 `fs-uq::tail_risk`,
#      `fs-dfo::dro`, `fs-robust`, and `fs-eproc` (Esfahani-Kuhn duality < 1e-9,
#      Rockafellar-Uryasev CVaR coherence, Bayesian eps=0 reconciliation, Ville
#      shift alarm, weakest-color propagation).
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

# 1. Layer-L4 Putinar SOS barrier certification & planted negative controls.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-sos --lib barrier -- --nocapture

# 2. Layer-L3 zero-alloc runtime evaluator (debug + -O3 release <= 30 ns gate!).
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --lib sos_barrier -- --nocapture
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline --release --config 'profile.release.lto="off"' --config 'profile.release.codegen-units=8' -j "$CARGO_BUILD_JOBS" -p fs-system --bin sos_barrier_bench
run_with_timeout 60 "$ROOT/target/release/sos_barrier_bench"

# 3. Verify zero L3 -> L4 dependency edge.
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers

# 4. Cross-layer L6 test certifying all 4 flagship envelopes in L4 fs-sos against L3 fs-system.
ROUNDTRIP_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test sos_barrier_roundtrip -- --nocapture)"
printf '%s\n' "$ROUNDTRIP_OUT"

# 5. Layer-L6 study::assembly posterior-centered Wasserstein DRO + CVaR tests (fail on 0 matched tests!).
DRO_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib study::assembly::dro_cvar -- --nocapture)"
printf '%s\n' "$DRO_OUT"
printf '%s\n' "$DRO_OUT" | grep -q "2 passed; 0 failed"

printf '%s\n' '{"schema":"frankensim.e2e.verify-sos-dro-cvar-g6.v1","status":"pass","checks":["fs-sos_putinar_barrier_and_negatives","fs-system_sos_barrier_debug","fs-system_sos_barrier_release_under_30ns","xtask_check_layers_zero_l3_to_l4","fs-cli_sos_barrier_4_flagship_roundtrip","fs-cli_study_assembly_dro_cvar"]}'
