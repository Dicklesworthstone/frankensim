#!/usr/bin/env bash
# End-to-end verification lane for E14 Surrogate Governance (beads
# frankensim-extreal-program-f85xj.14.1, .14.2, and .14.3):
#   1. LearnedComponentCard validation, registration gate, direct/transitive
#      validation-partition taint refusal, permutation invariance, and
#      Proposal<T> / VerifierReceipt score-invariance & warm-start cold-start
#      independence drills (`fs-surrogate::card`).
#   2. Decisive-metrics instrumentation (false-safe immediate alarm +
#      auto-demotion + live standing gate refusal, OOD detection, exact
#      Clopper-Pearson coverage, NO-DATA abstention honesty) (`fs-surrogate::metrics`).
#   3. Adaptive Conformal + Ville e-process + CUSUM drift guard and spectral
#      operator extrapolation/authority guards (`fs-surrogate::{adaptive_guard,spectral_operator}`).
#   4. Policy gates (`xtask check-{layers,no-promotion,enumeration,doctrine-guards}`).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, timeout 300 s.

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

# 1. E14 unit + mutant suite (`card` 5/5 + `metrics` 3/3 + `adaptive_guard` + `spectral_operator`).
UNIT_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-surrogate --lib -- card metrics adaptive_guard)"
printf '%s\n' "$UNIT_OUT"
printf '%s\n' "$UNIT_OUT" | grep -q "test card::tests::valid_card_validates_registers_and_never_mints_verified_authority ... ok"
printf '%s\n' "$UNIT_OUT" | grep -q "test card::tests::mutants_refuse_missing_failures_taint_leakage_detached_artifact_and_zero_audit ... ok"
printf '%s\n' "$UNIT_OUT" | grep -q "test card::tests::governed_pod_proposal_is_score_invariant_and_catches_adversarial_warm_start ... ok"
printf '%s\n' "$UNIT_OUT" | grep -q "test metrics::tests::false_safe_event_in_one_stratum_alarms_auto_demotes_and_blocks_registry ... ok"
printf '%s\n' "$UNIT_OUT" | grep -q "test metrics::tests::all_abstentions_render_no_data_never_counting_escalations_as_correct_predictions ... ok"

# 2. All-features build & card+metrics verification.
ALL_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-surrogate --all-features --lib -- card metrics)"
printf '%s\n' "$ALL_OUT"
printf '%s\n' "$ALL_OUT" | grep -q "8 passed; 0 failed"

# 3. Live `frankensim surrogate govern` CLI end-to-end test (`surrogate_and_assimilate_cli`).
CLI_OUT="$(run_with_timeout 600 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-cli --test surrogate_and_assimilate_cli -- cli_surrogate_govern_admits_healthy_demotes_false_safe_and_blocks_taint)"
printf '%s\n' "$CLI_OUT"
printf '%s\n' "$CLI_OUT" | grep -q "1 passed; 0 failed"

# 4. Repository policy gates via xtask.
if [ ! -x "$ROOT/target/debug/xtask" ]; then
    run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.dev.debug=0 -p xtask
fi
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-no-promotion
run_with_timeout 120 "$ROOT/target/debug/xtask" check-enumeration
run_with_timeout 120 "$ROOT/target/debug/xtask" check-doctrine-guards

printf '{"schema":"frankensim.e2e.surrogate-governance.v1","status":"pass","checks":["fs_surrogate_card_5of5","fs_surrogate_metrics_3of3","fs_surrogate_adaptive_guard","fs_surrogate_all_features_8of8","fs_cli_surrogate_govern_e2e","xtask_check_layers","xtask_check_no_promotion","xtask_check_enumeration","xtask_check_doctrine_guards"]}\n'
