#!/usr/bin/env bash
# End-to-end verification lane for E12 Design-Build-Measure-Update Loop
# (beads frankensim-extreal-program-f85xj.12.3, .12.6, and .12.8):
#   1. As-built field extraction, areal roughness, CMY dry-contact & bondline
#      interface-resistance maps, staged CT no-claim (`fs-asbuilt --test field`),
#      and scan-to-solve 3-D FE binding (`fs-diffreal-e2e --test as_built_chain`).
#   2. Identifiability-gated joint parameter/state/model-discrepancy inference
#      (`fs-assimilate::joint_inference`): separable twin recovery + admission,
#      collinear confounding refusal, error-absorption refusal, and held-out
#      leakage refusal.
#   3. Segmented multi-lot / multi-regime anytime-valid drift monitoring
#      (`fs-eproc::lot_drift`): residual PIT + input PIT + coverage decay,
#      anti-masking lot isolation, bit-exact pause/resume, clock disorder,
#      sensor fault, and explicit reset audit receipts.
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

# 1. fs-asbuilt field extraction (38/38) + scan-to-solve 3-D FE binding.
ASBUILT_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-asbuilt --test field)"
printf '%s\n' "$ASBUILT_OUT"
printf '%s\n' "$ASBUILT_OUT" | grep -q "38 passed; 0 failed"

BIND_OUT="$(run_with_timeout 600 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-diffreal-e2e --test as_built_chain -- e2e_roughness_and_bondline_resistance_maps_feed_mapped_conduction_solve_and_budget)"
printf '%s\n' "$BIND_OUT"
printf '%s\n' "$BIND_OUT" | grep -q "1 passed; 0 failed"

# 2. fs-assimilate identifiability-gated joint inference (3/3 must pass).
ASSIM_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-assimilate --lib -- joint_inference)"
printf '%s\n' "$ASSIM_OUT"
printf '%s\n' "$ASSIM_OUT" | grep -q "3 passed; 0 failed"

# 3. fs-eproc multi-lot/regime anytime-valid drift monitoring (3/3 must pass).
EPROC_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-eproc --lib -- lot_drift)"
printf '%s\n' "$EPROC_OUT"
printf '%s\n' "$EPROC_OUT" | grep -q "3 passed; 0 failed"

# 4. Repository policy gates.
if [ ! -x "$ROOT/target/debug/xtask" ]; then
    run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.dev.debug=0 -p xtask
fi
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-no-promotion
run_with_timeout 120 "$ROOT/target/debug/xtask" check-enumeration
run_with_timeout 120 "$ROOT/target/debug/xtask" check-doctrine-guards

printf '{"schema":"frankensim.e2e.design-measure-update.v1","status":"pass","checks":["fs_asbuilt_field_38of38","fs_diffreal_e2e_roughness_bondline_conduction_binding","fs_assimilate_joint_inference_3of3","fs_eproc_lot_drift_3of3","xtask_check_layers","xtask_check_no_promotion","xtask_check_enumeration","xtask_check_doctrine_guards"]}\n'
