#!/usr/bin/env bash
# End-to-end verification lane for E12 Design-Build-Measure-Update Loop
# (beads frankensim-extreal-program-f85xj.12.6 and .12.8):
#   1. Identifiability-gated joint parameter/state/model-discrepancy inference
#      (`fs-assimilate::joint_inference`): separable twin recovery + admission,
#      collinear confounding refusal, error-absorption refusal, and held-out
#      leakage refusal.
#   2. Segmented multi-lot / multi-regime anytime-valid drift monitoring
#      (`fs-eproc::lot_drift`): residual PIT + input PIT + coverage decay,
#      anti-masking lot isolation, bit-exact pause/resume, clock disorder,
#      sensor fault, and explicit reset audit receipts.
#   3. Policy gates (`xtask check-{layers,no-promotion,enumeration,doctrine-guards}`).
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

# 1. fs-assimilate identifiability-gated joint inference (3/3 must pass).
ASSIM_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-assimilate --lib -- joint_inference)"
printf '%s\n' "$ASSIM_OUT"
printf '%s\n' "$ASSIM_OUT" | grep -q "3 passed; 0 failed"

# 2. fs-eproc multi-lot/regime anytime-valid drift monitoring (3/3 must pass).
EPROC_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-eproc --lib -- lot_drift)"
printf '%s\n' "$EPROC_OUT"
printf '%s\n' "$EPROC_OUT" | grep -q "3 passed; 0 failed"

# 3. Repository policy gates.
if [ ! -x "$ROOT/target/debug/xtask" ]; then
    run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.dev.debug=0 -p xtask
fi
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-no-promotion
run_with_timeout 120 "$ROOT/target/debug/xtask" check-enumeration
run_with_timeout 120 "$ROOT/target/debug/xtask" check-doctrine-guards

printf '{"schema":"frankensim.e2e.design-measure-update.v1","status":"pass","checks":["fs_assimilate_joint_inference_3of3","fs_eproc_lot_drift_3of3","xtask_check_layers","xtask_check_no_promotion","xtask_check_enumeration","xtask_check_doctrine_guards"]}\n'
