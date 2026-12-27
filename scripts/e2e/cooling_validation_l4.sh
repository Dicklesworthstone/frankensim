#!/usr/bin/env bash
# End-to-end verification lane for E07 Level-4 Statistical Validation
# (beads frankensim-extreal-program-f85xj.7.1, .7.2, .7.4, .7.5, and .4.9):
#   1. Multi-family model-discrepancy estimation, Fisher/collinearity
#      identifiability confounding demotion, and partition-isolated held-out
#      validation (`fs-evidence::discrepancy_models`).
#   2. Product-level stratified empirical coverage verification with exact
#      Clopper-Pearson & Wilson CIs, calibration-leakage refusal, thin-mass
#      honesty, and anti-masking subgroup demotion (`fs-evidence::coverage`).
#   3. Level-D blind held-out protocol + partition taint enforcement
#      (`scripts/ci/e2e_extreal_blind_partition.sh`).
#   4. Cooling solvers against exact formulas (Level A), and the Level-D
#      driver's custody, commitment, unlock and Hit/HonestWideMiss/OverconfidentMiss
#      scoring on invented numbers. No blind measurement exists yet
#      (`fs-cli::blind_validation`, bead `f85xj.7.5`).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, timeout 300 s.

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

# 1. fs-evidence L4 validation engines (discrepancy_models 3/3 + coverage 3/3).
EV_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-evidence --lib -- discrepancy_models coverage)"
printf '%s\n' "$EV_OUT"
printf '%s\n' "$EV_OUT" | grep -q "6 passed; 0 failed"

# 2. Blind partition + taint enforcement lane.
bash "$ROOT/scripts/ci/e2e_extreal_blind_partition.sh"

# 3. Live preregistered Level-D blind ceremony + durable HELM partition audit
#    store + live srm1453 Krawczyk L2 DecisionCard (`fs-cli --test l4_blind_partition`, 3/3).
L4_CLI_OUT="$(run_with_timeout 600 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-cli --test l4_blind_partition)"
printf '%s\n' "$L4_CLI_OUT"
printf '%s\n' "$L4_CLI_OUT" | grep -q "3 passed; 0 failed"

printf '{"schema":"frankensim.e2e.cooling-validation-l4.v1","status":"pass","checks":["fs_evidence_discrepancy_models_3of3","fs_evidence_coverage_3of3","e2e_extreal_blind_partition","fs_cli_l4_blind_partition_3of3"]}\n'
