#!/usr/bin/env bash
# End-to-end verification lane for Level-D Blind Held-Out & Partition Taint
# Protocol (beads frankensim-extreal-program-f85xj.4.9 and .7.1):
#   1. Full typestate Level-D blind lifecycle (`fs-vvreg::blind_protocol`):
#      seal -> cheating calibration/payload-read refusals logged -> late cutoff
#      refusal -> exact-cutoff prediction commitment -> machine-minted/unsigned
#      unlock refusals -> authorized one-way unseal -> envelope + empirical
#      coverage grading -> permanently spent refusal + permutation invariance.
#   2. Purpose-typed partition ledger, transitive calibration taint refusal,
#      blind-release receipt verification, and persisted history replay
#      (`fs-vvreg --test partition`).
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

# 1. Level-D blind protocol unit tests (2/2 must pass).
BLIND_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-vvreg --lib -- blind_protocol)"
printf '%s\n' "$BLIND_OUT"
printf '%s\n' "$BLIND_OUT" | grep -q "2 passed; 0 failed"

# 2. Partition ledger & transitive taint integration suite (`tests/partition.rs`).
PART_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.test.debug=0 -p fs-vvreg --test partition)"
printf '%s\n' "$PART_OUT"
printf '%s\n' "$PART_OUT" | grep -q "0 failed"

# 3. Repository policy gates.
if [ ! -x "$ROOT/target/debug/xtask" ]; then
    run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" --config profile.dev.debug=0 -p xtask
fi
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-no-promotion
run_with_timeout 120 "$ROOT/target/debug/xtask" check-enumeration
run_with_timeout 120 "$ROOT/target/debug/xtask" check-doctrine-guards

printf '{"schema":"frankensim.e2e.extreal-blind-partition.v1","status":"pass","checks":["fs_vvreg_blind_protocol_2of2","fs_vvreg_partition_suite","xtask_check_layers","xtask_check_no_promotion","xtask_check_enumeration","xtask_check_doctrine_guards"]}\n'
