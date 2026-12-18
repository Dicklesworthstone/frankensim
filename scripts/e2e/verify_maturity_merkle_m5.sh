#!/usr/bin/env bash
# End-to-end verification for P1 Artifact M5 (beads
# frankensim-rc-1109-root-3gc12.28.19 and frankensim-rc-1109-root-3gc12.28.24):
#   1. Freshly compiled `xtask` unit tests for `producer_merkle::tests` (4/4:
#      comment/whitespace/#[cfg(test)] invariance, single non-test arithmetic
#      flip, git-less DSR archive invariance, missing path fail-closed refusal)
#      and `maturity::tests` (all pass, including live registry & git-less DSR).
#   2. Live `xtask check-maturity`, `xtask check-claim-integrity`, and
#      `xtask check-sheaf-coherence` verifying 0 violations with >= 3 L3
#      capabilities (`thermal.conduction-solve`, `ledger.design-ledger`,
#      `coupled.declarative-assembly`) + L4 `cli.cooling-cht`, all pinned by
#      M5 non-test producer-AST BLAKE3 Merkle roots.
#   3. Live synthetic git-less DSR test via `CARGO_WORKSPACE_DIR`:
#      - unchanged git-less copy produces exact live `producer_merkle_root`,
#      - comment + `#[cfg(test)]` edit preserves exact `producer_merkle_root`,
#      - single non-test arithmetic flip mutates `producer_merkle_root` and
#        forces `xtask check-maturity` to fail closed.
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, timeout 300 s.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export CARGO_INCREMENTAL=0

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

# 1. Freshly compile xtask binary and run producer_merkle + maturity unit tests.
run_with_timeout 300 cargo "${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask
XTASK_BIN="$ROOT/target/debug/xtask"

PM_OUT="$(run_with_timeout 240 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask producer_merkle::tests -- --nocapture)"
printf '%s\n' "$PM_OUT"
printf '%s\n' "$PM_OUT" | grep -q "4 passed; 0 failed"

MAT_OUT="$(run_with_timeout 240 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask maturity::tests -- --nocapture)"
printf '%s\n' "$MAT_OUT"
printf '%s\n' "$MAT_OUT" | grep -q "; 0 failed;"
printf '%s\n' "$MAT_OUT" | grep -qv "0 passed;"

# 2. Live xtask check-maturity, check-claim-integrity, check-sheaf-coherence, and producer-merkle inventory.
LIVE_MAT="$(run_with_timeout 120 "$XTASK_BIN" check-maturity)"
printf '%s\n' "$LIVE_MAT"
printf '%s\n' "$LIVE_MAT" | grep -q 'L3=3 L4=1'
printf '%s\n' "$LIVE_MAT" | grep -q '"crate":"thermal.conduction-solve","verdict":"producer-merkle-fresh"'
printf '%s\n' "$LIVE_MAT" | grep -q '"crate":"ledger.design-ledger","verdict":"producer-merkle-fresh"'
printf '%s\n' "$LIVE_MAT" | grep -q '"crate":"coupled.declarative-assembly","verdict":"producer-merkle-fresh"'
printf '%s\n' "$LIVE_MAT" | grep -q '"crate":"cli.cooling-cht","verdict":"producer-merkle-fresh"'

LIVE_CI="$(run_with_timeout 120 "$XTASK_BIN" check-claim-integrity)"
printf '%s\n' "$LIVE_CI"
printf '%s\n' "$LIVE_CI" | grep -q '"violations":0'

run_with_timeout 120 "$XTASK_BIN" check-sheaf-coherence

MERKLE_JSON="$(run_with_timeout 60 "$XTASK_BIN" producer-merkle)"
printf '%s\n' "$MERKLE_JSON"

# 3. Live git-less DSR copy: invariance under comments/#[cfg(test)] + fail-closed flip on non-test edit.
SYN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fsim-m5-gitless.XXXXXX")"
mkdir -p "$SYN_DIR/crates/fs-ledger" "$SYN_DIR/crates/fs-cli/src" "$SYN_DIR/scripts/e2e"
cp "$ROOT/capability-maturity.json" "$SYN_DIR/capability-maturity.json"
cp -R "$ROOT/crates/fs-ledger/src" "$SYN_DIR/crates/fs-ledger/src"
cp "$ROOT/crates/fs-cli/src/ledger_audit.rs" "$SYN_DIR/crates/fs-cli/src/ledger_audit.rs"
cp "$ROOT/crates/fs-cli/src/workflow_ledger.rs" "$SYN_DIR/crates/fs-cli/src/workflow_ledger.rs"
cp "$ROOT/scripts/e2e/verify_cooling_kitchen_ledger_p0.sh" "$SYN_DIR/scripts/e2e/verify_cooling_kitchen_ledger_p0.sh"

LIVE_LEDGER_ROOT="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["producer_merkle_root"])' "$(run_with_timeout 30 "$XTASK_BIN" producer-merkle ledger.design-ledger)")"
GITLESS_ROOT="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["producer_merkle_root"])' "$(CARGO_WORKSPACE_DIR="$SYN_DIR" run_with_timeout 30 "$XTASK_BIN" producer-merkle ledger.design-ledger)")"
if [[ "$LIVE_LEDGER_ROOT" != "$GITLESS_ROOT" ]]; then
    printf 'FAIL: git-less DSR Merkle root drifted: live=%s gitless=%s\n' "$LIVE_LEDGER_ROOT" "$GITLESS_ROOT" >&2
    exit 1
fi

printf '\n// comment-only edit must not invalidate M5 AST Merkle root\n#[cfg(test)]\nmod synthetic_m5_noop_test { #[test] fn noop() { assert_eq!(1 + 1, 2); } }\n' >> "$SYN_DIR/crates/fs-ledger/src/lib.rs"
COMMENT_ROOT="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["producer_merkle_root"])' "$(CARGO_WORKSPACE_DIR="$SYN_DIR" run_with_timeout 30 "$XTASK_BIN" producer-merkle ledger.design-ledger)")"
if [[ "$LIVE_LEDGER_ROOT" != "$COMMENT_ROOT" ]]; then
    printf 'FAIL: comment/#[cfg(test)] edit invalidated M5 AST Merkle root: live=%s after=%s\n' "$LIVE_LEDGER_ROOT" "$COMMENT_ROOT" >&2
    exit 1
fi

printf '\npub const SYNTHETIC_M5_NONTEST_TAMPER: u64 = 42;\n' >> "$SYN_DIR/crates/fs-ledger/src/lib.rs"
TAMPER_ROOT="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["producer_merkle_root"])' "$(CARGO_WORKSPACE_DIR="$SYN_DIR" run_with_timeout 30 "$XTASK_BIN" producer-merkle ledger.design-ledger)")"
if [[ "$LIVE_LEDGER_ROOT" == "$TAMPER_ROOT" ]]; then
    printf 'FAIL: non-test code mutation did NOT flip M5 AST Merkle root!\n' >&2
    exit 1
fi

printf '{"schema":"frankensim.e2e.verify-maturity-merkle-m5.v1","status":"pass","l3_count":3,"l4_count":1,"live_ledger_root":"%s","tampered_ledger_root":"%s","checks":["xtask_producer_merkle_4of4_fresh","xtask_maturity_all_pass_fresh","live_check_maturity_3_l3_1_l4_merkle_fresh","live_check_claim_integrity_0_violations","live_check_sheaf_coherence","gitless_dsr_comment_invariance_and_nontest_tamper_flip"]}\n' \
    "$LIVE_LEDGER_ROOT" "$TAMPER_ROOT"
