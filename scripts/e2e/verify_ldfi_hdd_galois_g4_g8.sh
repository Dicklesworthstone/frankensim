#!/usr/bin/env bash
# End-to-end verification for P1 Artifacts G4 & G8 (beads
# frankensim-rc-1109-root-3gc12.28.32 and frankensim-rc-1109-root-3gc12.28.38):
#   1. G4 LDFI Minimal Failure Cut-Sets (wired to ALREADY-BUILT fs-bisect::ldfi
#      + fs-ledger::explain_why_provenance + fs-ivl intervals): discovers exact
#      2-factor cut-sets missed by single-term FlippingUnknown.
#   2. G4 HDD .fsim Counterexample Shrinker (wired to ALREADY-BUILT fs-bisect::hdd
#      + fs-fsim::sexpr::{parse,print}): shrinks a 20-part failing .fsim scene
#      to <= 4 parts (exact 2-part 1-minimal reproducer) preserving exact failure
#      signature and canonical reparsability.
#   3. G8 Galois-Connection Multi-Fidelity Pruning (wired to ALREADY-BUILT
#      fs-ladder::Ladder/Refine1d + fs-plan::fidelity_campaign + fs-race + fs-uq
#      LinearControlVariate): 500-design sweep achieves >= 3x speedup with
#      0 false prunes; stale/NO-DATA delta disables Rung-0 pruning fail-closed.
#   4. G8 Equivariant Symmetry Quotienting (wired to ALREADY-BUILT fs-symmetry:
#      CyclicGroup, DihedralGroup, symmetrized_solve, PerturbationBound,
#      representation_residual_check): repeating 12-fin array matches full
#      unreduced solve within certified PerturbationBound and refuses asymmetric
#      hotspots cleanly.
#   5. Strict layer & dependency hygiene: xtask check-layers + xtask check-deps.
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, timeout 600 s.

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

# 1. Verify G4 LDFI + HDD unit tests in fs-cli (2/2 must run and pass).
LDFI_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib assembly_run::ldfi_hdd -- --nocapture)"
printf '%s\n' "$LDFI_OUT"
printf '%s\n' "$LDFI_OUT" | grep -q "2 passed; 0 failed"

# 2. Verify G8 Galois Multi-Fidelity Pruning + Equivariant Symmetry Quotienting (3/3 must run and pass).
GALOIS_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib study::assembly::galois_symmetry -- --nocapture)"
printf '%s\n' "$GALOIS_OUT"
printf '%s\n' "$GALOIS_OUT" | grep -q "3 passed; 0 failed"

# 3. Verify xtask check-layers and xtask check-deps stay 100% green after adding fs-bisect/fs-ladder/fs-plan/fs-race/fs-symmetry to fs-cli.
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-deps

# 4. Live CLI smoke test of --ldfi-cutsets on steel316_heated_bar.fsim.
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fs_g4_g8_XXXXXX")"
CLI_OUT="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" run examples/assemblies/steel316_heated_bar.fsim "$TMP_DIR/run.db" --materials examples/system/steel316/stainless-316-nasa.fsmcdpk --ldfi-cutsets)"
printf '%s\n' "$CLI_OUT"
printf '%s\n' "$CLI_OUT" | grep -q "ldfi_cutsets_status=ready_max_k_3"

printf '{"schema":"frankensim.e2e.verify-ldfi-hdd-galois-g4-g8.v1","status":"pass","false_prunes":0,"hdd_min_parts":2,"ldfi_cutset_verified":true,"symmetry_quotient_verified":true,"checks":["fs-cli_ldfi_2factor_cutset","fs-cli_hdd_20part_to_2part_fsim_shrink","fs-cli_galois_500design_3x_zero_false_prune","fs-cli_galois_stale_fail_closed","fs-cli_symmetry_12fin_quotient_and_refusal","xtask_check_layers","xtask_check_deps","live_cli_ldfi_flag"]}\n'
