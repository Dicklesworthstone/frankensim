#!/usr/bin/env bash
# End-to-end verification for P0 Artifact G3 (beads
# frankensim-rc-1109-root-3gc12.28.30 and frankensim-rc-1109-root-3gc12.28.36):
#   1. Provenance Semirings extending `fs-recompute::semiring`
#      (`WhyProvenancePolynomial`, `ProvenanceSemiringElement`, semiring axioms
#      & minimal-set absorption + tropical authority meet) and `fs-ledger::travel`
#      (`explain_why_provenance`, zero duplicate lineage store).
#   2. Multi-physics port-seam Cellular Sheaf H1 verifier (`fs-ports::sheaf_seam`,
#      coherent thermal/mechanical junctions + planted frame/kind/sign/unmapped
#      H1 obstructions).
#   3. Truth-surface Cellular Sheaf H1 verifier (`xtask check-sheaf-coherence`:
#      replays all 4 captured HEAD 38399f399f contradictions + uqbkz + unmapped
#      overlap with 100% detection & 0 false negatives, and verifies live repo
#      in <= 500 ms with 0 obstructions).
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

# 1. Layer-L3 multi-physics port-seam sheaf check.
PORTS_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-ports --lib sheaf_seam -- --nocapture)"
printf '%s\n' "$PORTS_OUT"
printf '%s\n' "$PORTS_OUT" | grep -q "2 passed; 0 failed"

# 2. Layer-L6 Provenance Semirings in fs-recompute::semiring and fs-ledger::travel.
RECOMP_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-recompute --lib semiring -- --nocapture)"
printf '%s\n' "$RECOMP_OUT"
printf '%s\n' "$RECOMP_OUT" | grep -q "2 passed; 0 failed"

LEDGER_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-ledger --lib explain_ -- --nocapture)"
printf '%s\n' "$LEDGER_OUT"
printf '%s\n' "$LEDGER_OUT" | grep -q "; 0 failed;"
printf '%s\n' "$LEDGER_OUT" | grep -qv "0 passed;"

# 3. xtask Cellular Sheaf H1 verifier (unit replay of all HEAD 38399f399f contradictions + live <= 500 ms).
XTASK_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask sheaf_coherence -- --nocapture)"
printf '%s\n' "$XTASK_OUT"
printf '%s\n' "$XTASK_OUT" | grep -q "2 passed; 0 failed"

run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-deps
ELAPSED_MS="$(python3 -c 'import subprocess, sys, time; t0 = time.monotonic(); r = subprocess.run([sys.argv[1], "check-sheaf-coherence"], stdout=sys.stderr, check=False); ms = int((time.monotonic() - t0) * 1000); sys.exit(r.returncode) if r.returncode != 0 else print(ms)' "$ROOT/target/debug/xtask")"
if [ "$ELAPSED_MS" -gt 500 ]; then
    echo "ERROR: check-sheaf-coherence exceeded 500 ms budget (${ELAPSED_MS} ms)" >&2
    exit 1
fi

printf '{"schema":"frankensim.e2e.verify-sheaf-and-semirings-g3.v1","status":"pass","check_sheaf_elapsed_ms":%d,"checks":["fs-ports_sheaf_seam","fs-recompute_why_provenance_semiring","fs-ledger_explain_why_provenance","xtask_sheaf_coherence_38399f399f_replay","xtask_check_sheaf_coherence_live_under_500ms","xtask_check_layers","xtask_check_deps"]}\n' "$ELAPSED_MS"
