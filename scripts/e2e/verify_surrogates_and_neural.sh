#!/usr/bin/env bash
# End-to-end verification for P1 Artifacts G7 & G9 (beads
# frankensim-rc-1109-root-3gc12.28.27 and frankensim-rc-1109-root-3gc12.28.28):
#   1. Exact deterministic reverse-mode AD in `fs-rep-neural` (L2):
#      - spatial & parameter gradients match `fs-ad::Dual64` to < 1e-10
#      - >= 10x wall-clock speedup over central finite differences
#      - bit-exact determinism & Euclidean Lipschitz norm ||grad||_2 <= L
#   2. Pure-Rust Chebyshev/Fourier spectral operator surrogate + depth-2/3
#      Truncated Rough-Path Signatures + `fs-regime` validity hulls in
#      `fs-surrogate` (L4, atop L1 `fs-cheb`/`fs-fft` & L3 `fs-regime`/`fs-system`):
#      - exponential spectral convergence on 1D/2D/periodic heat-conduction operators
#      - strict `Estimate`-only epistemic authority & `ModelForm` uncertainty tagging
#      - fail-closed `OutOfRegimeRefusal` on out-of-hull parameter, out-of-order
#        Rough-Path Lévy area, and online `AdaptiveSurrogateGuard` drift alarms
#      - `ConservativeNoClaim` policy returning `NoClaim` + infinite `ModelForm` bound
#   3. L4 `SpectralWarmStartPredictor` -> L3 `fs_system::safeguarded_newton::WarmStartPredictor`:
#      - >= 5x Newton iteration reduction on 16-node nonlinear radiative-conduction BVP
#      - exact converged physics residual <= 1e-11 (full Verified authority)
#      - bit-exact classical fallback when out-of-hull or poisoned (NaN / T <= 0 K)
#   4. Architecture & dependency hygiene:
#      - `xtask check-layers` (verifies L3 `fs-system` NEVER depends on L4 `fs-surrogate`)
#      - `xtask check-deps` (zero FFI, pure-Rust Franken-only dependency graph)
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

# 1. fs-rep-neural: all 22 tests including Dual64 < 1e-10 and >= 10x speedup vs FD.
NEURAL_OUT="$(run_with_timeout 180 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p fs-rep-neural --test neural -- --nocapture)"
printf '%s\n' "$NEURAL_OUT"
printf '%s\n' "$NEURAL_OUT" | grep -q "22 passed; 0 failed;"

# 2. fs-surrogate: spectral operator, Rough-Path signatures, fs-regime hull, L4->L3 warm-start.
SPEC_OUT="$(run_with_timeout 240 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p fs-surrogate --test spectral_operator -- --nocapture)"
printf '%s\n' "$SPEC_OUT"
printf '%s\n' "$SPEC_OUT" | grep -q "4 passed; 0 failed;"

# 3. fs-surrogate existing core test suites (surrogate + rom + unit tests) stay green.
CORE_OUT="$(run_with_timeout 180 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p fs-surrogate --lib --test surrogate --test rom)"
printf '%s\n' "$CORE_OUT"
printf '%s\n' "$CORE_OUT" | grep -qv "FAILED"

# 4. Architecture layer & dependency hygiene.
XTASK_BIN="$ROOT/target/debug/xtask"
if [[ ! -x "$XTASK_BIN" ]]; then
    run_with_timeout 240 cargo "${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}" --offline -j "$CARGO_BUILD_JOBS" -p xtask
fi
run_with_timeout 120 "$XTASK_BIN" check-layers
run_with_timeout 120 "$XTASK_BIN" check-deps

printf '{"schema":"frankensim.e2e.verify-surrogates-and-neural.v1","status":"pass","checks":["fs_rep_neural_analytic_ad_dual64_lt_1e10_and_10x_speedup","fs_surrogate_rough_path_reparam_and_levy_order_guard","fs_surrogate_cheb_fourier_spectral_convergence_estimate_only","fs_surrogate_regime_hull_and_drift_fail_closed_refusal","l4_to_l3_warm_start_5x_newton_speedup_and_bit_exact_fallback","xtask_check_layers_and_check_deps"]}\n'
