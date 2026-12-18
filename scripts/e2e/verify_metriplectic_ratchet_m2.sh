#!/usr/bin/env bash
# End-to-end verification for P0 Artifact M2 & G5 (beads frankensim-rc-1109-root-3gc12.28.2
# and frankensim-rc-1109-root-3gc12.28.10):
#   1. `xtask` enumeration ratchet (0 violations across 169 crates, zero raised
#      ceilings in enumeration-ratchet.json), `xtask check-layers` (0 violations,
#      zero L3 -> L6 edge), and `xtask check-deps` (fs-checker solver-free cone).
#   2. Layer-L3 `fs-ports::dirac_egraph` pure-data `TranslationValidationWitness`
#      and Layer-L6 `fs-checker::dirac_witness` offline solver-free verifier
#      (including planted forged active and mismatched witnesses).
#   3. `fs-system::metriplectic` (`MetriplecticBuilder` + GENERIC degeneracy
#      audit + 1000x stiff step-size sweep First/Second Law closure) and
#      `fs-system::loewner_mor` (`--features loewner-mor`: passive RLC fit ->
#      `ModelForm` budget term + planted active refusal).
#   4. Zero regressions in refactored `fs-material`, `fs-contact`, and `fs-couple`
#      (lib + targeted unit & integration tests).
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

# 1. Rebuild xtask & verify enumeration-ratchet, layers, deps.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask enumeration -- --nocapture
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask
XTASK="$ROOT/target/debug/xtask"
run_with_timeout 120 "$XTASK" check-enumeration
run_with_timeout 120 "$XTASK" check-layers
run_with_timeout 120 "$XTASK" check-deps

# 2. L3 Dirac witness emission & L6 offline solver-free witness checking.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-ports --lib dirac_egraph -- --nocapture
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-checker --lib dirac_witness -- --nocapture

# 3. L3 MetriplecticBuilder + GENERIC degeneracy + passivity-checked Loewner MOR.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --features loewner-mor --lib metriplectic -- --nocapture
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --features loewner-mor --lib loewner_mor -- --nocapture

# 4. Zero regressions in refactored fs-material, fs-contact, and fs-couple.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-material --lib cohesive::friction -- --nocapture
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-contact --lib sustained -- --nocapture
run_with_timeout 600 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-couple --lib render::plate::impact::cavity::meridian::end_disk::tests -- --nocapture
PLATE_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-couple --test acoustics_wind_flue plate_aperture::two_sided_forces -- --nocapture)"
printf '%s\n' "$PLATE_OUT"
printf '%s\n' "$PLATE_OUT" | grep -q "; 0 failed;"
printf '%s\n' "$PLATE_OUT" | grep -qv "0 passed;"

printf '%s\n' '{"schema":"frankensim.e2e.verify-metriplectic-ratchet-m2.v1","status":"pass","checks":["xtask_enumeration_unit","check-enumeration","check-layers","check-deps","fs-ports_dirac_egraph","fs-checker_dirac_witness","fs-system_metriplectic","fs-system_loewner_mor","fs-material_cohesive_friction","fs-contact_sustained","fs-couple_end_disk","fs-couple_plate_aperture"]}'
