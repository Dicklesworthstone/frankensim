#!/usr/bin/env bash
# End-to-end verification for P0 Artifact M4 (`hybrid_diagnostics`, declarative
# conservation-enforced kitchen `.fsim` assemblies, and `apps/kitchen-web`
# compiled Rust/WASM parity — beads `.28.18` / `.28.23`):
#   1. `fs-voi` Artifact M4 `hybrid_diagnostics` (4/4 tests) + `fs-voi --lib` (8/8):
#      - 3,600 s Revolve binomial checkpointing + byte-exact spilling (`O(log N_t)` RAM,
#        exact `binomial_reevals` optimality, First Law <= 1e-12, Second Law > 0)
#      - Filippov saltation `reverse_hybrid_sweep` `S^T` VJP gradcheck < 1e-7 vs FD & Dual64
#        + fail-closed `Grazing` -> `GeneralizedNoClaim` refusal
#      - `fs-convection` + Stefan-Boltzmann IFT steady equilibrium adjoint (< 1e-8)
#      - Fisher Information Matrix structural-error decomposition (`r_perp`) detecting
#        missing physical structure on under-modeled F1361 fryer without curve-fitting
#        + `fs-voi::kitchen_sensing` EVPI/slack integration
#   2. Live execution of all 6 conservation-enforced declarative `.fsim` kitchen
#      appliance descriptions (`f1361`, `f1275`, `f2140`, `f1521`, `f1496`, `f1704`)
#      through `frankensim --json run` (`stages_completed: 6`, `checker: "pass"`).
#   3. Full `apps/kitchen-web` test suite (`npm test` -> `tsc --noEmit` + 206/206
#      tests including real compiled `fs_kitchen_engine_bg.wasm` & `fs_kitchen_run_bg.wasm`
#      SHA-256 parity against native `frankensim kitchen-run` & `kitchen-whatif`)
#      + Vite production build (`npm run build`).
#   4. Workspace architecture gates: `xtask check-layers`, `check-deps`, `check-apps`,
#      `check-sheaf-coherence`.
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

# 1. Artifact M4 hybrid adjoint diagnostics in fs-voi.
VOI_OUT="$(run_with_timeout 180 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p fs-voi --test hybrid_diagnostics --lib -- --nocapture)"
printf '%s\n' "$VOI_OUT"
printf '%s\n' "$VOI_OUT" | grep -q "4 passed; 0 failed;"
printf '%s\n' "$VOI_OUT" | grep -q "8 passed; 0 failed;"

# 2. Live execution of all 6 conservation-enforced declarative kitchen `.fsim` assemblies.
FS_BIN="${FRANKENSIM_BIN:-$ROOT/target/debug/frankensim}"
if [[ ! -x "$FS_BIN" ]]; then
    run_with_timeout 300 cargo "${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/frankensim-kitchen-m4.XXXXXX")"
MATS=(
    --materials "$ROOT/examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk"
    --materials "$ROOT/examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk"
    --materials "$ROOT/examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk"
    --materials "$ROOT/examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
)
INTS=(
    --interfaces "$ROOT/examples/contact-pair/cold-hot.fsintpk"
    --interfaces "$ROOT/examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk"
)
ASSEMBLIES=(
    "data/kitchens/descriptions/commercial-deep-fryers/f1361_electric_fryer_17kw_50lb.fsim"
    "data/kitchens/descriptions/griddles-charbroilers-and-salamanders/f1275_electric_griddle_11kw_36in.fsim"
    "data/kitchens/descriptions/hot-holding-cabinets-and-cambros/f2140_electric_cabinet_1650w_22ft3.fsim"
    "data/kitchens/descriptions/gas-ranges-and-woks/f1521_gas_open_top_28k.fsim"
    "data/kitchens/descriptions/combi-ovens/f1496_convection_oven_15kw_5pan.fsim"
    "data/kitchens/descriptions/exhaust-hoods-makeup-air-and-hvac/f1704_electric_hot_top_22kw_idle.fsim"
)

for rel in "${ASSEMBLIES[@]}"; do
    name="$(basename "$rel" .fsim)"
    out="$(run_with_timeout 60 "$FS_BIN" --json run "$ROOT/$rel" "$TMP_DIR/$name.db" "${MATS[@]}" "${INTS[@]}")"
    first_line="$(printf '%s\n' "$out" | head -n 1)"
    printf '%s\n' "$first_line"
    printf '%s\n' "$first_line" | grep -q '"status":"completed"'
    printf '%s\n' "$first_line" | grep -q '"stages_completed":6'
    printf '%s\n' "$first_line" | grep -q '"checker":"pass"'
done

# 3. Full apps/kitchen-web test suite (206+ tests incl. compiled Rust/WASM parity) + Vite build.
(
    cd "$ROOT/apps/kitchen-web"
    run_with_timeout 240 npm test
    run_with_timeout 120 npm run build
)

# 4. Repo-wide architecture gates.
XTASK_BIN="$ROOT/target/debug/xtask"
if [[ ! -x "$XTASK_BIN" ]]; then
    run_with_timeout 240 cargo "${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}" --offline -j "$CARGO_BUILD_JOBS" -p xtask
fi
run_with_timeout 120 "$XTASK_BIN" check-layers
run_with_timeout 120 "$XTASK_BIN" check-deps
run_with_timeout 120 "$XTASK_BIN" check-apps
run_with_timeout 120 "$XTASK_BIN" check-sheaf-coherence

printf '{"schema":"frankensim.e2e.verify-kitchen-full-m4.v1","status":"pass","declarative_fsim_assemblies_passed":6,"checks":["fs_voi_m4_hybrid_adjoint_4of4","fs_voi_lib_8of8","six_kitchen_fsim_assemblies_6_stages_checker_pass","apps_kitchen_web_206_tests_real_rust_wasm_parity_and_vite_build","xtask_layers_deps_apps_sheaf_0_violations"]}\n'
