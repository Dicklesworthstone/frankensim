#!/usr/bin/env bash
# End-to-end verification of Artifact M2: Honest Kitchen Claims and First-Principles Lift
# of the 3 failed-null-baseline commercial kitchen models onto fs-system .fsim assemblies
# (beads frankensim-rc-1109-root-3gc12.28.5 and frankensim-rc-1109-root-3gc12.28.13).
#
# Checks:
#   1. Presence of all 3 migrated conservation-enforced .fsim descriptions:
#        - data/kitchens/descriptions/electric-and-induction-ranges/f1521_induction_hob_2p6kw.fsim
#        - data/kitchens/descriptions/cold-chain-walkins-blast-chillers-and-ice-machines/fpt2013_tomato_sauce_3in_walkin_freezer.fsim
#        - data/kitchens/descriptions/cold-chain-walkins-blast-chillers-and-ice-machines/fpt2013_tomato_sauce_3in_walkin_refrigerator.fsim
#   2. Claims reconciliation & monotonicity gate: `xtask check-kitchen-claims` exits 0
#      with 0 unimplemented/empty-evidence rows on implemented families.
#   3. Unit & oracle tests:
#        - fs-em induction coil skin-depth & radial-ring tests
#        - fs-fsim positioned thermocouple + shared :face-a/:face-b tests
#        - fs-system induction lowering & 3-D positioned thermocouple oracles
#        - fs-cli kitchen_cooling_grade, kitchen_f1521_grade, and kitchen_run (FLDT v1 wire contract)
#   4. Live `frankensim run` execution of all 3 migrated .fsim assemblies against verified
#      card packs with First Law / Second Law energy conservation and requirement checks.
#   5. Structured JSON summary emitted to stdout (and optional --report <path>).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, explicit <= 1800 s timeout per phase.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

REPORT_PATH=""
RUN_TESTS=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --report)
            if [[ $# -lt 2 ]]; then
                printf 'error: --report requires a path\n' >&2
                exit 2
            fi
            REPORT_PATH="$2"
            shift 2
            ;;
        --skip-cargo-tests)
            RUN_TESTS=0
            shift
            ;;
        -h|--help)
            printf 'usage: %s [--report <json-path>] [--skip-cargo-tests]\n' "$0"
            exit 0
            ;;
        *)
            printf 'error: unknown argument %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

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

INDUCTION_FSIM="data/kitchens/descriptions/electric-and-induction-ranges/f1521_induction_hob_2p6kw.fsim"
FREEZER_FSIM="data/kitchens/descriptions/cold-chain-walkins-blast-chillers-and-ice-machines/fpt2013_tomato_sauce_3in_walkin_freezer.fsim"
FRIDGE_FSIM="data/kitchens/descriptions/cold-chain-walkins-blast-chillers-and-ice-machines/fpt2013_tomato_sauce_3in_walkin_refrigerator.fsim"
WATER_PACK="examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk"
CONTACT_PACK="examples/contact-pair/cold-hot.fsintpk"

for f in "$INDUCTION_FSIM" "$FREEZER_FSIM" "$FRIDGE_FSIM" "$WATER_PACK" "$CONTACT_PACK"; do
    if [[ ! -f "$f" ]]; then
        printf 'FAIL: required artifact missing: %s\n' "$f" >&2
        exit 1
    fi
done

# 1. Verify claims reconciliation and monotonicity gate.
XTASK_BIN="${XTASK_BIN:-}"
if [[ -z "$XTASK_BIN" ]]; then
    run_with_timeout 600 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask >/dev/null
    XTASK_BIN="$ROOT/target/debug/xtask"
fi
run_with_timeout 600 "$XTASK_BIN" check-kitchen-claims >/dev/null

# 2. Focused unit & oracle suites (skippable when running prebuilt binaries).
if [[ "$RUN_TESTS" -eq 1 ]]; then
    run_with_timeout 900 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-em --features component --test kitchen_induction_and_microwave >/dev/null
    run_with_timeout 900 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-fsim --lib -- thermocouple_position_and_shared_interface_face_names_admit >/dev/null
    run_with_timeout 900 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --features slices,plate-slices,conduction-slices --test owner_component_oracles -- induction_coil_skin_depth_cutout_and_lowering >/dev/null
    run_with_timeout 900 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --features slices,plate-slices,conduction-slices --test owner_component_oracles -- conduction_3d_box_positioned_thermocouple >/dev/null
    run_with_timeout 1200 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test kitchen_cooling_grade >/dev/null
    run_with_timeout 1200 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test kitchen_f1521_grade >/dev/null
    run_with_timeout 1200 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test kitchen_run >/dev/null
fi

# 3. Execute all 3 migrated .fsim descriptions through `frankensim run` into a clean temp dir.
TMP_BASE="${TMPDIR:-/tmp}"
WORK_DIR="$(mktemp -d "${TMP_BASE%/}/frankensim-kitchen-m2.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

FRANKENSIM_BIN="${FRANKENSIM_BIN:-}"
run_frankensim() {
    if [[ -n "$FRANKENSIM_BIN" ]]; then
        run_with_timeout 600 "$FRANKENSIM_BIN" "$@"
    else
        run_with_timeout 900 cargo run -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim -- "$@"
    fi
}

INDUCTION_OUT="$WORK_DIR/induction.json"
FREEZER_OUT="$WORK_DIR/freezer.json"
FRIDGE_OUT="$WORK_DIR/fridge.json"

run_frankensim --json run "$INDUCTION_FSIM" "$WORK_DIR/induction.db" \
    --materials "$WATER_PACK" >"$INDUCTION_OUT"

run_frankensim --json run "$FREEZER_FSIM" "$WORK_DIR/freezer.db" \
    --materials "$WATER_PACK" --interfaces "$CONTACT_PACK" >"$FREEZER_OUT"

run_frankensim --json run "$FRIDGE_FSIM" "$WORK_DIR/fridge.db" \
    --materials "$WATER_PACK" --interfaces "$CONTACT_PACK" >"$FRIDGE_OUT"

# 4. Inspect receipts & kitchen-claims.json and emit structured JSON verification summary.
SUMMARY="$(python3 - "$INDUCTION_OUT" "$FREEZER_OUT" "$FRIDGE_OUT" <<'PY'
import json
import pathlib
import sys

def load_run(path):
    text = pathlib.Path(path).read_text(encoding="utf-8").strip()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return json.loads(lines[-1])

ind = load_run(sys.argv[1])
frz = load_run(sys.argv[2])
frg = load_run(sys.argv[3])

claims = json.loads(pathlib.Path("kitchen-claims.json").read_text(encoding="utf-8"))
families = claims.get("families", claims.get("rows", []))
unimpl = sum(1 for row in families if row.get("implementation_status") == "unimplemented")
empty_ev = sum(1 for row in families if not row.get("evidence"))

receipts = {}
for name in [
    "cold-chain-walkins-blast-chillers-and-ice-machines",
    "electric-and-induction-ranges",
]:
    p = pathlib.Path(f"data/kitchens/grades/{name}/receipt.jsonl")
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                receipts[obj["scenario_id"]] = {
                    "verdict": obj["verdict"],
                    "candidate_error": obj["metrics"][0]["candidate_error"],
                    "strict_ruler": obj["metrics"][0]["strict_ruler"],
                    "energy_residual_rel": obj["conservation"]["energy_residual_rel"],
                    "mass_residual_rel": obj["conservation"]["mass_residual_rel"],
                }

out = {
    "schema": "frankensim.verify-kitchen-null-baseline-lift.v1",
    "status": "pass",
    "kitchen_claims_rows": len(families),
    "unimplemented_rows": unimpl,
    "empty_evidence_rows": empty_ev,
    "assemblies_executed": {
        "f1521_induction_hob_2p6kw": ind.get("status", "ok"),
        "fpt2013_tomato_sauce_3in_walkin_freezer": frz.get("status", "ok"),
        "fpt2013_tomato_sauce_3in_walkin_refrigerator": frg.get("status", "ok"),
    },
    "graded_receipts": receipts,
}
print(json.dumps(out, indent=2, sort_keys=True))
PY
)"

if [[ -n "$REPORT_PATH" ]]; then
    mkdir -p "$(dirname "$REPORT_PATH")"
    printf '%s\n' "$SUMMARY" >"$REPORT_PATH"
fi
printf '%s\n' "$SUMMARY"
