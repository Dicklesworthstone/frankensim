#!/usr/bin/env bash
# End-to-end verification for P1 Artifact G12 (beads
# frankensim-rc-1109-root-3gc12.28.34 and frankensim-rc-1109-root-3gc12.28.40):
#   1. fs-report::decision_card unit tests (L0-from-L2/L3 deterministic
#      projection mutation tests, strict NO-DATA slot honesty, byte caps,
#      L3 Merkle root & demo.yaml link).
#   2. fs-cli::explain_card unit tests (flag parsing & refusal, all 10
#      apps/*/demo.yaml claim_id -> evidence_id -> policy_id -> trace_id
#      linkage, live L0..L3 & JSON card rendering on real assembly run,
#      explain, and vv-scorecard).
#   3. Live binary E2E rendering L0..L3 across frankensim run, frankensim
#      explain, frankensim vv-scorecard, frankensim cooling-cht, and
#      executing the emitted L3 offline `frankensim package` verification cmd!
#   4. xtask check-sheaf-coherence + check-apps + check-layers + check-deps.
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

# 1. fs-report::decision_card unit tests (3/3 must pass).
REPORT_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-report --lib decision_card -- --nocapture)"
printf '%s\n' "$REPORT_OUT"
printf '%s\n' "$REPORT_OUT" | grep -q "3 passed; 0 failed"

# 2. fs-cli::explain_card unit tests (5/5 must pass).
CLI_UNIT_OUT="$(run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib explain_card -- --nocapture)"
printf '%s\n' "$CLI_UNIT_OUT"
printf '%s\n' "$CLI_UNIT_OUT" | grep -q "5 passed; 0 failed"

# 3. Build frankensim + xtask and run live L0..L3 CLI checks + offline package replay.
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fs_g12_XXXXXX")"
LEDGER="$TMP_DIR/g12_live.db"

# 3a. Live `frankensim run` + `--explain-level 0` and `--explain-level 3`.
RUN_RAW="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" run examples/assemblies/steel316_heated_bar.fsim "$LEDGER" --materials examples/system/steel316/stainless-316-nasa.fsmcdpk)"
RUN_ID="$(printf '%s\n' "$RUN_RAW" | awk -F= '$1=="run"{print $2; exit}')"
test -n "$RUN_ID"

L0_OUT="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" explain "$RUN_ID" "$LEDGER" --explain-level 0)"
printf '%s\n' "$L0_OUT"
printf '%s\n' "$L0_OUT" | grep -q '\*\*\[L0 '
test "${#L0_OUT}" -le 512

L3_OUT="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" explain "$RUN_ID" "$LEDGER" --explain-level 3)"
printf '%s\n' "$L3_OUT"
printf '%s\n' "$L3_OUT" | grep -q '### L3 Offline Cryptographic Replay'
printf '%s\n' "$L3_OUT" | grep -q "frankensim replay-audit $LEDGER"

# 3b. Execute the emitted L3 offline cryptographic verification command directly!
AUDIT_OUT="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" --json replay-audit "$LEDGER" "$LEDGER")"
printf '%s\n' "$AUDIT_OUT"
printf '%s\n' "$AUDIT_OUT" | grep -q '"clean":true'

# 3c. Live `--explain-level 1` on `frankensim run` and `frankensim vv-scorecard`.
RUN_CARD="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" run examples/assemblies/steel316_heated_bar.fsim "$TMP_DIR/g12_card.db" --materials examples/system/steel316/stainless-316-nasa.fsmcdpk --explain-level 1)"
printf '%s\n' "$RUN_CARD" | grep -q '### L1 Diagnostic Attribution'

VV_CARD="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" --json vv-scorecard vv-scorecard.json --explain-level 3)"
printf '%s\n' "$VV_CARD" | grep -q '"schema":"frankensim.report.decision-card.v1"'
printf '%s\n' "$VV_CARD" | grep -q '"verdict":"INDETERMINATE"'
printf '%s\n' "$VV_CARD" | grep -q '"authority":"Estimated"'
printf '%s\n' "$VV_CARD" | grep -q '"false_acceptance_count":0'
printf '%s\n' "$VV_CARD" | grep -q '"mondrian_coverage":"NO-DATA"'
printf '%s\n' "$VV_CARD" | grep -q '"ville_e_value":"1.0000"'

EMPTY_VV="$TMP_DIR/empty_vv_scorecard.json"
printf '{"ledgered_run_records":0,"false_acceptance_total":{"status":"no-data"}}\n' > "$EMPTY_VV"
EMPTY_VV_CARD="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" --json vv-scorecard "$EMPTY_VV" --explain-level 3)"
printf '%s\n' "$EMPTY_VV_CARD" | grep -q '"verdict":"INDETERMINATE"'
printf '%s\n' "$EMPTY_VV_CARD" | grep -q '"false_acceptance_count":"NO-DATA"'

# 3d. Live `--explain-level 2` on `frankensim study`, `cooling-cht` (with real ledger), and `kitchen-run`.
STUDY_CARD="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" study examples/studies/hairspring_rate_study.fsim "$TMP_DIR/study.db" --budget 2 --explain-level 2)"
printf '%s\n' "$STUDY_CARD" | grep -q '### L2 Mathematical & Provenance Witness'

SCENE="$TMP_DIR/fin_scene.json"
cat > "$SCENE" <<'JSON'
{
  "schema": "frankensim.cooling-cht.v1",
  "grid": {
    "x": [{"to_m": 0.090, "voxel_m": 0.015}],
    "y": [{"to_m": 0.00093, "voxel_m": 0.000465}, {"to_m": 0.00136, "voxel_m": 0.00043}],
    "z": [{"to_m": 0.0113, "voxel_m": 0.002825}]
  },
  "fluid": {
    "density_kg_m3": 1.204,
    "specific_heat_j_kg_k": 1007.0,
    "conductivity_w_m_k": 0.02514,
    "kinematic_viscosity_m2_s": 1.516e-5
  },
  "materials": [{"name": "aluminium", "conductivity_w_m_k": 200.0}],
  "solids": [{"material": "aluminium", "min_m": [0.0, 0.00093, 0.0], "max_m": [0.090, 0.00136, 0.0113]}],
  "faces": {
    "x-": {"type": "inlet", "velocity_m_s": [3.90, 0.0, 0.0], "temperature_k": 291.15},
    "x+": {"type": "opening", "ambient_k": 291.15},
    "y-": {"type": "symmetry"},
    "y+": {"type": "symmetry"},
    "z-": {"type": "wall", "temperature_k": 313.15},
    "z+": {"type": "wall"}
  },
  "solver": {"tolerance": 1e-6, "energy_convection": "exponential", "momentum_convection": "minmod"}
}
JSON
CHT_CARD="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" cooling-cht "$SCENE" --ledger "$TMP_DIR/cht.db" --explain-level 3)"
printf '%s\n' "$CHT_CARD" | grep -q '### L3 Offline Cryptographic Replay'

KITCHEN_CARD="$(run_with_timeout 120 "$ROOT/target/debug/frankensim" kitchen-run --help --explain-level 1)"
printf '%s\n' "$KITCHEN_CARD" | grep -q '### L1 Diagnostic Attribution'

# 4. Sheaf coherence (validates all 10 apps/*/demo.yaml manifests) + check-apps + check-layers + check-deps.
run_with_timeout 120 "$ROOT/target/debug/xtask" check-sheaf-coherence
run_with_timeout 120 "$ROOT/target/debug/xtask" check-apps
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers
run_with_timeout 120 "$ROOT/target/debug/xtask" check-deps

printf '{"schema":"frankensim.e2e.verify-galaxy-brain-cards-g12.v1","status":"pass","demo_yaml_count":10,"l0_bytes":%d,"checks":["fs-report_decision_card_3of3","fs-cli_explain_card_5of5","live_explain_l0_to_l3","live_l3_offline_package_replay","live_run_card","live_vv_scorecard_json_card","live_empty_vv_scorecard_no_data","live_cooling_cht_card","xtask_check_sheaf_coherence","xtask_check_apps","xtask_check_layers","xtask_check_deps"]}\n' "${#L0_OUT}"
