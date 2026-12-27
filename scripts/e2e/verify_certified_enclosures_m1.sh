#!/usr/bin/env bash
# End-to-end verification for Artifact M1 & G4 (beads frankensim-rc-1109-root-3gc12.28.6
# and frankensim-rc-1109-root-3gc12.28.14):
#   1. Unit tests for fs-ivl Affine/Taylor/Krawczyk/IFT enclosures, fs-ivl
#      conductance bounds, and Expected-Loss FlippingUnknown budget_refine().
#   2. Live frankensim CLI run on examples/assemblies/srm1453_slab.fsim asserting
#      fs-ivl outward-rounded conductance enclosure matches the analytical
#      joint_hi oracle within < 1e-11.
#   3. Live frankensim CLI run on a 6-envelope geometry .fsim assembly proving
#      fs-ivl::multi_taylor breaks the legacy 4-parameter / 16-corner cap
#      end-to-end (measured geometry term, zero "exceed 16-corner cap" error).
#   4. Layer purity check (`xtask check-layers`, 0 violations).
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

# 1. Unit tests covering M1 (fs-ivl Affine/Taylor/Krawczyk/IFT) & G4 (budget_refine).
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib assembly_run:: -- --nocapture

# 2. Build frankensim binary (reuses cached deps).
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
BIN="$ROOT/target/debug/frankensim"
[[ -x "$BIN" ]] || { echo "missing binary: $BIN" >&2; exit 2; }

# 3. Live CLI E2E checks (SRM 1453 fs-ivl conductance + 6-axis multi_taylor >16-corner cap).
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/frankensim-m1-e2e.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

SRM_DB="$TMP_DIR/srm1453.db"
SRM_RUN_JSON="$TMP_DIR/srm1453.run.json"
SRM_EXP_JSON="$TMP_DIR/srm1453.explain.json"
run_with_timeout 60 "$BIN" --json run examples/assemblies/srm1453_slab.fsim "$SRM_DB" \
    --analysis stationary \
    --materials examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk > "$SRM_RUN_JSON"
SRM_RUN_ID="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"]=="completed", d; print(d["run"])' "$SRM_RUN_JSON")"
run_with_timeout 60 "$BIN" --json explain "$SRM_RUN_ID" "$SRM_DB" > "$SRM_EXP_JSON"

# Build a 6-geometry-envelope two-body conduction assembly (breaks legacy 4-input / 16-corner cap).
SIX_FSIM="$TMP_DIR/six_axis_conduction.fsim"
cat > "$SIX_FSIM" <<'FSIM'
(assembly "six_axis_conduction"
  (version 1) (units "SI") (seed 0x66)
  (versions (constellation "2026-07") (workspace "m1-verify"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 2.0s :dt 0.05s :sample-rate 20Hz)
  (part "hot" :kind solid :geometry (box 0.06m 0.05m 0.05m)
    :material "aluminum-pure-nbs-c447" :query-temp 293.15K
    :physics (thermal) :fidelity lumped)
  (part "cold" :kind solid :geometry (box 0.04m 0.05m 0.05m)
    :material "aluminum-pure-nbs-c447" :query-temp 293.15K
    :physics (thermal) :fidelity lumped)
  (interface "atkins_joint" :kind thermal-contact :a "hot" :b "cold"
    :card "6061-T6 aluminum alloy" :family "thermal-contact-resistance"
    :accept-substitute "the geometry test holds the 6061-T6 contact law fixed for both pure aluminum blocks"
    :area 0.0025m^2 :normal-pressure 313000Pa)
  (source "heater" :part "hot" :port "thermal" :history (constant 500W))
  (probe "hot_temp" :kind thermocouple :target "hot" :sample-rate 20Hz)
  (envelope geometry :part "hot" :axis lx :half-width 0.0005m :source "machining tol")
  (envelope geometry :part "hot" :axis ly :half-width 0.0005m :source "machining tol")
  (envelope geometry :part "hot" :axis lz :half-width 0.0005m :source "machining tol")
  (envelope geometry :part "cold" :axis lx :half-width 0.0005m :source "machining tol")
  (envelope geometry :part "cold" :axis ly :half-width 0.0005m :source "machining tol")
  (envelope geometry :part "cold" :axis lz :half-width 0.0005m :source "machining tol")
  (requirement "hot_limit" :probe "hot_temp" :stat max :relation at-most :limit 310K)
)
FSIM

SIX_DB="$TMP_DIR/six_axis.db"
SIX_RUN_JSON="$TMP_DIR/six_axis.run.json"
SIX_EXP_JSON="$TMP_DIR/six_axis.explain.json"
run_with_timeout 60 "$BIN" --json run "$SIX_FSIM" "$SIX_DB" \
    --materials examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk \
    --interfaces examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk > "$SIX_RUN_JSON"
SIX_RUN_ID="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"]=="completed", d; print(d["run"])' "$SIX_RUN_JSON")"
run_with_timeout 60 "$BIN" --json explain "$SIX_RUN_ID" "$SIX_DB" > "$SIX_EXP_JSON"

SUMMARY_JSON="$(python3 - "$SRM_EXP_JSON" "$SIX_EXP_JSON" <<'PY'
import json, sys

srm = json.load(open(sys.argv[1]))
r_srm = srm["qoi_budget"]["requirements"][0]
byk_srm = {t["kind"]: t for t in r_srm["terms"]}
k_srm = 0.00111 - 0.0000424 * 41.0 + 0.000115 * 297.15
q_srm = k_srm * (0.25 * 0.25 / 0.01343) * 20.0
joint_hi = 1.015 * k_srm * 0.2505**2 * 20.1 / 0.01318 + 0.005
got_hi = q_srm + sum(byk_srm[k]["value"] for k in ("parameters", "geometry", "boundary-conditions", "measurement"))
srm_err = abs(got_hi - joint_hi)
assert srm_err < 1e-11, f"SRM1453 joint_hi mismatch: err={srm_err}, byk={byk_srm}"
assert "fs-ivl" in byk_srm["geometry"]["reason"], byk_srm["geometry"]
assert "fs-ivl" in byk_srm["boundary-conditions"]["reason"], byk_srm["boundary-conditions"]

six = json.load(open(sys.argv[2]))
r_six = six["qoi_budget"]["requirements"][0]
byk_six = {t["kind"]: t for t in r_six["terms"]}
geom_term = byk_six["geometry"]
assert geom_term["state"] == "measured", f"expected measured 6-axis geometry term, got {geom_term}"
assert geom_term["value"] > 0.0, f"expected positive geometry width, got {geom_term}"
assert "fs-ivl::multi_taylor" in geom_term["reason"], f"expected multi_taylor reason, got {geom_term}"
assert "12 central perturbations" in geom_term["reason"], f"expected 12 central perturbations, got {geom_term}"
assert "geometry" not in r_six["unmeasured_terms"], r_six

print(json.dumps({
    "schema": "frankensim.e2e.verify-certified-enclosures-m1.v1",
    "status": "pass",
    "srm1453_joint_hi_err_w": srm_err,
    "six_axis_geom_width_k": geom_term["value"],
    "six_axis_geom_reason": geom_term["reason"],
}, sort_keys=True))
PY
)"

# 4. Layer purity check.
run_with_timeout 120 "$ROOT/target/debug/xtask" check-layers

printf '%s\n' "$SUMMARY_JSON"
