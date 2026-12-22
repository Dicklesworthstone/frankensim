#!/usr/bin/env bash
# End-to-end verification for P0 bead frankensim-rc-1109-root-3gc12.28.11
# (companion verification bead for frankensim-rc-1109-root-3gc12.28.3):
#   1. Unit tests for `workflow_ledger` (format-9 package round-trip, tamper refusal).
#   2. Real-binary integration tests for `cooling-cht` (Pires-Fonseca laminar flat-fin
#      L1/L2 + replay-audit + causal lineage back to scene & material pack + format-9
#      package + independent solver-free fs-checker + QoI & color tamper rejection +
#      refusal atomicity) and `kitchen-run` (K1/K2 + 100% frankensim.kitchen_run.v1
#      schema/byte parity + replay-audit + lineage + format-9 package + tamper rejection +
#      refusal atomicity).
#   3. Live `frankensim` + `fs-checker` CLI probe emitting structured JSON telemetry
#      (run_id, package_merkle_root, replay_audit_verdict, elapsed_wall_s).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, bounded timeouts.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

RETAIN_RECEIPT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --retain-receipt) RETAIN_RECEIPT="${2:-}"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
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

T_START="$(python3 -c 'import time; print(time.monotonic())')"

# 1. Unit tests for workflow_ledger.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib workflow_ledger -- --nocapture

# 2. Real-binary integration tests for cooling-cht and kitchen-run ledger, replay-audit,
#    lineage, format-9 package, independent fs-checker tamper controls, and refusal atomicity.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test cooling_cht cooling_cht_ledger_records_replay_audit_lineage_package_and_tamper_rejection -- --nocapture
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test kitchen_run kitchen_run_ledger_preserves_v1_schema_passes_replay_audit_lineage_package_and_tamper_checks -- --nocapture

# 3. Live CLI check on real binaries emitting structured telemetry.
BIN="$ROOT/target/debug/frankensim"
if [[ ! -x "$BIN" ]]; then
    run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/frankensim-p0-28-11.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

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

L1="$TMP_DIR/L1.db"
L2="$TMP_DIR/L2.db"
OUT1="$TMP_DIR/l1.json"
OUT2="$TMP_DIR/l2.json"
REPLAY="$TMP_DIR/replay.json"

run_with_timeout 60 "$BIN" --json cooling-cht "$SCENE" --ledger "$L1" > "$OUT1"
run_with_timeout 60 "$BIN" --json cooling-cht "$SCENE" --ledger "$L2" > "$OUT2"
run_with_timeout 60 "$BIN" --json replay-audit "$L1" "$L2" > "$REPLAY"

PRODUCER_MERKLE_ROOT=""
HEAD_SHA=""
BIN_SHA256=""
if [[ -n "$RETAIN_RECEIPT" ]]; then
    if ! git -C "$ROOT" diff --quiet HEAD -- crates/fs-ledger/src crates/fs-cli/src/ledger_audit.rs crates/fs-cli/src/workflow_ledger.rs scripts/e2e/verify_cooling_kitchen_ledger_p0.sh; then
        echo "REFUSED: uncommitted changes in ledger.design-ledger producer closure; commit before retaining" >&2
        exit 2
    fi
    HEAD_SHA="$(git -C "$ROOT" rev-parse --verify 'HEAD^{commit}')"
    XTASK_BIN="${FRANKENSIM_XTASK_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/debug/xtask}"
    if [[ ! -x "$XTASK_BIN" ]]; then
        run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask
    fi
    [[ -x "$XTASK_BIN" ]] || { echo "REFUSED: missing xtask binary: $XTASK_BIN" >&2; exit 2; }
    PRODUCER_MERKLE_JSON="$("$XTASK_BIN" producer-merkle ledger.design-ledger)"
    PRODUCER_MERKLE_ROOT="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); r=d["producer_merkle_root"]; assert len(r)==64, d; print(r)' "$PRODUCER_MERKLE_JSON")"
    if command -v sha256sum >/dev/null 2>&1; then
        BIN_SHA256="$(sha256sum "$BIN" | awk '{print $1}')"
    else
        BIN_SHA256="$(shasum -a 256 "$BIN" | awk '{print $1}')"
    fi
fi

python3 - "$T_START" "$OUT1" "$OUT2" "$REPLAY" "$RETAIN_RECEIPT" "$HEAD_SHA" "$BIN_SHA256" "$PRODUCER_MERKLE_ROOT" <<'PY'
import datetime, json, pathlib, platform, sys, time
t0 = float(sys.argv[1])
d1 = json.load(open(sys.argv[2]))
d2 = json.load(open(sys.argv[3]))
rp = json.load(open(sys.argv[4]))
retain_receipt = sys.argv[5]
head_sha = sys.argv[6]
bin_sha256 = sys.argv[7]
producer_merkle_root = sys.argv[8]
assert d1["run"] == d2["run"] and d1["package_root"] == d2["package_root"], (d1, d2)
assert d1["checker"] == "pass" and rp["clean"] is True and rp["status"] == "clean", (d1, rp)
if retain_receipt:
    out_p = pathlib.Path(retain_receipt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "frankensim-spine-e2e-receipt-v1",
        "bead": "frankensim-rc-1109-root-3gc12.29.5",
        "run": {
            "script": "scripts/e2e/verify_cooling_kitchen_ledger_p0.sh",
            "binary_provenance": "cargo-build-head",
            "binary_sha256": bin_sha256,
            "head_sha": head_sha,
            "producer_merkle_root": producer_merkle_root,
            "host": f"{platform.system()}-{platform.machine()}",
            "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "stages": [
            {
                "capability": "ledger.design-ledger",
                "stage": "ledger-e2e",
                "status": "executed",
                "plan_or_run_hash": d1["run"],
            }
        ],
    }
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({
    "schema": "frankensim.e2e.verify-cooling-kitchen-ledger-p0.v1",
    "status": "pass",
    "run_id": d1["run"],
    "package_merkle_root": d1["package_root"],
    "replay_audit_verdict": rp["status"],
    "elapsed_wall_s": round(time.monotonic() - t0, 3),
    "checks": [
        "workflow_ledger_unit",
        "cooling_cht_ledger_replay_lineage_package_tamper_atomicity",
        "kitchen_run_ledger_v1_parity_replay_lineage_package_tamper_atomicity",
        "live_cli_cooling_cht_replay_audit",
    ],
}, sort_keys=True))
PY
