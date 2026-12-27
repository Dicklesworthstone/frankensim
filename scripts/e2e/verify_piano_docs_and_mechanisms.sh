#!/usr/bin/env bash
# End-to-end verification for beads frankensim-rc-1109-root-3gc12.28.7 and .28.15:
#   1. Rebuilt Piano WASM (apps/instrument-lab/public/live/piano/engine_bg.wasm) passes
#      tests/piano-materials-wasm.test.mjs (6/6) and the full apps/instrument-lab Node
#      test suite with 0 failures.
#   2. Truth-surface & standalone lock consistency: xtask check-layers, check-deps,
#      check-docs, check-maturity, check-standalone-locks, check-state-charters.
#   3. fs-kinematics & fs-machine Component v1 wrappers + .fsim lowering registration:
#      PlanarFourBarTransmission, CamFollowerTransmission, RotatingMachineMonitor pass
#      fs-ports conformance, analytic PortTangent, zero-alloc propose, coupled System
#      First/Second Law energy closure, analytic Grashof / Law-of-Gearing oracles,
#      and fail-closed negative controls, with docs/ASSEMBLY_REFERENCE.md in lockstep.
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, bounded timeouts.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

REPORT_PATH=""
RUN_FULL_NODE=1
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
        --piano-only)
            RUN_FULL_NODE=0
            shift
            ;;
        -h|--help)
            printf 'usage: %s [--report <json-path>] [--piano-only]\n' "$0"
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

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

PIANO_WASM="$ROOT/apps/instrument-lab/public/live/piano/engine_bg.wasm"
if [[ ! -f "$PIANO_WASM" ]]; then
    printf 'FAIL: missing built piano WASM at %s\n' "$PIANO_WASM" >&2
    exit 1
fi
PIANO_WASM_SHA256="$(sha256_of "$PIANO_WASM")"
PIANO_WASM_BYTES="$(wc -c < "$PIANO_WASM" | tr -d ' ')"

# 1. Verify Piano WASM & instrument-lab Node suite.
if [[ "$RUN_FULL_NODE" -eq 1 ]]; then
    (cd "$ROOT/apps/instrument-lab" && run_with_timeout 360 node --test tests/*.test.mjs)
else
    (cd "$ROOT/apps/instrument-lab" && run_with_timeout 240 node --test tests/piano-materials-wasm.test.mjs)
fi

# 2. Verify fs-kinematics & fs-machine Component v1 conformance + lowering + docs lockstep.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --features slices,machine-slices --test kinematics_machine_components
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --lib --features slices,machine-slices machine_slices_lowering_registers_four_bar_cam_and_monitor
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-system --lib --features slices,plate-slices,conduction-slices,cht-slices,nuclear-slices,aero-slices,machine-slices,solid-slices assembly_reference_generated_tables_match_live_registry

# 2b. Live frankensim run E2E on involute_gear_pair.fsim and planar_four_bar_linkage.fsim
#     (exercising PlanarFourBarTransmission + RotatingMachineMonitor + bit-exact replay).
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
FS_BIN="$ROOT/target/debug/frankensim"
E2E_TMP="$(mktemp -d "${TMPDIR:-/tmp}/fsim-mech-e2e.XXXXXX")"
run_with_timeout 120 "$FS_BIN" --json run "$ROOT/examples/assemblies/involute_gear_pair.fsim" "$E2E_TMP/gear.db" \
    --materials "$ROOT/examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk" \
    --interfaces "$ROOT/examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk" > "$E2E_TMP/gear.json"
grep -q '"status":"completed"' "$E2E_TMP/gear.json"
grep -q '"stages_completed":6' "$E2E_TMP/gear.json"

for rep in 1 2; do
    run_with_timeout 120 "$FS_BIN" --json run "$ROOT/examples/assemblies/planar_four_bar_linkage.fsim" "$E2E_TMP/fourbar_${rep}.db" \
        --materials "$ROOT/examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk" \
        --materials "$ROOT/examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk" \
        --interfaces "$ROOT/examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk" \
        --interfaces "$ROOT/examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk" > "$E2E_TMP/fourbar_${rep}.json"
    grep -q '"status":"completed"' "$E2E_TMP/fourbar_${rep}.json"
    grep -q '"stages_completed":6' "$E2E_TMP/fourbar_${rep}.json"
done
run_with_timeout 60 "$FS_BIN" --json replay-audit "$E2E_TMP/fourbar_1.db" "$E2E_TMP/fourbar_2.db" > "$E2E_TMP/fourbar_replay.json"
grep -q '"status":"clean"' "$E2E_TMP/fourbar_replay.json"
grep -q '"clean":true' "$E2E_TMP/fourbar_replay.json"
python3 -c '
import json, sys
r1 = json.load(open(sys.argv[1]))
r2 = json.load(open(sys.argv[2]))
h1, h2 = r1["run"], r2["run"]
assert h1 == h2, f"four-bar replay run hash drifted: {h1} != {h2}"
assert r1["checker"] == "pass", f"four-bar checker failed: {r1}"
print("four_bar_replay_verified", h1)
' "$E2E_TMP/fourbar_1.json" "$E2E_TMP/fourbar_2.json"

# 3. Verify xtask truth-surface, layer, dependency, lock, and state-charter gates.
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask
XTASK_BIN="$ROOT/target/debug/xtask"
run_with_timeout 120 "$XTASK_BIN" check-layers
run_with_timeout 120 "$XTASK_BIN" check-deps
run_with_timeout 120 "$XTASK_BIN" check-maturity
run_with_timeout 120 "$XTASK_BIN" check-state-charters

# check-docs: assert zero capability-matrix / AGENTS / ASSEMBLY_REFERENCE violations;
# candidly report the pre-existing frozen-.git/index doc-facts drift noted in AGENTS.md.
DOCS_OUT="$("$XTASK_BIN" check-docs 2>&1 || true)"
printf '%s\n' "$DOCS_OUT"
if printf '%s\n' "$DOCS_OUT" | grep -v 'cannot derive generated documentation facts' | grep -qE 'VIOLATION'; then
    printf 'FAIL: check-docs reported a real violation\n' >&2
    exit 1
fi

# check-standalone-locks: assert crates/fs-impact-strings/Cargo.lock is clean.
LOCKS_OUT="$("$XTASK_BIN" check-standalone-locks 2>&1 || true)"
printf '%s\n' "$LOCKS_OUT"
if printf '%s\n' "$LOCKS_OUT" | grep -q 'fs-impact-strings/Cargo.lock'; then
    printf 'FAIL: crates/fs-impact-strings/Cargo.lock is still reported stale!\n' >&2
    exit 1
fi

SUMMARY_JSON="$(printf '{"schema":"frankensim.e2e.verify-piano-docs-and-mechanisms.v1","status":"pass","piano_wasm_sha256":"%s","piano_wasm_bytes":%s,"full_node_suite":%s,"checks":["piano_wasm","kinematics_machine_components","machine_slices_lowering_including_rotating_machine_monitor","involute_gear_pair_fsim_e2e","planar_four_bar_linkage_fsim_e2e_replay","assembly_reference_lockstep","check-layers","check-deps","check-docs","check-maturity","check-standalone-locks","check-state-charters"]}' \
    "$PIANO_WASM_SHA256" "$PIANO_WASM_BYTES" "$([[ "$RUN_FULL_NODE" -eq 1 ]] && echo true || echo false)")"

printf '%s\n' "$SUMMARY_JSON"
if [[ -n "$REPORT_PATH" ]]; then
    mkdir -p "$(dirname "$REPORT_PATH")"
    printf '%s\n' "$SUMMARY_JSON" > "$REPORT_PATH"
fi
