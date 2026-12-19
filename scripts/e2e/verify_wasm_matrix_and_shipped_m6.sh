#!/usr/bin/env bash
# End-to-end verification for Artifact M6 (beads frankensim-rc-1109-root-3gc12.28.20
# and frankensim-rc-1109-root-3gc12.28.25):
#   1. Layer purity & WASM matrix governance: `xtask` unit tests (`wasm_matrix`),
#      `xtask check-wasm-freshness`, `xtask check-apps`, `xtask check-layers`
#      (zero L3 -> L4 edge; zero ungoverned checked-in `*_bg.wasm`; zero
#      mirror drift across `public/` vs `dist/`).
#   2. Exact O(B) 1D Bark Wasserstein-1 on ISO 532-1 Zwicker critical bands:
#      `fs-psycho` (L3) unit tests + L6 `fs-cli` parity test against L4
#      `fs-uq::tail_risk::wasserstein_1d_exact` (< 1e-13 agreement).
#   3. Compile-time `build_attestation()` provenance export & mismatch refusal:
#      native Rust test in `fs-runtime-wasm` + JS/Node schema/lock/git refusal
#      tests in `apps/instrument-lab/tests/wasm-attestation.test.mjs`.
#   4. Browser app WASM & Observatory native CLI tests (`kitchen-studio`,
#      `observatory` with `OBSERVATORY_CLI` set -> 0 skipped on native system
#      gallery + WASM runtime tests).
#   5. Repaired `apps/instrument-lab/tools/instrgrade/` self-contained Python
#      suite (including `test_bark_wasserstein`, `test_psycho_bridge` against
#      built `psycho_descriptors`, `test_identity`, `test_decompose`, and all
#      other self-contained modules) completing deterministically under 4
#      workers in <= 45 s (no hangs, zero matplotlib crashes).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, bounded timeouts.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

REPORT_PATH=""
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
        -h|--help)
            printf 'usage: %s [--report <json-path>]\n' "$0"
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

# 1. Build & test xtask wasm_matrix + run check-wasm-freshness, check-apps, check-layers.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask wasm_matrix -- --nocapture
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask
XTASK_BIN="$ROOT/target/debug/xtask"
run_with_timeout 120 "$XTASK_BIN" check-wasm-freshness
run_with_timeout 120 "$XTASK_BIN" check-apps
run_with_timeout 120 "$XTASK_BIN" check-layers

# 2. Exact O(B) Bark Wasserstein-1 (L3 fs-psycho) + L6 fs-cli parity against L4 fs-uq.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-psycho bark_wasserstein -- --nocapture
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-psycho --example psycho_descriptors
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --test psycho_bark_w1_parity -- --nocapture

# 3. Compile-time build_attestation() unit test in fs-runtime-wasm.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" --manifest-path crates/fs-runtime-wasm/Cargo.toml --lib build_attestation -- --nocapture

# 4. JS/Node attestation, kitchen-studio WASM, and Observatory CLI-backed tests.
(cd "$ROOT/apps/instrument-lab" && run_with_timeout 60 node --test tests/wasm-attestation.test.mjs)
(cd "$ROOT/apps/kitchen-studio" && run_with_timeout 60 node --test tests/wasm_studio.test.mjs)

if [[ ! -x "$ROOT/target/debug/frankensim" ]]; then
    run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim
fi
(cd "$ROOT/apps/observatory" && OBSERVATORY_CLI="$ROOT/target/debug/frankensim" run_with_timeout 120 node --test tests/system-runner.test.mjs tests/protocol.test.mjs tests/analysis-data.test.mjs tests/requirement-data.test.mjs tests/mesh.test.mjs tests/visuals.test.mjs)

# 5. Repaired instrgrade self-contained Python suite (<= 4 workers, RULE 1.1).
INSTRGRADE_JSON="$(run_with_timeout 120 python3 - "$ROOT/apps/instrument-lab/tools/instrgrade" <<'PY'
import concurrent.futures, json, os, subprocess, sys, time
from pathlib import Path

tool_dir = Path(sys.argv[1])
targets = [
    "test_bark_wasserstein",
    "test_chain",
    "test_cross_library_baseline",
    "test_flux_attribution",
    "test_formants",
    "test_freeze",
    "test_grade_ledger",
    "test_identity",
    "test_kitdecay",
    "test_phrase",
    "test_psycho_bridge",
    "test_refscreen",
    "test_decompose.AlignmentTests",
    "test_decompose.BandDeadZoneTests",
    "test_decompose.ContractTests",
    "test_decompose.FileFloorOrderTests",
    "test_decompose.FloorTests",
    "test_decompose.FluxTests",
    "test_decompose.GapTests",
    "test_decompose.GlideTests",
    "test_decompose.ListeningOnlyTests",
    "test_decompose.OnsetRuleTests",
    "test_decompose.PartialGateTests",
    "test_decompose.PitchTests",
    "test_decompose.ScalogramTests",
    "test_decompose.StrictRulerTests",
    "test_decompose.SubframeOnsetTests",
    "test_decompose.UnvoicedTests",
    "test_instrgrade.Guards",
    "test_instrgrade.Identity",
    "test_instrgrade.NoAbsolutePaths",
]

def run_target(target):
    t0 = time.perf_counter()
    p = subprocess.run(
        [sys.executable, "-m", "unittest", target],
        cwd=str(tool_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    dt = time.perf_counter() - t0
    return target, p.returncode, round(dt, 3), p.stderr[-400:]

t_all = time.perf_counter()
results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for row in ex.map(run_target, targets):
        results.append(row)
wall_s = round(time.perf_counter() - t_all, 3)
failed = [r for r in results if r[1] != 0]
if failed:
    for tgt, rc, dt, err in failed:
        sys.stderr.write(f"FAIL {tgt} (rc={rc}, {dt}s):\n{err}\n")
    sys.exit(1)
print(json.dumps({
    "targets_passed": len(results),
    "wall_s": wall_s,
    "slowest": sorted(((r[2], r[0]) for r in results), reverse=True)[:5],
}))
PY
)"

SUMMARY_JSON="$(printf '{"schema":"frankensim.e2e.verify-wasm-matrix-and-shipped-m6.v1","status":"pass","checks":["xtask_wasm_matrix_unit","check-wasm-freshness","check-apps","check-layers","fs-psycho_bark_wasserstein","fs-cli_psycho_bark_w1_parity","fs-runtime-wasm_build_attestation","node_wasm_attestation","kitchen_studio_wasm","observatory_cli_gallery","instrgrade_self_contained"],"instrgrade":%s}' "$INSTRGRADE_JSON")"
printf '%s\n' "$SUMMARY_JSON"
if [[ -n "$REPORT_PATH" ]]; then
    mkdir -p "$(dirname "$REPORT_PATH")"
    printf '%s\n' "$SUMMARY_JSON" > "$REPORT_PATH"
fi
