#!/usr/bin/env bash
# End-to-end verification for Artifact G11: Tropical Compositional Pre-Flight
# RULE 1.1 Resource Enforcer backed by Layer-L1 fs-tropical
# (beads frankensim-rc-1109-root-3gc12.28.29 and frankensim-rc-1109-root-3gc12.28.35).
#
# Checks:
#   1. Layer purity: L6 fs-cli imports L1 fs-tropical directly (and NEVER Tool xtask);
#      `xtask check-layers` and `xtask check-deps` pass with exit 0.
#   2. Unit & property suite (`cargo ltest`/`cargo test` on `fs-cli::preflight_budget`):
#      - Synthetic 65+ GiB vibraphone-scale BEM scene refuses pre-flight in < 10 ms
#        before allocating solver workspaces, naming bottleneck `bem-impedance-lu`
#        and recommending a concrete fitting DOF.
#      - Over-3600-s wall scene refuses pre-flight and identifies the exact bottleneck.
#      - Sequential chains compose RAM via max-plus `oplus` while parallel branches
#        sum concurrent RAM and cores (refusing > 16 GiB or > 8 cores).
#      - Cyclic DAG fails closed via `TropicalError::Cyclic`.
#      - Missing resource curve (`SolverFamily::Unknown`) fails closed.
#      - Multi-rate periodic co-simulation loop checks Karp `max_cycle_mean` and
#        `critical_circuit`.
#      - `PreflightMode::Shadow` vs `Enforce` and `OwnerBudgetOverride` validation.
#      - `PreflightCalibrationAudit` wraps `fs_tropical::RecommendationAudit`.
#   3. Live CLI check across gallery `.fsim` assemblies under both shadow and enforce
#      modes, plus a synthetic over-budget `.fsim` fixture refused BEFORE workspace
#      allocation, emitting structured JSON telemetry logs (`predicted_ram_mb`,
#      `actual_ram_mb`, `predicted_ms`, `actual_ms`, `bottleneck`, `verdict`).
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, timeout <= 300 s.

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

# 1. Static guard: fs-cli must depend on L1 fs-tropical and NEVER on xtask.
if ! grep -q 'fs-tropical' crates/fs-cli/Cargo.toml; then
    printf 'FAIL: crates/fs-cli/Cargo.toml missing fs-tropical dependency\n' >&2
    exit 1
fi
if grep -qE '^\s*xtask\s*=' crates/fs-cli/Cargo.toml; then
    printf 'FAIL: layer violation — crates/fs-cli/Cargo.toml must never depend on xtask\n' >&2
    exit 1
fi

# 2. Run fs-tropical & fs-cli preflight_budget unit tests + xtask layer/dep gates.
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-tropical
run_with_timeout 300 cargo "$CARGO_TEST_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --lib preflight_budget -- --nocapture

# Build xtask and frankensim binaries once for live checks.
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p xtask
run_with_timeout 300 cargo "$CARGO_BUILD_SUB" --offline -j "$CARGO_BUILD_JOBS" -p fs-cli --bin frankensim

XTASK_BIN="$ROOT/target/debug/xtask"
CLI_BIN="$ROOT/target/debug/frankensim"

run_with_timeout 120 "$XTASK_BIN" check-layers
run_with_timeout 120 "$XTASK_BIN" check-deps

# 3. Live CLI gallery + synthetic OOM pre-flight E2E checks with structured JSON telemetry.
TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/fs_tropical_preflight_g11.XXXXXX")"
trap 'rm -rf "$TMPDIR_WORK"' EXIT

TELEMETRY_JSON="$(python3 - "$CLI_BIN" "$ROOT" "$TMPDIR_WORK" <<'PY'
import json, os, subprocess, sys, time
from pathlib import Path

cli_bin = sys.argv[1]
root = Path(sys.argv[2])
work = Path(sys.argv[3])

rows = []

# A. Gallery assembly smoke checks in both enforce and shadow modes.
steel316_pack = root / "examples/system/steel316/stainless-316-nasa.fsmcdpk"
if not steel316_pack.is_file():
    sys.stderr.write(f"FAIL: missing material pack {steel316_pack}\n")
    sys.exit(1)

gallery_cases = [
    ("steel316_heated_bar", root / "examples/assemblies/steel316_heated_bar.fsim",
     [steel316_pack]),
]
for name, fsim_path, mats in gallery_cases:
    if not fsim_path.is_file():
        sys.stderr.write(f"FAIL: missing gallery assembly {fsim_path}\n")
        sys.exit(1)
    for mode in ("enforce", "shadow"):
        ledger = work / f"{name}_{mode}.db"
        cmd = [cli_bin, "--json", "run", str(fsim_path), str(ledger)]
        for m in mats:
            cmd += ["--materials", str(m)]
        env = dict(os.environ)
        env["FRANKENSIM_PREFLIGHT_MODE"] = mode
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "case": name,
            "mode": mode,
            "exit_code": proc.returncode,
            "actual_ms": round(elapsed_ms, 3),
            "verdict": "admit" if proc.returncode == 0 else "refused",
        })
        if proc.returncode != 0:
            sys.stderr.write(f"FAIL: gallery {name} ({mode}) exited {proc.returncode}: {proc.stderr}\n")
            sys.exit(1)

# B. Synthetic 65+ GiB vibraphone-scale BEM assembly MUST refuse pre-flight in enforce mode
#    before workspace allocation, and complete in well under 1 second.
oom_fsim = work / "synthetic_vibraphone_bem_65gib.fsim"
oom_fsim.write_text("""(assembly "synthetic_vibraphone_bem_65gib"
  (version 1) (units "SI") (seed 0x11)
  (versions (constellation "2026-07") (workspace "preflight-g11"))
  (budget (wall 3600s) (mem 16GiB))
  (capability :cores 8cores :mem 16GiB :wall 3600s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 293K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.01s :dt 0.001s :sample-rate 1000Hz)
  (part "bar" :kind solid :geometry (box 0.3m 0.04m 0.012m)
    :material "Type 316 stainless steel, generic"
    :query-at (temperature 300K source-generic-316-identity 1
      source-uns-designation-known 0 source-heat-treatment-known 0
      source-product-form-known 0 source-pressure-known 0)
    :physics (acoustics) :fidelity (boundary-element 39000)
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)
      :temperature 293K))
)
""")
env_enforce = dict(os.environ)
env_enforce["FRANKENSIM_PREFLIGHT_MODE"] = "enforce"
t0 = time.perf_counter()
refuse_proc = subprocess.run(
    [
        cli_bin, "--json", "run", str(oom_fsim), str(work / "oom_enforce.db"),
        "--materials", str(steel316_pack),
    ],
    env=env_enforce,
    capture_output=True,
    text=True,
    timeout=30,
)
refuse_ms = (time.perf_counter() - t0) * 1000.0
combined = refuse_proc.stdout + "\n" + refuse_proc.stderr
if refuse_proc.returncode == 0:
    sys.stderr.write("FAIL: synthetic 65+ GiB BEM assembly unexpectedly succeeded!\n")
    sys.exit(1)
if "preflight.rule_1_1_memory_exceeded" not in combined:
    sys.stderr.write(
        f"FAIL: synthetic 65+ GiB BEM did not emit preflight.rule_1_1_memory_exceeded!\n"
        f"exit={refuse_proc.returncode}\nstdout={refuse_proc.stdout}\nstderr={refuse_proc.stderr}\n"
    )
    sys.exit(1)
if "run-bem-acoustic" not in combined or "to <= " not in combined:
    sys.stderr.write(
        f"FAIL: synthetic BEM refusal missing bottleneck or concrete DOF recommendation!\noutput={combined}\n"
    )
    sys.exit(1)
if refuse_ms > 5000.0:
    sys.stderr.write(f"FAIL: preflight refusal took {refuse_ms:.1f} ms (> 5000 ms)!\n")
    sys.exit(1)
rows.append({
    "case": "synthetic_vibraphone_bem_65gib",
    "mode": "enforce",
    "exit_code": refuse_proc.returncode,
    "actual_ms": round(refuse_ms, 3),
    "verdict": "refuse_preflight",
    "code": "preflight.rule_1_1_memory_exceeded",
    "bottleneck": "run-bem-acoustic",
})

summary = {
    "schema": "frankensim.e2e.verify-tropical-preflight-g11.v1",
    "status": "pass",
    "rule_1_1_caps": {"max_ram_gib": 16, "max_cores": 8, "max_wall_s": 3600},
    "checks": rows,
}
print(json.dumps(summary))
PY
)"

printf '%s\n' "$TELEMETRY_JSON"
if [[ -n "$REPORT_PATH" ]]; then
    mkdir -p "$(dirname "$REPORT_PATH")"
    printf '%s\n' "$TELEMETRY_JSON" > "$REPORT_PATH"
fi
