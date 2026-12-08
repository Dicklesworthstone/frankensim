#!/usr/bin/env bash
# End-to-end no-mock robotics referee verification runner
# (bead frankensim-mujoco-robotics-k6d9k.40).
#
# Runs Workloads Q (12-actuated / 18-DoF quadruped on rough heightfield),
# H (29-actuated / 35-DoF welded 33.34014202 kg Unitree G1), the 5-scenario
# interior hazard mini-deck, D2 replay + mid-run snapshot/resume determinism,
# and JSONL receipt validation.
#
# Repository policy invariants:
# - RULE 1: never calls any file-deletion command; every run writes into a fresh
#   mktemp directory under ARTIFACT_DIR (default: target/robotics-referee).
# - RULE 1.1: bounds execution with timeout (<= 1800 s, single-job -j 1, <= 8
#   threads, <= 16 GiB RAM budget discipline).
# - RULE 3: release / repo-level quality gates run exclusively via `dsr`
#   (`dsr quality --tool frankensim`) and `xtask check-all`.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

DEFAULT_ARTIFACT_BASE="${REPO_ROOT}/target/robotics-referee"
ARTIFACT_DIR="${ARTIFACT_DIR:-${DEFAULT_ARTIFACT_BASE}}"
TIMEOUT_SECONDS="${ROBOTICS_REFEREE_TIMEOUT_S:-1800}"
CARGO_JOBS="${ROBOTICS_REFEREE_JOBS:-1}"
CARGO_PROFILE_FLAG="${ROBOTICS_REFEREE_PROFILE_FLAG:-}"
USE_RCH="${ROBOTICS_REFEREE_USE_RCH:-auto}"
REFEREE_BIN="${ROBOTICS_REFEREE_BIN:-}"

# Clamp wall-time ceiling to 3600 s per AGENTS.md RULE 1.1.
if (( TIMEOUT_SECONDS <= 0 || TIMEOUT_SECONDS > 3600 )); then
    echo "error: ROBOTICS_REFEREE_TIMEOUT_S must be in 1..=3600 (got ${TIMEOUT_SECONDS})" >&2
    exit 2
fi

SCENARIOS=(
    "e2e_workload_q_quadruped_12dof_rough_heightfield"
    "e2e_workload_h_humanoid_29dof_g1_welded"
    "e2e_interior_hazard_mini_deck"
    "e2e_d2_determinism_replay_and_snapshot_resume"
    "e2e_jsonl_receipt_format_and_bounds"
)

POLICY_CHECKS="layers,dependency-policy,contracts,unsafe-capsules,powi-determinism,doc-facts,schema-policy"

usage() {
    cat <<'EOF'
Usage: scripts/e2e/robotics_referee.sh [OPTIONS]

Options:
  --list               Print referee test scenarios and exit 0.
  --check, --self-test Run fast schema + determinism validation only.
  --run                Run the full no-mock robotics referee suite (default).
  --policy             Also run xtask check-all policy gates (layers,
                       dependency-policy, contracts, unsafe-capsules,
                       powi-determinism, doc-facts, schema-policy).
  --release            Build/run the referee binary with --release for true
                       wall-clock >= 0.2x realtime_factor measurement.
  --retain             Print retained receipt/artifact directory path clearly
                       (artifacts are always retained; this script never deletes).
  -h, --help           Show this help text.

Environment overrides:
  ARTIFACT_DIR                    Base directory for run.XXXXXX outputs
                                  (default: <repo>/target/robotics-referee).
  FRANKENSIM_REFEREE_RECEIPT      Explicit JSONL receipt file path
                                  (default: <run_dir>/receipt.jsonl).
  ROBOTICS_REFEREE_BIN            Prebuilt fs-runtime robotics_referee test binary
                                  (skips cargo compilation when executable).
  ROBOTICS_REFEREE_USE_RCH        auto | 1 | 0 (default: auto; honors
                                  RCH_REQUIRE_REMOTE=1 when rch is installed).
  ROBOTICS_REFEREE_TIMEOUT_S      Wall-clock timeout in seconds (1..=3600, default 1800).
  ROBOTICS_REFEREE_JOBS           Cargo -j parallelism (default: 1, max 8 per RULE 1.1).

Repository-level quality gate (RULE 3):
  dsr quality --tool frankensim
EOF
}

run_with_timeout() {
    if command -v timeout >/dev/null 2>&1; then
        timeout "${TIMEOUT_SECONDS}" "$@"
    elif command -v gtimeout >/dev/null 2>&1; then
        gtimeout "${TIMEOUT_SECONDS}" "$@"
    else
        echo "warning: timeout/gtimeout not found in PATH; running without external timeout wrapper" >&2
        "$@"
    fi
}

should_use_rch() {
    case "${USE_RCH}" in
        1|true|yes)
            return 0
            ;;
        0|false|no)
            return 1
            ;;
        auto)
            if [[ "${RCH_REQUIRE_REMOTE:-0}" == "1" ]] && command -v rch >/dev/null 2>&1; then
                return 0
            fi
            return 1
            ;;
        *)
            echo "error: invalid ROBOTICS_REFEREE_USE_RCH='${USE_RCH}' (expected auto|1|0)" >&2
            exit 2
            ;;
    esac
}

validate_receipt_jsonl() {
    local receipt_path="$1"
    local min_records="$2"
    python3 - "${receipt_path}" "${min_records}" <<'PY'
import json
import math
import sys

path = sys.argv[1]
min_records = int(sys.argv[2])

required_keys = [
    "schema_version",
    "commit_hash",
    "machine_fingerprint",
    "build_profile",
    "scenario",
    "timestep_s",
    "steps",
    "max_active_contacts",
    "contact_cap",
    "max_kkt_residual",
    "max_abs_energy_residual_j",
    "dissipated_j",
    "numerical_loss_j",
    "source_j",
    "max_fwdinv_residual",
    "warm_heap_allocs_per_step",
    "wall_time_s",
    "sim_time_s",
    "realtime_factor",
    "meets_rt_target_0_2x",
    "roofline_summary",
    "state_blake3",
    "sensor_blake3",
    "ledger_blake3",
    "replay_bit_exact",
    "snapshot_resume_bit_exact",
    "emerged_quantities",
    "repro_command",
]

numeric_keys = [
    "timestep_s",
    "max_kkt_residual",
    "max_abs_energy_residual_j",
    "dissipated_j",
    "numerical_loss_j",
    "source_j",
    "max_fwdinv_residual",
    "wall_time_s",
    "sim_time_s",
    "realtime_factor",
]

with open(path, "r", encoding="utf-8") as fh:
    lines = [ln.rstrip("\n") for ln in fh if ln.strip()]

if len(lines) < min_records:
    raise SystemExit(
        f"FAIL: expected at least {min_records} JSONL receipt record(s) in {path}, got {len(lines)}"
    )

scenarios = []
for idx, line in enumerate(lines, start=1):
    try:
        rec = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite {c}")))
    except Exception as exc:
        raise SystemExit(f"FAIL: invalid JSON on line {idx} of {path}: {exc}") from exc

    missing = [k for k in required_keys if k not in rec]
    if missing:
        raise SystemExit(f"FAIL: line {idx} missing keys: {missing}")

    if rec["schema_version"] != "frankensim.robotics.referee.v1":
        raise SystemExit(f"FAIL: line {idx} unexpected schema_version={rec['schema_version']!r}")

    if rec["build_profile"] not in ("debug", "release"):
        raise SystemExit(f"FAIL: line {idx} invalid build_profile={rec['build_profile']!r}")

    for k in numeric_keys:
        val = rec[k]
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            raise SystemExit(f"FAIL: line {idx} non-finite numeric field {k}={val!r}")

    if rec["max_active_contacts"] > rec["contact_cap"]:
        raise SystemExit(
            f"FAIL: line {idx} contact cap exceeded: {rec['max_active_contacts']} > {rec['contact_cap']}"
        )
    if rec["max_kkt_residual"] > 1.0e-6:
        raise SystemExit(f"FAIL: line {idx} KKT residual > 1e-6: {rec['max_kkt_residual']:.3e}")
    if rec["max_abs_energy_residual_j"] > 1.0e-10:
        raise SystemExit(
            f"FAIL: line {idx} energy residual > 1e-10 J: {rec['max_abs_energy_residual_j']:.3e}"
        )
    if rec["max_fwdinv_residual"] > 1.0e-10:
        raise SystemExit(
            f"FAIL: line {idx} fwdinv residual > 1e-10: {rec['max_fwdinv_residual']:.3e}"
        )
    if rec["warm_heap_allocs_per_step"] != 0:
        raise SystemExit(
            f"FAIL: line {idx} warm_heap_allocs_per_step != 0: {rec['warm_heap_allocs_per_step']}"
        )
    for hk in ("state_blake3", "sensor_blake3", "ledger_blake3"):
        hv = rec[hk]
        if not isinstance(hv, str) or len(hv) != 64 or any(c not in "0123456789abcdef" for c in hv):
            raise SystemExit(f"FAIL: line {idx} malformed {hk}={hv!r}")
    if not rec["replay_bit_exact"] or not rec["snapshot_resume_bit_exact"]:
        raise SystemExit(f"FAIL: line {idx} determinism flag is false")

    rf = rec["roofline_summary"]
    if not isinstance(rf, dict) or rf.get("schema") != "frankensim.roofline.pipeline-attribution.v1":
        raise SystemExit(f"FAIL: line {idx} missing/invalid roofline_summary")

    eq = rec["emerged_quantities"]
    if not isinstance(eq, dict) or not eq:
        raise SystemExit(f"FAIL: line {idx} emerged_quantities must be non-empty object")
    for ek, ev in eq.items():
        if not isinstance(ev, (int, float)) or not math.isfinite(ev):
            raise SystemExit(f"FAIL: line {idx} non-finite emerged quantity {ek}={ev!r}")

    scenarios.append(
        f"{rec['scenario']} [{rec['build_profile']}] steps={rec['steps']} "
        f"contacts={rec['max_active_contacts']}/{rec['contact_cap']} "
        f"kkt={rec['max_kkt_residual']:.2e} eres={rec['max_abs_energy_residual_j']:.2e} "
        f"fwdinv={rec['max_fwdinv_residual']:.2e} rt={rec['realtime_factor']:.3f}x "
        f"meets_0.2x={rec['meets_rt_target_0_2x']}"
    )

print(f"OK: validated {len(lines)} JSONL receipt record(s) in {path}")
for item in scenarios:
    print(f"  - {item}")
PY
}

MODE="run"
RUN_POLICY=0
RETAIN_BANNER=0

while (( $# > 0 )); do
    case "$1" in
        --list)
            MODE="list"
            shift
            ;;
        --check|--self-test)
            MODE="check"
            shift
            ;;
        --run)
            MODE="run"
            shift
            ;;
        --policy)
            RUN_POLICY=1
            shift
            ;;
        --release)
            CARGO_PROFILE_FLAG="--release"
            shift
            ;;
        --retain)
            RETAIN_BANNER=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${MODE}" == "list" ]]; then
    echo "FrankenSim Robotics Referee Scenarios (crates/fs-runtime/tests/robotics_referee.rs):"
    for sc in "${SCENARIOS[@]}"; do
        echo "  - ${sc}"
    done
    echo "Optional policy checks (--policy): ${POLICY_CHECKS}"
    echo "Repo-level quality gate (RULE 3): dsr quality --tool frankensim"
    exit 0
fi

if (( CARGO_JOBS <= 0 || CARGO_JOBS > 8 )); then
    echo "error: ROBOTICS_REFEREE_JOBS must be in 1..=8 per RULE 1.1 (got ${CARGO_JOBS})" >&2
    exit 2
fi

mkdir -p "${ARTIFACT_DIR}"
RUN_DIR="$(mktemp -d "${ARTIFACT_DIR}/run.XXXXXX")"
RECEIPT_PATH="${FRANKENSIM_REFEREE_RECEIPT:-${RUN_DIR}/receipt.jsonl}"
LOG_PATH="${RUN_DIR}/test.log"

COMMIT_HASH="working-tree"
if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --short=12 HEAD >/dev/null 2>&1; then
    COMMIT_HASH="$(git -C "${REPO_ROOT}" rev-parse --short=12 HEAD)"
fi

export FRANKENSIM_REFEREE_RECEIPT="${RECEIPT_PATH}"
export FRANKENSIM_COMMIT_HASH="${COMMIT_HASH}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"

echo "[robotics_referee] mode=${MODE} commit=${COMMIT_HASH} run_dir=${RUN_DIR}"
echo "[robotics_referee] receipt=${RECEIPT_PATH}"

TEST_ARGS=("--test-threads=1" "--nocapture")
MIN_RECORDS=4
if [[ "${MODE}" == "check" ]]; then
    TEST_ARGS=("e2e_jsonl_receipt_format_and_bounds" "--exact" "--test-threads=1" "--nocapture")
    MIN_RECORDS=0
fi

if [[ -n "${REFEREE_BIN}" ]]; then
    if [[ ! -x "${REFEREE_BIN}" ]]; then
        echo "error: ROBOTICS_REFEREE_BIN is not executable: ${REFEREE_BIN}" >&2
        exit 2
    fi
    echo "[robotics_referee] executing prebuilt binary: ${REFEREE_BIN}"
    run_with_timeout "${REFEREE_BIN}" "${TEST_ARGS[@]}" 2>&1 | tee "${LOG_PATH}"
else
    CARGO_CMD=(
        cargo test
        -j "${CARGO_JOBS}"
        --no-fail-fast
        -p fs-runtime
        --test robotics_referee
    )
    if [[ -n "${CARGO_PROFILE_FLAG}" ]]; then
        CARGO_CMD+=("${CARGO_PROFILE_FLAG}")
    fi
    CARGO_CMD+=("--" "${TEST_ARGS[@]}")

    if should_use_rch; then
        echo "[robotics_referee] executing via rch remote worker (timeout=${TIMEOUT_SECONDS}s, -j ${CARGO_JOBS})"
        (
            cd "${REPO_ROOT}"
            run_with_timeout env RCH_REQUIRE_REMOTE=1 rch exec -- "${CARGO_CMD[@]}"
        ) 2>&1 | tee "${LOG_PATH}"
    else
        echo "[robotics_referee] executing cargo test (timeout=${TIMEOUT_SECONDS}s, -j ${CARGO_JOBS})"
        (
            cd "${REPO_ROOT}"
            run_with_timeout "${CARGO_CMD[@]}"
        ) 2>&1 | tee "${LOG_PATH}"
    fi
fi

if (( MIN_RECORDS > 0 )); then
    if [[ ! -f "${RECEIPT_PATH}" ]]; then
        echo "error: expected JSONL receipt file was not produced at ${RECEIPT_PATH}" >&2
        echo "note: when running under rch exec remote workers, copy receipt.jsonl or run prebuilt binary via ROBOTICS_REFEREE_BIN" >&2
        exit 1
    fi
    validate_receipt_jsonl "${RECEIPT_PATH}" "${MIN_RECORDS}"
else
    echo "[robotics_referee] self-test passed (schema & codec check verified)."
fi

if (( RUN_POLICY == 1 )); then
    POLICY_LOG="${RUN_DIR}/xtask_policy.log"
    POLICY_CMD=(cargo run -j "${CARGO_JOBS}" -p xtask -- check-all --only "${POLICY_CHECKS}")
    echo "[robotics_referee] running xtask policy checks: ${POLICY_CHECKS}"
    if should_use_rch; then
        (
            cd "${REPO_ROOT}"
            run_with_timeout env RCH_REQUIRE_REMOTE=1 rch exec -- "${POLICY_CMD[@]}"
        ) 2>&1 | tee "${POLICY_LOG}"
    else
        (
            cd "${REPO_ROOT}"
            run_with_timeout "${POLICY_CMD[@]}"
        ) 2>&1 | tee "${POLICY_LOG}"
    fi
fi

if (( RETAIN_BANNER == 1 )); then
    echo "RETAINED_RUN_DIR=${RUN_DIR}"
    echo "RETAINED_RECEIPT=${RECEIPT_PATH}"
    echo "RETAINED_LOG=${LOG_PATH}"
fi
echo "[robotics_referee] done. For full release/quality gate run: dsr quality --tool frankensim"
