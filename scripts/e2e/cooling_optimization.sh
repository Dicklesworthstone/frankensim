#!/usr/bin/env bash
#
# cooling_optimization.sh — no-mock end-to-end acceptance lane covering
# preflight, compare, multi-scenario operating-envelope robust DOE with
# exact split/resume parity, guarded minimax DFO fallback, GoodhartGuard,
# Wasserstein DRO-CVaR UQ, DecisionCard --explain-level, and offline
# replay-audit (beads frankensim-extreal-program-f85xj.6.14.{2,3,4}).
#
# Usage:
#   scripts/e2e/cooling_optimization.sh [--list|--check|--self-test|--run|--negative|--replay]
#
# Resource envelope (AGENTS.md RULE 1.1): <= 16 GiB RAM, <= 8 cores, timeout <= 600 s.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COMMAND="${1:---run}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${REPO_ROOT}/target/cooling-optimization}"
BINARY="${FRANKENSIM_BIN:-}"

if [ -z "${BINARY}" ]; then
  if [ -n "${CARGO_TARGET_DIR:-}" ] && [ -x "${CARGO_TARGET_DIR}/debug/frankensim" ]; then
    BINARY="${CARGO_TARGET_DIR}/debug/frankensim"
  elif [ -x "${REPO_ROOT}/target/debug/frankensim" ]; then
    BINARY="${REPO_ROOT}/target/debug/frankensim"
  elif command -v frankensim >/dev/null 2>&1; then
    BINARY="$(command -v frankensim)"
  fi
fi

run_with_timeout() {
  local secs="$1"
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout "${secs}" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout "${secs}" "$@"
  else
    "$@"
  fi
}

log_json() {
  local event="$1"
  local status="$2"
  local detail="$3"
  printf '{"ts":"%s","event":"%s","status":"%s","detail":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${event}" "${status}" "${detail}"
}

extract_json_str() {
  local file="$1"
  local key="$2"
  grep -oE "\"${key}\":\"[^\"]+\"" "${file}" | head -n 1 | sed -E "s/^\"${key}\":\"(.*)\"\$/\1/"
}

case "${COMMAND}" in
  --list)
    printf "cooling_optimization::preflight_and_hostile_refusals\n"
    printf "cooling_optimization::compare_replay_audit_and_decision_card\n"
    printf "cooling_optimization::multi_scenario_doe_robust_ranking_and_split_resume_parity\n"
    printf "cooling_optimization::multi_scenario_guarded_auto_dfo_minimax\n"
    printf "cooling_optimization::uq_wasserstein_dro_cvar_and_l2_card\n"
    exit 0
    ;;
  --check|--self-test)
    if [ -n "${BINARY}" ] && [ -x "${BINARY}" ]; then
      log_json "self_test" "ok" "frankensim binary is available"
      exit 0
    fi
    log_json "self_test" "failed" "frankensim binary is unavailable"
    exit 1
    ;;
  --run|--negative|--replay)
    if [ -z "${BINARY}" ] || [ ! -x "${BINARY}" ]; then
      log_json "run_start" "failed" "frankensim binary is unavailable"
      exit 1
    fi
    BINARY="$(cd "$(dirname "${BINARY}")" && pwd)/$(basename "${BINARY}")"
    mkdir -p "${ARTIFACT_DIR}"
    ARTIFACT_DIR="$(cd "${ARTIFACT_DIR}" && pwd)"
    RUN_DIR="$(mktemp -d "${ARTIFACT_DIR}/run.XXXXXX")"

    ASM="${REPO_ROOT}/examples/assemblies/forced_oscillator.fsim"
    PACK="${REPO_ROOT}/examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"

    # 1. Hostile / negative drills (preflight cap refusal + multi-scenario admission refusals).
    log_json "hostile_drills" "started" "checking RULE 1.1 preflight cap and multi-scenario admission refusals"
    set +e
    run_with_timeout 60 "${BINARY}" --json preflight --memory-mib 65536 --threads 2 --wall-s 60 \
      > "${RUN_DIR}/preflight_refuse.json" 2> "${RUN_DIR}/preflight_refuse.err"
    pf_rc=$?
    set -e
    test "${pf_rc}" -eq 6
    grep -q '"ok":false' "${RUN_DIR}/preflight_refuse.err"
    grep -q 'preflight.rule_1_1_memory_exceeded' "${RUN_DIR}/preflight_refuse.err"

    cat > "${RUN_DIR}/bad_adjoint_scenarios.fsim" <<FSIM
(assembly-study "bad_adjoint_multi_scenario"
  (units si)
  (seed 0x614401)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 10))
  (capability (allow "fs-system") (allow "fs-adjoint") (allow "fs-dfo"))
  (model :assembly "${ASM}" :materials ("${PACK}") :interfaces () :analysis transient)
  (kind design)
  (variables
    (var "stiffness" :target (joint "spring_damper" "stiffness") :initial 200N/m :bounds (100N/m 500N/m)))
  (scenario "nominal_load" (set :target (source "load") :value 10N))
  (scenario "surge_load" (set :target (source "load") :value 25N))
  (objective :probe "mass_pos" :stat max :sense minimize)
  (optimizer :method adjoint :max-iters 4)
)
FSIM
    set +e
    run_with_timeout 60 "${BINARY}" --json study "${RUN_DIR}/bad_adjoint_scenarios.fsim" "${RUN_DIR}/bad_adj.db" \
      > "${RUN_DIR}/bad_adj.json" 2> "${RUN_DIR}/bad_adj.err"
    adj_rc=$?
    set -e
    test "${adj_rc}" -eq 4
    grep -q 'cli-assembly-study-admit' "${RUN_DIR}/bad_adj.err"

    sed 's/:value 25N/:value 25K/' "${RUN_DIR}/bad_adjoint_scenarios.fsim" \
      | sed 's/:method adjoint/:method dfo/' > "${RUN_DIR}/bad_unit_scenarios.fsim"
    set +e
    run_with_timeout 60 "${BINARY}" --json study "${RUN_DIR}/bad_unit_scenarios.fsim" "${RUN_DIR}/bad_unit.db" \
      > "${RUN_DIR}/bad_unit.json" 2> "${RUN_DIR}/bad_unit.err"
    unit_rc=$?
    set -e
    test "${unit_rc}" -eq 4
    grep -q 'dimensions do not match' "${RUN_DIR}/bad_unit.err"

    if [ "${COMMAND}" = "--negative" ]; then
      log_json "run_terminal" "pass" "all hostile preflight and multi-scenario admission refusals passed"
      exit 0
    fi

    # 2. Live host preflight admission.
    log_json "preflight" "started" "verifying live host preflight admission"
    run_with_timeout 60 "${BINARY}" --json preflight --memory-mib 1024 --threads 2 --wall-s 120 \
      > "${RUN_DIR}/preflight_ok.json"
    grep -q '"ok":true' "${RUN_DIR}/preflight_ok.json"
    grep -q '"admitted":{' "${RUN_DIR}/preflight_ok.json"

    # 3. Live heatsink fan-speed compare (0.7 vs 0.9 speed-ratio) + replay-audit + assembly L2 DecisionCard.
    log_json "compare_and_card" "started" "running heatsink-fan 0.7 vs 0.9 compare, replay-audit, and assembly L2 DecisionCard"
    HS_FSIM="${REPO_ROOT}/examples/heatsink-fan/heatsink-fan.fsim"
    HS_STL="${REPO_ROOT}/examples/heatsink-fan/heatsink.stl"
    HS_PACK="${REPO_ROOT}/data/reference-project/aa6061.fsmcdpk"
    sed 's/:speed-ratio 0.7/:speed-ratio 0.9/' "${HS_FSIM}" > "${RUN_DIR}/heatsink-fan-0p9.fsim"
    CMP_DB="${RUN_DIR}/heatsink_compare.db"
    run_with_timeout 120 "${BINARY}" --json import "${HS_FSIM}" "${HS_STL}" "${CMP_DB}" --unit m --max-hole-edges 0 \
      > "${RUN_DIR}/hs_imp_a.json"
    run_with_timeout 120 "${BINARY}" --json run "${HS_FSIM}" "${CMP_DB}" --materials "${HS_PACK}" \
      > "${RUN_DIR}/hs_run_a.json"
    run_with_timeout 120 "${BINARY}" --json import "${RUN_DIR}/heatsink-fan-0p9.fsim" "${HS_STL}" "${CMP_DB}" --unit m --max-hole-edges 0 \
      > "${RUN_DIR}/hs_imp_b.json"
    run_with_timeout 120 "${BINARY}" --json run "${RUN_DIR}/heatsink-fan-0p9.fsim" "${CMP_DB}" --materials "${HS_PACK}" \
      > "${RUN_DIR}/hs_run_b.json"
    RUN_A="$(extract_json_str "${RUN_DIR}/hs_run_a.json" "run")"
    RUN_B="$(extract_json_str "${RUN_DIR}/hs_run_b.json" "run")"
    test -n "${RUN_A}" && test -n "${RUN_B}" && test "${RUN_A}" != "${RUN_B}"

    run_with_timeout 60 "${BINARY}" --json compare "${RUN_A}" "${RUN_B}" "${CMP_DB}" \
      > "${RUN_DIR}/compare.json"
    grep -q '"command":"compare"' "${RUN_DIR}/compare.json"
    grep -q '"temperature-max"' "${RUN_DIR}/compare.json"
    grep -q '"pressure-drop"' "${RUN_DIR}/compare.json"
    run_with_timeout 60 "${BINARY}" --json replay-audit "${CMP_DB}" "${CMP_DB}" \
      > "${RUN_DIR}/replay_audit.json"
    grep -q '"clean":true' "${RUN_DIR}/replay_audit.json"

    ASM_DB="${RUN_DIR}/assembly_card.db"
    run_with_timeout 120 "${BINARY}" --json run "${ASM}" "${ASM_DB}" --materials "${PACK}" \
      > "${RUN_DIR}/asm_run.json"
    ASM_RUN="$(extract_json_str "${RUN_DIR}/asm_run.json" "run")"
    test -n "${ASM_RUN}"
    run_with_timeout 60 "${BINARY}" --json explain "${ASM_RUN}" "${ASM_DB}" --explain-level 2 \
      > "${RUN_DIR}/explain_l2.json"
    grep -q '"schema":"frankensim.report.decision-card.v1"' "${RUN_DIR}/explain_l2.json"
    grep -q '"recommended_action":' "${RUN_DIR}/explain_l2.json"
    grep -q '"ldfi_cutsets":' "${RUN_DIR}/explain_l2.json"

    # 4. Multi-scenario robust DOE sweep + bit-identical split --budget/--resume parity.
    log_json "multi_scenario_doe" "started" "running 2-scenario robust DOE sweep unbroken vs split+resume"
    cat > "${RUN_DIR}/doe_robust.fsim" <<FSIM
(assembly-study "e2e_multi_scenario_robust_doe"
  (units si)
  (seed 0x614402)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 12))
  (capability (allow "fs-system") (allow "fs-uq"))
  (model :assembly "${ASM}" :materials ("${PACK}") :interfaces () :analysis transient)
  (kind design)
  (variables
    (var "stiffness" :target (joint "spring_damper" "stiffness") :initial 200N/m :bounds (100N/m 500N/m)))
  (scenario "nominal_load" (set :target (source "load") :value 10N))
  (scenario "surge_load" (set :target (source "load") :value 25N))
  (objective :probe "mass_pos" :stat max :sense minimize)
  (constraint "surge_vel_cap" :probe "mass_vel" :stat max :relation at-most :limit 0.55m/s)
  (optimizer :method doe :max-iters 4)
)
FSIM
    run_with_timeout 180 "${BINARY}" --json study "${RUN_DIR}/doe_robust.fsim" "${RUN_DIR}/doe_full.db" \
      > "${RUN_DIR}/doe_full.json"
    grep -q '"solver_used":"fs-uq-lhs-doe"' "${RUN_DIR}/doe_full.json"
    grep -q '"iterations_completed":4' "${RUN_DIR}/doe_full.json"
    grep -q '"evaluations_used":8' "${RUN_DIR}/doe_full.json"
    grep -q '"worst_scenario":"surge_load"' "${RUN_DIR}/doe_full.json"
    grep -q '"goodhart_guard":{' "${RUN_DIR}/doe_full.json"
    grep -q '"doe_ranking":\[' "${RUN_DIR}/doe_full.json"
    FULL_TRACE="$(extract_json_str "${RUN_DIR}/doe_full.json" "trace_hash")"
    test -n "${FULL_TRACE}"

    run_with_timeout 180 "${BINARY}" --json study "${RUN_DIR}/doe_robust.fsim" "${RUN_DIR}/doe_split.db" --budget 2 \
      > "${RUN_DIR}/doe_split_1.json"
    grep -q '"status":"paused"' "${RUN_DIR}/doe_split_1.json"
    grep -q '"evaluations_used":4' "${RUN_DIR}/doe_split_1.json"
    SPLIT_RUN="$(extract_json_str "${RUN_DIR}/doe_split_1.json" "run")"
    run_with_timeout 180 "${BINARY}" --json study --resume "${SPLIT_RUN}" "${RUN_DIR}/doe_split.db" \
      > "${RUN_DIR}/doe_split_2.json"
    grep -q '"status":"completed"' "${RUN_DIR}/doe_split_2.json"
    grep -q '"evaluations_used":8' "${RUN_DIR}/doe_split_2.json"
    SPLIT_TRACE="$(extract_json_str "${RUN_DIR}/doe_split_2.json" "trace_hash")"
    test "${FULL_TRACE}" = "${SPLIT_TRACE}"

    # 5. Multi-scenario guarded :method auto -> DFO minimax fallback.
    log_json "multi_scenario_dfo" "started" "running 2-scenario guarded :method auto -> DFO minimax optimization"
    sed 's/e2e_multi_scenario_robust_doe/e2e_multi_scenario_guarded_dfo/' "${RUN_DIR}/doe_robust.fsim" \
      | sed 's/(allow "fs-uq")/(allow "fs-adjoint") (allow "fs-dfo")/' \
      | sed 's/:method doe :max-iters 4/:method auto :max-iters 4/' \
      | sed 's/(max-evals 12)/(max-evals 10)/' > "${RUN_DIR}/dfo_robust.fsim"
    run_with_timeout 180 "${BINARY}" --json study "${RUN_DIR}/dfo_robust.fsim" "${RUN_DIR}/dfo_robust.db" \
      > "${RUN_DIR}/dfo_robust.json"
    grep -q '"solver_used":"fs-dfo-nelder-mead"' "${RUN_DIR}/dfo_robust.json"
    grep -q 'nonsmooth across declared scenarios' "${RUN_DIR}/dfo_robust.json"
    grep -q '"worst_scenario":"surge_load"' "${RUN_DIR}/dfo_robust.json"
    grep -q '"goodhart_guard":{' "${RUN_DIR}/dfo_robust.json"

    # 6. Empirical UQ with Wasserstein DRO-CVaR (:dro-radius 0.02) + DecisionCard L2 projection.
    log_json "uq_dro_cvar" "started" "running empirical UQ with Wasserstein DRO-CVaR and L2 DecisionCard"
    sed "s|../assemblies/|${REPO_ROOT}/examples/assemblies/|g" "${REPO_ROOT}/examples/studies/srm1453_slab_uq.fsim" \
      | sed 's/srm1453_slab_uq/e2e_srm1453_dro_cvar/' \
      | sed 's/:method anytime-pass-prob/:method lhs :dro-radius 0.02/' \
      | sed 's/:samples 128/:samples 8/' \
      | sed 's/(max-evals 128)/(max-evals 16)/' > "${RUN_DIR}/uq_dro.fsim"
    run_with_timeout 180 "${BINARY}" --json study "${RUN_DIR}/uq_dro.fsim" "${RUN_DIR}/uq_dro.db" \
      > "${RUN_DIR}/uq_dro.json"
    grep -q '"dro_cvar":{' "${RUN_DIR}/uq_dro.json"
    grep -q '"dro_cvar_upper_bound":' "${RUN_DIR}/uq_dro.json"
    grep -q '"headline_color":"estimated"' "${RUN_DIR}/uq_dro.json"

    run_with_timeout 180 "${BINARY}" --json study "${RUN_DIR}/uq_dro.fsim" "${RUN_DIR}/uq_dro_card.db" --explain-level 2 \
      > "${RUN_DIR}/uq_dro_card.json"
    grep -q '"schema":"frankensim.report.decision-card.v1"' "${RUN_DIR}/uq_dro_card.json"
    grep -q '"dro_cvar_upper_bound":' "${RUN_DIR}/uq_dro_card.json"

    log_json "run_terminal" "pass" "all 6 live acceptance stages passed (trace_hash=${FULL_TRACE})"
    printf '{"schema":"frankensim.e2e.cooling-optimization.v1","status":"pass","doe_trace_hash":"%s","checks":["preflight_refusal","multi_scenario_admission_refusals","preflight_admit","compare_and_replay_audit","decision_card_l2_voi_ldfi","multi_scenario_doe_split_resume_parity","multi_scenario_guarded_dfo_minimax","uq_wasserstein_dro_cvar_and_l2_card"]}\n' "${FULL_TRACE}"
    ;;
  *)
    printf 'usage: %s [--list|--check|--self-test|--run|--negative|--replay]\n' "$0" >&2
    exit 1
    ;;
esac
