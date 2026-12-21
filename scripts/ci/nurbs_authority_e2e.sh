#!/usr/bin/env bash
# End-to-end verification of NURBS certified unsigned distance, closed-shell
# topology/orientation admission, homotopy-guarded sign classification, uniform
# 1-Lipschitz field-chart publication, and independent checker proof
# (beads frankensim-sj31i.57.2 and frankensim-sj31i.57.3).
#
# Usage:
#   scripts/ci/nurbs_authority_e2e.sh [--list|--check|--case closest-sdf|--negative]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

CARGO_ENV=(env CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4)
CARGO_FLAGS=(--offline -j 4 --config profile.test.debug=0)

MODE="${1:---case}"
CASE="${2:-closest-sdf}"

case "$MODE" in
  --list)
    printf "closest-sdf\n"
    exit 0
    ;;
  --check)
    test -f crates/fs-rep-nurbs/src/certified_distance.rs
    test -f crates/fs-rep-nurbs/src/certified_sign.rs
    test -f crates/fs-rep-nurbs/src/certified_checker.rs
    test -f crates/fs-rep-nurbs/tests/certified_nurbs_authority.rs
    printf '{"schema":"frankensim.e2e.nurbs-authority.v1","mode":"check","status":"ok"}\n'
    exit 0
    ;;
  --negative)
    timeout 600 "${CARGO_ENV[@]}" cargo ltest "${CARGO_FLAGS[@]}" \
      -p fs-rep-nurbs --test certified_nurbs_authority -- \
      independent_checker_catches_all_tamper_coverage_lipschitz_sign_and_laundering_mutants --nocapture
    timeout 600 "${CARGO_ENV[@]}" cargo ltest "${CARGO_FLAGS[@]}" \
      -p fs-rep-nurbs --test certified_nurbs_authority -- \
      topology_admission_rejects_open_nonmanifold_pinch_inverted_opposing_and_self_intersecting_shells --nocapture
    printf '{"schema":"frankensim.e2e.nurbs-authority.v1","case":"closest-sdf","mode":"negative","status":"pass"}\n'
    exit 0
    ;;
  --case)
    if [[ "$CASE" != "closest-sdf" ]]; then
      echo "unknown --case \`$CASE\`; expected \`closest-sdf\`" >&2
      exit 2
    fi
    echo "=== [1/2] fs-rep-nurbs unit tests (certified_distance + certified_sign) ==="
    timeout 600 "${CARGO_ENV[@]}" cargo ltest "${CARGO_FLAGS[@]}" \
      -p fs-rep-nurbs --lib -- certified_ --nocapture
    echo "=== [2/2] fs-rep-nurbs zero-mock authority + independent checker integration suite ==="
    timeout 600 "${CARGO_ENV[@]}" cargo ltest "${CARGO_FLAGS[@]}" \
      -p fs-rep-nurbs --test certified_nurbs_authority -- --nocapture
    printf '{"schema":"frankensim.e2e.nurbs-authority.v1","case":"closest-sdf","status":"pass","checks":["certified_distance","closed_shell_topology_admission","homotopy_guarded_sign","uniform_1_lipschitz_field_chart","independent_checker_mutation_suite","cx_cancellation_and_budget_caps"]}\n'
    ;;
  *)
    echo "usage: $0 [--list|--check|--case closest-sdf|--negative]" >&2
    exit 2
    ;;
esac
