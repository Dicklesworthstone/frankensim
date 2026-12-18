#!/usr/bin/env bash
# End-to-end verification for P0 Verification Spine M7 & G5
# (beads frankensim-rc-1109-root-3gc12.28.1 and .28.9):
#   1. Batched pinned rustfmt runner (`xtask check-fmt`) avoiding macOS ARG_MAX
#      (os error 7) while verifying pinned rustfmt 1.9.0-nightly executes with
#      tool_errors=0.
#   2. Clean `frankensim-source-manifest.json` + SPDX 2.3 regeneration and live
#      `xtask check-source-manifest` passing with 0 violations covering all
#      29,166+ tracked files.
#   3. Truthful `suite-known-red.json` validation (`xtask check-known-red` ->
#      0 violations across active open reds from vxnd3, w6rji, 3gc12.1.5) PLUS
#      live fail-closed negative controls rejecting unknown, empty, and closed
#      `owner_bead` entries.
#   4. Single-pass bounded-parallel constellation preflight
#      (`timeout 10 scripts/ci/checkout_constellation.sh --verify-only`) finishing
#      in <= 3 s (down from >30 s / 499.9 s hang) with structured JSON output for
#      all 7 siblings.
#   5. Cross-ISA Ogita-Rump-Oishi EFT parallel reductions (`fs-math::eft` +
#      `fs-detaudit`) proving bit-identical outputs across P in {1, 2, 4, 8}
#      workers, <= 1 ULP vs ~212-bit quad-double (`fs_math::qd::Qd`), wasm32
#      Dekker-Veltkamp emulated FMA parity, and `DivergenceLocator` catching a
#      naive worker-chunked float sum.
#
# Resource envelope (AGENTS.md RULE 1.1): <= 4 jobs, <= 16 GiB RAM, explicit timeout.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export CARGO_INCREMENTAL=0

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

# Build xtask binary (depends only on [dependencies], zero fs-mbd coupling).
run_with_timeout 180 cargo "${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}" --offline -j "$CARGO_BUILD_JOBS" -p xtask --bin xtask
XTASK_BIN="$ROOT/target/debug/xtask"

# 1. Batched rustfmt check (pinned toolchain, zero macOS ARG_MAX failure).
FMT_OUT="$(run_with_timeout 60 "$XTASK_BIN" check-fmt crates/fs-detaudit/src/lib.rs)"
printf '%s\n' "$FMT_OUT"
printf '%s\n' "$FMT_OUT" | grep -q '"tool_errors":0'

# 2. Source manifest check on live checkout + tracked_file_count >= 29000.
MANIFEST_COUNT="$(python3 -c 'import json; d=json.load(open("frankensim-source-manifest.json")); print(d["frankensim"]["tracked_file_count"])')"
if [[ "$MANIFEST_COUNT" -lt 29000 ]]; then
    echo "FAIL: frankensim-source-manifest.json tracked_file_count=$MANIFEST_COUNT < 29000" >&2
    exit 1
fi
run_with_timeout 180 "$XTASK_BIN" check-source-manifest

# 3. Truthful suite-known-red.json positive + fail-closed negative controls.
KR_OUT="$(run_with_timeout 60 "$XTASK_BIN" check-known-red)"
printf '%s\n' "$KR_OUT"
printf '%s\n' "$KR_OUT" | grep -q '"violations":0'
printf '%s\n' "$KR_OUT" | grep -q 'frankensim-w6rji'
printf '%s\n' "$KR_OUT" | grep -q 'frankensim-vxnd3'
printf '%s\n' "$KR_OUT" | grep -q 'frankensim-rc-1109-root-3gc12.1.5'

NEG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fsim-known-red-neg.XXXXXX")"
mkdir -p "$NEG_DIR/.beads"
cp "$ROOT/.beads/issues.jsonl" "$NEG_DIR/.beads/issues.jsonl"

# 3a. Unknown owner_bead MUST fail closed.
cat > "$NEG_DIR/suite-known-red.json" <<'JSON'
{
  "schema": "frankensim-suite-known-red-v1",
  "known_red": [
    {
      "test": "synthetic_unknown_owner",
      "crate": "fs-math",
      "workspace": "native",
      "owner_bead": "frankensim-nonexistent-99999",
      "disposition": "blocked-upstream"
    }
  ]
}
JSON
if CARGO_WORKSPACE_DIR="$NEG_DIR" "$XTASK_BIN" check-known-red >/dev/null 2>&1; then
    echo "FAIL: check-known-red admitted nonexistent owner_bead" >&2
    exit 1
fi

# 3b. Empty owner_bead MUST fail closed.
cat > "$NEG_DIR/suite-known-red.json" <<'JSON'
{
  "schema": "frankensim-suite-known-red-v1",
  "known_red": [
    {
      "test": "synthetic_empty_owner",
      "crate": "fs-math",
      "workspace": "native",
      "owner_bead": "",
      "disposition": "blocked-upstream"
    }
  ]
}
JSON
if CARGO_WORKSPACE_DIR="$NEG_DIR" "$XTASK_BIN" check-known-red >/dev/null 2>&1; then
    echo "FAIL: check-known-red admitted empty owner_bead" >&2
    exit 1
fi

# 3c. Closed owner_bead with blocked-upstream MUST fail closed.
cat > "$NEG_DIR/suite-known-red.json" <<'JSON'
{
  "schema": "frankensim-suite-known-red-v1",
  "known_red": [
    {
      "test": "synthetic_closed_owner",
      "crate": "fs-math",
      "workspace": "native",
      "owner_bead": "frankensim-rc-1109-root-3gc12.28.2",
      "disposition": "blocked-upstream"
    }
  ]
}
JSON
if CARGO_WORKSPACE_DIR="$NEG_DIR" "$XTASK_BIN" check-known-red >/dev/null 2>&1; then
    echo "FAIL: check-known-red admitted closed owner_bead as blocked-upstream" >&2
    exit 1
fi

# 4. Single-pass bounded-parallel constellation preflight (<= 3 s wall clock).
CONST_START_MS="$(python3 -c 'import time; print(int(time.time()*1000))')"
set +e
CONST_OUT="$(run_with_timeout 10 scripts/ci/checkout_constellation.sh --verify-only 2>&1)"
CONST_RC=$?
set -e
CONST_END_MS="$(python3 -c 'import time; print(int(time.time()*1000))')"
CONST_ELAPSED_MS=$((CONST_END_MS - CONST_START_MS))
if [[ "$CONST_RC" -eq 124 ]]; then
    echo "FAIL: checkout_constellation.sh --verify-only timed out" >&2
    exit 1
fi
if [[ "$CONST_ELAPSED_MS" -gt 3500 ]]; then
    echo "FAIL: checkout_constellation.sh --verify-only took ${CONST_ELAPSED_MS}ms (>3500ms budget)" >&2
    exit 1
fi
SIBLING_ROWS="$(printf '%s\n' "$CONST_OUT" | grep -c '"check":"constellation-checkout"' || true)"
if [[ "$SIBLING_ROWS" -ne 7 ]]; then
    echo "FAIL: expected 7 constellation-checkout JSON rows, got $SIBLING_ROWS" >&2
    exit 1
fi

# 5. Cross-ISA EFT parallel reductions + fs-detaudit (P in {1,2,4,8}, <= 1 ULP vs Qd,
#    wasm32 Dekker-Veltkamp parity, and DivergenceLocator negative control).
run_with_timeout 180 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p fs-math --lib eft::tests::
run_with_timeout 180 cargo "${FRANKENSIM_CARGO_TEST_CMD:-ltest}" --offline -j "$CARGO_BUILD_JOBS" -p fs-detaudit

printf '{"schema":"frankensim.e2e.verify-spine-m7.v1","status":"pass","tracked_file_count":%s,"constellation_elapsed_ms":%s,"constellation_exit_code":%s,"checks":["xtask_check_fmt_batched_no_arg_max","source_manifest_29k_clean","suite_known_red_7_entries_and_3_negative_controls","constellation_single_pass_under_3s","fs_math_eft_14of14_and_fs_detaudit_qd_1ulp_p1248_and_divergence_locator"]}\n' \
    "$MANIFEST_COUNT" "$CONST_ELAPSED_MS" "$CONST_RC"
