#!/usr/bin/env bash
# Level-C published-experiment validation lane (beads frankensim-rc-1109-root-3gc12.14.3, .17.6, .17.11).
# Drives the real `frankensim` binary on:
#   1. pires-fonseca-2024-flat-strip-fins (`frankensim --json cooling-cht`, Model 2
#      thick aluminum fin + air channel, 3-rung mesh ladder at Re = 820, 1200, 1600, 2000).
#   2. atkins-1964-al6061t6-vacuum-contact (`frankensim --json run` on
#      examples/assemblies/nonmatching_thermal_pair.fsim, 3-rung non-matching 3-D FE
#      space+time ladder using the NASA-TM-X-56300 Table II Run 28 interface card).
# Compares every case against an acceptance envelope derived from experimental
# uncertainty and digitization half-widths using explicit non-removable runtime
# checks (no Python `assert`), and optionally writes retained JSONL Level-C
# receipts and a frankensim-spine-e2e-receipt-v1 stage receipt for `cli.cooling-cht`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ARTIFACT_DIR=""
BIN=""
RETAIN_LEVEL_C=""
RETAIN_RECEIPT=""
HEAD_SHA_OVERRIDE=""
BUILD_PROFILE="debug"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
    --prebuilt-binary) BIN="$2"; shift 2 ;;
    --retain-level-c) RETAIN_LEVEL_C="$2"; shift 2 ;;
    --retain-receipt) RETAIN_RECEIPT="$2"; shift 2 ;;
    --head-sha) HEAD_SHA_OVERRIDE="$2"; shift 2 ;;
    --release) BUILD_PROFILE="release"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$ARTIFACT_DIR" ]]; then
  ARTIFACT_DIR="${TMPDIR:-/tmp}/frankensim-level-c-$$"
fi
mkdir -p "$ARTIFACT_DIR/cht" "$ARTIFACT_DIR/fsims" "$ARTIFACT_DIR/ledgers"

RETAINING=0
if [[ -n "$RETAIN_LEVEL_C" || -n "$RETAIN_RECEIPT" ]]; then
  RETAINING=1
fi

if [[ "$RETAINING" -eq 1 ]]; then
  if [[ -n "${PYTHONOPTIMIZE:-}" && "${PYTHONOPTIMIZE}" != "0" ]]; then
    echo "REFUSED: cannot retain Level-C validation under PYTHONOPTIMIZE=${PYTHONOPTIMIZE}" >&2
    exit 2
  fi
  if [[ -n "$HEAD_SHA_OVERRIDE" ]]; then
    echo "REFUSED: --head-sha override is forbidden when retaining Level-C validation" >&2
    exit 2
  fi
  if [[ -n "$BIN" ]]; then
    echo "REFUSED: arbitrary --prebuilt-binary is forbidden when retaining Level-C validation (build from clean HEAD instead)" >&2
    exit 2
  fi
  if ! git -C "$ROOT" diff --quiet -- \
      scripts/e2e/level_c_validation.sh \
      scripts/e2e/level_c_validation.py \
      data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv \
      data/vv-corpus/level-c/atkins-1964/measured-runs.tsv \
      examples/assemblies/nonmatching_thermal_pair.fsim \
      crates/fs-cli \
      crates/fs-lbm \
      crates/fs-conduction \
      crates/fs-matdb; then
    echo "REFUSED: uncommitted changes in Level-C solver, lane, or corpus inputs; commit before retaining" >&2
    exit 2
  fi
fi

BINARY_PROVENANCE="prebuilt-unverified"
CARGO_BUILD_SUB="${FRANKENSIM_CARGO_BUILD_CMD:-lbuild}"
if [[ -z "$BIN" ]]; then
  if [[ "$BUILD_PROFILE" == "release" ]]; then
    cargo "$CARGO_BUILD_SUB" --release --locked --offline --jobs "${CARGO_BUILD_JOBS:-4}" -p fs-cli --bin frankensim
    BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/frankensim"
  else
    cargo "$CARGO_BUILD_SUB" --locked --offline --jobs "${CARGO_BUILD_JOBS:-4}" -p fs-cli --bin frankensim
    BIN="${CARGO_TARGET_DIR:-$ROOT/target}/debug/frankensim"
  fi
  BINARY_PROVENANCE="cargo-build-head"
fi
[[ -x "$BIN" ]] || { echo "missing executable frankensim binary: $BIN" >&2; exit 2; }

if [[ -n "$HEAD_SHA_OVERRIDE" ]]; then
  HEAD_SHA="$HEAD_SHA_OVERRIDE"
else
  HEAD_SHA="$(git -C "$ROOT" rev-parse --verify HEAD^{commit} 2>/dev/null || echo "")"
fi
if [[ "$RETAINING" -eq 1 && -z "$HEAD_SHA" ]]; then
  echo "REFUSED: cannot resolve git HEAD commit for retained Level-C validation" >&2
  exit 2
fi
if [[ -z "$HEAD_SHA" ]]; then
  HEAD_SHA="unknown"
fi

PRODUCER_MERKLE_ROOT=""
if [[ -n "$RETAIN_RECEIPT" ]]; then
  XTASK_BIN="${FRANKENSIM_XTASK_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/debug/xtask}"
  if [[ ! -x "$XTASK_BIN" ]]; then
    cargo "$CARGO_BUILD_SUB" --offline --jobs "${CARGO_BUILD_JOBS:-4}" -p xtask --bin xtask
  fi
  [[ -x "$XTASK_BIN" ]] || { echo "REFUSED: missing xtask binary for runtime producer_merkle_root: $XTASK_BIN" >&2; exit 2; }
  PRODUCER_MERKLE_JSON="$("$XTASK_BIN" producer-merkle cli.cooling-cht)"
  PRODUCER_MERKLE_ROOT="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); r=d["producer_merkle_root"]; assert len(r)==64, d; print(r)' "$PRODUCER_MERKLE_JSON")"
fi

exec python3 "$ROOT/scripts/e2e/level_c_validation.py" \
  "$ROOT" "$ARTIFACT_DIR" "$BIN" "$RETAIN_LEVEL_C" "$RETAIN_RECEIPT" "$HEAD_SHA" "$BINARY_PROVENANCE" "$PRODUCER_MERKLE_ROOT"
