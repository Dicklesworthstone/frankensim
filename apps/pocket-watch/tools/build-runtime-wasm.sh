#!/usr/bin/env bash
# Build `crates/fs-runtime-wasm` for browser (`--target web`) or Node (`--target nodejs`)
# and stage `pocket_watch_escapement.fsim` + its three material/interface packs under
# `apps/pocket-watch/public/assembly/` (beads frankensim-rc-1109-root-3gc12.11.9 & .13.2).
#
# Usage:
#   bash apps/pocket-watch/tools/build-runtime-wasm.sh [web|nodejs]
#
# Environment overrides:
#   BUILD_ROOT         Workspace root containing pinned sibling repos (default: repo root)
#   CARGO_TARGET_DIR   Cargo target directory (default: $TMPDIR/frankensim-runtime-wasm)
#   OUT_DIR            Output directory for wasm-bindgen artifacts
#   CARGO_PROFILE      release (default) or dev
#   CARGO_BUILD_JOBS   Parallel cargo jobs (default: 4, obeying RULE 1.1 <= 8 cores)
#   USE_RCH            Set to 1 to invoke cargo via `rch exec --` (default: 0)
set -euo pipefail

MODE="${1:-web}"
if [[ "$MODE" != "web" && "$MODE" != "nodejs" ]]; then
  echo "usage: $0 [web|nodejs]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BUILD_ROOT="${BUILD_ROOT:-$REPO_ROOT}"
TARGET_DIR="${CARGO_TARGET_DIR:-${TMPDIR:-/tmp}/frankensim-runtime-wasm}"
PROFILE="${CARGO_PROFILE:-release}"
JOBS="${CARGO_BUILD_JOBS:-4}"
CARGO_BIN="${CARGO_BIN:-cargo}"
USE_RCH="${USE_RCH:-0}"

if [[ "$MODE" == "web" ]]; then
  OUT_DIR="${OUT_DIR:-$REPO_ROOT/apps/pocket-watch/public/assembly}"
else
  OUT_DIR="${OUT_DIR:-$TARGET_DIR/pkg-nodejs}"
fi

MANIFEST="$BUILD_ROOT/crates/fs-runtime-wasm/Cargo.toml"
[[ -f "$MANIFEST" ]] || { echo "missing manifest: $MANIFEST" >&2; exit 2; }
command -v wasm-bindgen >/dev/null || { echo "wasm-bindgen not found in PATH" >&2; exit 2; }

PROFILE_ARGS=()
WASM_SUBDIR="debug"
if [[ "$PROFILE" == "release" ]]; then
  PROFILE_ARGS=(--release)
  WASM_SUBDIR="release"
elif [[ "$PROFILE" != "dev" ]]; then
  echo "CARGO_PROFILE must be 'release' or 'dev', got '$PROFILE'" >&2
  exit 2
fi

CARGO_CMD=("$CARGO_BIN")
if [[ "$USE_RCH" == "1" ]]; then
  CARGO_CMD=(rch exec -- "$CARGO_BIN")
fi

(
  cd "$BUILD_ROOT"
  env CARGO_TARGET_DIR="$TARGET_DIR" CARGO_INCREMENTAL=0 \
    "${CARGO_CMD[@]}" build --manifest-path "$MANIFEST" --offline --lib \
    --target wasm32-unknown-unknown -j "$JOBS" "${PROFILE_ARGS[@]}"
)

RAW_WASM="$TARGET_DIR/wasm32-unknown-unknown/$WASM_SUBDIR/fs_runtime_wasm.wasm"
[[ -f "$RAW_WASM" ]] || { echo "expected wasm output not found: $RAW_WASM" >&2; exit 2; }

mkdir -p "$OUT_DIR"
wasm-bindgen --target "$MODE" --out-dir "$OUT_DIR" --out-name fs_runtime_wasm "$RAW_WASM"

if [[ "$MODE" == "web" ]]; then
  cp "$REPO_ROOT/examples/assemblies/pocket_watch_escapement.fsim" \
     "$OUT_DIR/pocket_watch_escapement.fsim"
  cp "$REPO_ROOT/examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk" \
     "$OUT_DIR/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
  cp "$REPO_ROOT/examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk" \
     "$OUT_DIR/shell-heat-transfer-oil-s2-2011.fsmcdpk"
  cp "$REPO_ROOT/examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk" \
     "$OUT_DIR/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk"
fi

echo "staged fs_runtime_wasm ($MODE, $PROFILE) -> $OUT_DIR"
