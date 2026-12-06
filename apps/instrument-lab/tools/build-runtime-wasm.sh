#!/usr/bin/env bash
# Build `crates/fs-runtime-wasm` for browser (`--target web`) or Node (`--target nodejs`)
# and stage `drum_strike.fsim` + its three material packs under
# `apps/instrument-lab/public/live/assembly/` (bead frankensim-rc-1109-root-3gc12.11.9).
#
# Usage:
#   bash apps/instrument-lab/tools/build-runtime-wasm.sh [web|nodejs]
#
# Environment overrides:
#   BUILD_ROOT         Workspace root containing pinned sibling repos (default: repo root)
#   CARGO_TARGET_DIR   Cargo target directory (default: $TMPDIR/frankensim-runtime-wasm)
#   OUT_DIR            Output directory for wasm-bindgen artifacts
#   CARGO_PROFILE      release (default) or dev
#   CARGO_BUILD_JOBS   Parallel cargo jobs (default: 4, obeying RULE 1.1 <= 8 cores)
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

if [[ "$MODE" == "web" ]]; then
  OUT_DIR="${OUT_DIR:-$REPO_ROOT/apps/instrument-lab/public/live/assembly}"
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

(
  cd "$BUILD_ROOT"
  env CARGO_TARGET_DIR="$TARGET_DIR" CARGO_INCREMENTAL=0 \
    "$CARGO_BIN" build --manifest-path "$MANIFEST" --offline --lib \
    --target wasm32-unknown-unknown -j "$JOBS" "${PROFILE_ARGS[@]}"
)

RAW_WASM="$TARGET_DIR/wasm32-unknown-unknown/$WASM_SUBDIR/fs_runtime_wasm.wasm"
[[ -f "$RAW_WASM" ]] || { echo "expected wasm output not found: $RAW_WASM" >&2; exit 2; }

mkdir -p "$OUT_DIR"
wasm-bindgen --target "$MODE" --out-dir "$OUT_DIR" --out-name fs_runtime_wasm "$RAW_WASM"

if [[ "$MODE" == "web" ]]; then
  # The module worker is static; its shared session adapter is staged beside
  # the generated WASM so production content hashing keeps one coherent build.
  cp "$REPO_ROOT/apps/instrument-lab/src/live/assemblyRuntime.mjs" "$OUT_DIR/assemblyRuntime.mjs"
  WORKER_SOURCE="$REPO_ROOT/apps/instrument-lab/public/live/assembly/worker.js"
  if [[ ! "$WORKER_SOURCE" -ef "$OUT_DIR/worker.js" ]]; then
    cp "$WORKER_SOURCE" "$OUT_DIR/worker.js"
  fi
  EXPLORER_SOURCE="$REPO_ROOT/apps/instrument-lab/public/live/assembly/explorer-worker.js"
  if [[ ! "$EXPLORER_SOURCE" -ef "$OUT_DIR/explorer-worker.js" ]]; then
    cp "$EXPLORER_SOURCE" "$OUT_DIR/explorer-worker.js"
  fi
  cp "$REPO_ROOT/examples/assemblies/drum_strike.fsim" "$OUT_DIR/drum_strike.fsim"
  cp "$REPO_ROOT/crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk" \
     "$OUT_DIR/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk"
  cp "$REPO_ROOT/crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk" \
     "$OUT_DIR/stick-hickory-shagbark-fpl-gtr282.fsmatpk"
  cp "$REPO_ROOT/examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk" \
     "$OUT_DIR/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk"
fi

echo "staged fs_runtime_wasm ($MODE, $PROFILE) -> $OUT_DIR"
