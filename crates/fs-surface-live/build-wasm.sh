#!/bin/zsh
# Build the finite-difference surface binding and install it under
# apps/instrument-lab/public/live/kit/ as engine.js + engine_bg.wasm.
# fs-vkplate uses the shared material owner; its path dependencies and sibling
# constellation checkouts must be available, as for the live drum and piano.
set -eu
SECONDS=0
kit_bounded() {
  local remaining=$((3540 - SECONDS))
  if (( remaining <= 0 )); then
    echo "kit build exhausted its time budget before $1" >&2
    return 124
  fi
  timeout $remaining "$@"
}
HERE=${0:A:h}
TARGET=${FSIM_LIVE_KIT_TARGET:-${RCH_TARGET_BASE:-${TMPDIR:-/tmp}}/rch_target_frankensim_surface_live}
OUT=${FSIM_LIVE_KIT_OUT:-$HERE/../../apps/instrument-lab/public/live/kit}
cd $HERE
# simd128 (wasm SIMD: Chrome 91, Firefox 89, Safari 16.4; the live piano already requires it). LLVM turns
# fs-vkplate's fixed-order loops (Band::solve's 8-accumulator dot and its axpy, the elementwise force and
# predict loops) into f64x2 without reordering any sum, so the samples are bit-identical to a scalar build.
SIMD="-C target-feature=+simd128"
mkdir -p $TARGET
STAGE=$(mktemp -d "$TARGET/bindgen-stage.XXXXXXXX")
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2} BINARYEN_CORES=${BINARYEN_CORES:-2}
kit_bounded env CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} CARGO_TARGET_DIR=$TARGET CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS=$SIMD \
  cargo build --locked --release --lib --target wasm32-unknown-unknown
kit_bounded wasm-bindgen --target web --out-dir $STAGE/raw --out-name engine $TARGET/wasm32-unknown-unknown/release/fs_surface_live.wasm
cp $STAGE/raw/engine.js $STAGE/raw/engine.d.ts $STAGE/
kit_bounded wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
  --enable-reference-types --enable-multivalue $STAGE/raw/engine_bg.wasm -o $STAGE/engine_bg.wasm
# RUSTFLAGS in the environment replaces the target flags above and would drop simd128 without a word
if command -v wasm-objdump > /dev/null && ! wasm-objdump -d $STAGE/engine_bg.wasm | grep -q 'f64x2\.'; then
  echo "error: no f64x2 instructions in the kit wasm; was +simd128 dropped (RUSTFLAGS set?)" >&2
  exit 1
fi
# Measure this exact candidate before touching the installed binding. A
# failed or timed-out calibration leaves the previous playable set intact.
kit_bounded node --v8-pool-size=1 $HERE/../../apps/instrument-lab/tools/kit_levels.mjs $STAGE --monitor > $STAGE/engine_levels.json
mkdir -p $OUT
cp $STAGE/engine.js $STAGE/engine.d.ts $STAGE/engine_bg.wasm $STAGE/engine_levels.json $OUT/
echo "engine_bg.wasm raw=$(wc -c < $OUT/engine_bg.wasm) gzip=$(gzip -9 -c $OUT/engine_bg.wasm | wc -c)"
