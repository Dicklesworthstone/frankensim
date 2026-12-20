#!/bin/zsh
# Build the two-diaphragm binding from this checkout and install it under
# apps/instrument-lab/public/live/drum/ as engine.js + engine_bg.wasm.
#
#   ./build-wasm.sh            wasm release build + wasm-bindgen + wasm-opt
#   ./build-wasm.sh native     native release build of the bench example + tests
set -eu
HERE=${0:A:h}
TARGET=${FSIM_LIVE_DRUM_TARGET:-${RCH_TARGET_BASE:-${TMPDIR:-/tmp}}/rch_target_frankensim_diaphragm_live}
OUT=$HERE/../../apps/instrument-lab/public/live/drum

# Never inherit a different dependency graph from a previous build.
if [[ ! -f $HERE/Cargo.lock ]]; then
  echo "error: missing fs-diaphragm-live/Cargo.lock" >&2
  exit 1
fi
cd $HERE
run() { timeout 3000 env CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} CARGO_TARGET_DIR=$TARGET cargo "$@"; }

if [[ "${1:-wasm}" == "native" ]]; then
  run build --locked --release --example bench
  run test --locked --release
  echo "bench: $TARGET/release/examples/bench"
  exit 0
fi

STAGE=$TARGET/bindgen-stage
mkdir -p $STAGE $OUT
RAW=$TARGET/wasm32-unknown-unknown/release/fs_diaphragm_live.wasm
WASM_OPT_FLAGS=(-O3 --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext
  --enable-mutable-globals --enable-reference-types --enable-multivalue)

# 1. Baseline: runs everywhere; scalar FMA is compiler-builtins software.
run build --locked --release --lib --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir $STAGE --out-name engine $RAW
wasm-opt $WASM_OPT_FLAGS $STAGE/engine_bg.wasm -o $STAGE/engine_bg.opt.wasm
cp $STAGE/engine.js $OUT/engine.js
cp $STAGE/engine.d.ts $OUT/engine.d.ts
cp $STAGE/engine_bg.opt.wasm $OUT/engine_bg.wasm

# 2. Hardware FMA through relaxed-simd (see fma-shim/SAFETY.md): bit-identical
#    results, several times faster where the CPU fuses. The worker falls back
#    to the baseline when the browser cannot compile relaxed-simd.
run build --locked --release --lib --target wasm32-unknown-unknown --features hardware-fma
wasm-bindgen --target web --out-dir $STAGE --out-name engine_fma $RAW
wasm-opt $WASM_OPT_FLAGS --enable-simd --enable-relaxed-simd $STAGE/engine_fma_bg.wasm -o $STAGE/engine_fma_bg.opt.wasm
cp $STAGE/engine_fma.js $OUT/engine_fma.js
cp $STAGE/engine_fma_bg.opt.wasm $OUT/engine_fma_bg.wasm

for f in engine_bg.wasm engine_fma_bg.wasm; do
  echo "$f raw=$(wc -c < $OUT/$f) gzip=$(gzip -9 -c $OUT/$f | wc -c)"
done
