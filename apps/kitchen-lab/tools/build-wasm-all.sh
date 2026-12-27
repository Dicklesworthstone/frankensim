#!/usr/bin/env bash
# Build all 4 standalone Rust -> WASM kitchen kernels and install them under
# apps/kitchen-lab/public/live/<engine>/ for content-hashed Vite packaging.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${FSIM_KITCHEN_LAB_WASM_TARGET:-/tmp/rch_target_frankensim_kitchen_lab}"
cd "$HERE"

for pair in "engine-stove:fs_kitchen_stove:stove" "engine-oven:fs_kitchen_oven:oven" "engine-walkin:fs_kitchen_walkin:walkin" "engine-carrier:fs_kitchen_carrier:carrier"; do
  IFS=":" read -r dir lib outname <<< "$pair"
  echo "=== Building $dir ($lib) -> public/live/$outname ==="
  CARGO_TARGET_DIR="$TARGET" cargo build --release --manifest-path "$HERE/Cargo.toml" -p "${lib//_/-}" --target wasm32-unknown-unknown
  mkdir -p "$HERE/public/live/$outname"
  cp "$TARGET/wasm32-unknown-unknown/release/${lib}.wasm" "$HERE/public/live/$outname/engine_bg.wasm"
  echo "Installed $HERE/public/live/$outname/engine_bg.wasm ($(wc -c < "$HERE/public/live/$outname/engine_bg.wasm") bytes)"
done

# Keep the packages built separately, including the twin and kitchen-run.
node --input-type=module <<'EOF'
import { existsSync, readFileSync, writeFileSync } from "node:fs";
const file = "public/live/wasm-manifest.json";
const manifest = existsSync(file)
  ? JSON.parse(readFileSync(file, "utf8"))
  : { schema: "fs.kitchen_lab.wasm_manifest.v1", engines: {} };
for (const name of ["stove", "oven", "walkin", "carrier"]) {
  manifest.engines[name] = `./${name}/engine_bg.wasm`;
}
writeFileSync(file, JSON.stringify(manifest, null, 2) + "\n");
EOF
echo "Updated $HERE/public/live/wasm-manifest.json"
