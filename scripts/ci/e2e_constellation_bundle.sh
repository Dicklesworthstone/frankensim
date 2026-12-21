#!/usr/bin/env bash
# End-to-end verification of the vendored reproducible constellation release
# source bundle (bead frankensim-extreal-program-f85xj.13.3).
#
# Verifies:
# 1. `xtask` unit/property/tamper suite (`constellation_bundle`) covering
#    relocation invariance, dirt exclusion, pin-vs-ambient-HEAD binding,
#    offline --locked cargo check in a clean-room extracted bundle, mutated/
#    omitted/injected file detection, corrupt tar checksum, path-escape
#    refusal, resource cap enforcement, and toolchain mismatch refusal.
# 2. Live 8-repo constellation bundle build (`frankensim` at HEAD + all 7
#    pinned sibling revisions from `constellation.lock`) into a deterministic
#    POSIX ustar `.tar` archive.
# 3. Clean-room extraction of that `.tar` archive into an isolated directory
#    with full BLAKE3 verification of every file and `bundle_source_root`.
# 4. Hermetic offline `--locked` build check of standalone
#    `tools/constellation-writers` inside the extracted clean-room bundle
#    with an isolated empty `CARGO_HOME` (zero network, zero hidden cache).
# 5. Negative tamper control on the extracted real bundle (mutating one byte
#    must fail closed).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

CARGO_ENV=(env CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4)
CARGO_FLAGS=(--offline -j 4 --config profile.test.debug=0)
XTASK_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/debug/xtask"
TOOLCHAIN_BIN="$(dirname "$(rustup which rustc 2>/dev/null || command -v rustc)")"
if [[ -x "$TOOLCHAIN_BIN/cargo-rch-real" ]]; then
  REAL_CARGO="$TOOLCHAIN_BIN/cargo-rch-real"
else
  REAL_CARGO="$TOOLCHAIN_BIN/cargo"
fi

echo "=== [1/5] xtask constellation_bundle unit, relocation & tamper suite ==="
timeout 900 "${CARGO_ENV[@]}" cargo ltest "${CARGO_FLAGS[@]}" -p xtask --bin xtask -- constellation_bundle --nocapture
timeout 900 "${CARGO_ENV[@]}" cargo lbuild "${CARGO_FLAGS[@]}" -p xtask --bin xtask

echo "=== [2/5] Build real 8-repo pinned constellation source bundle (build-cone) ==="
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fs-constellation-bundle-e2e.XXXXXX")"
BUNDLE_DIR="$TMP_DIR/bundle"
ARCHIVE_PATH="$TMP_DIR/frankensim-constellation.tar"
EXTRACT_DIR="$TMP_DIR/clean-room-extract"

BUNDLE_JSON="$(timeout 600 "$XTASK_BIN" bundle-constellation \
  --out "$BUNDLE_DIR" --archive "$ARCHIVE_PATH" --rev HEAD --profile build-cone)"
echo "$BUNDLE_JSON"

BUNDLE_ROOT="$(printf '%s\n' "$BUNDLE_JSON" | sed -n 's/.*"bundle_source_root":"\([0-9a-f]\{64\}\)".*/\1/p')"
if [[ -z "$BUNDLE_ROOT" ]]; then
  echo "FAIL: bundle-constellation did not emit a 64-hex bundle_source_root" >&2
  exit 1
fi

echo "=== [3/5] Clean-room extract & verify 8-repo tar bundle against expected root ==="
VERIFY_JSON="$(timeout 600 "$XTASK_BIN" verify-constellation-bundle \
  "$ARCHIVE_PATH" --extract-to "$EXTRACT_DIR" --expected-root "$BUNDLE_ROOT")"
echo "$VERIFY_JSON"

echo "=== [4/5] Hermetic offline --locked check of tools/constellation-writers (empty CARGO_HOME) ==="
(
  cd "$EXTRACT_DIR/frankensim/tools/constellation-writers"
  timeout 120 env PATH="$TOOLCHAIN_BIN:/usr/bin:/bin" \
    CARGO_HOME="$TMP_DIR/clean-room-cargo-home" \
    CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4 \
    CARGO_TARGET_DIR="$TMP_DIR/clean-room-target" \
    "$REAL_CARGO" check --offline --locked -j 4
)

echo "=== [5/5] Negative tamper control on extracted real constellation bundle ==="
printf '\n// tampered byte\n' >> "$EXTRACT_DIR/frankensim/crates/fs-blake3/src/lib.rs"
if timeout 300 "$XTASK_BIN" verify-constellation-bundle "$EXTRACT_DIR" >/dev/null 2>&1; then
  echo "FAIL: verify-constellation-bundle accepted a tampered file" >&2
  exit 1
fi
echo "PASS: tampered real bundle rejected fail-closed"
echo "NOTE: temporary bundle workspace left at $TMP_DIR (RULE 1: no automatic deletion)"
echo "=== e2e_constellation_bundle.sh PASSED (bundle_source_root=$BUNDLE_ROOT) ==="
