#!/usr/bin/env bash
# Physika Uplift 5-Scenario E2E Verification Suite (bead frankensim-physika-uplift-root-0vyf4.17).
# Strictly adheres to AGENTS.md RULE 1.1 (<= 16 GiB RAM, <= 4 threads; the run has 300 s, the build an hour)
# and RULE 3 (never uses GitHub Actions).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

OUT_DIR="${PHYSIKA_E2E_OUT_DIR:-$ROOT_DIR/target/physika-uplift-e2e}"
mkdir -p "$OUT_DIR"
export PHYSIKA_E2E_JSONL="$OUT_DIR/suite.jsonl"
: > "$PHYSIKA_E2E_JSONL"

echo "[physika_uplift_suite] Running 5-scenario E2E suite (RULE 1.1: run within 300 s, <= 4 threads)"
echo "[physika_uplift_suite] JSONL telemetry: $PHYSIKA_E2E_JSONL"

CARGO_CMD=(
  cargo test
  --offline
  -j 4
  -p fs-flagship-e2e
  --features physika-uplift-e2e
  --test physika_uplift_e2e
)
RUN_ARGS=(-- --nocapture --test-threads=1)

if command -v timeout >/dev/null 2>&1; then
  timeout 3300 "${CARGO_CMD[@]}" --no-run
  timeout 300 "${CARGO_CMD[@]}" "${RUN_ARGS[@]}"
else
  "${CARGO_CMD[@]}" --no-run
  "${CARGO_CMD[@]}" "${RUN_ARGS[@]}"
fi

if [[ ! -s "$PHYSIKA_E2E_JSONL" ]]; then
  echo "[physika_uplift_suite] ERROR: expected non-empty JSONL telemetry at $PHYSIKA_E2E_JSONL" >&2
  exit 1
fi

LINE_COUNT="$(wc -l < "$PHYSIKA_E2E_JSONL" | tr -d ' ')"
echo "[physika_uplift_suite] PASS: $LINE_COUNT structured JSONL scenario receipts emitted to $PHYSIKA_E2E_JSONL"
cat "$PHYSIKA_E2E_JSONL"
