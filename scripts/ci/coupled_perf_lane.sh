#!/usr/bin/env bash
# Opt-in coupled-workload performance lane with roofline receipts and
# regression bands (bead frankensim-rc-1109-root-3gc12.15.4).
#
# Runs five fixed workloads (gas piston, FE non-matching thermal contact,
# audio-rate drum strike, end-to-end reed instrument note, voxel cooling-cht),
# stamps live MachineAxes::probe() identity from `roofline axes`, and checks
# every workload (and optional same-machine repeatability) via
# `roofline check-coupled`.
set -euo pipefail

CALLER_PWD="$PWD"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

ARTIFACT_DIR=""
ROOFLINE_BIN=""
BENCH_BIN=""
MUSIC_BIN=""
BANDS_FILE="perf-baselines/coupled-workloads/regression-bands.json"
REPS=3
WARMUP=1
REPEATABILITY=0
RETAIN_DIR=""

usage() {
  printf '%s\n' \
    'usage: scripts/ci/coupled_perf_lane.sh --artifact-dir PATH [options]' \
    '  --prebuilt-roofline PATH      roofline binary' \
    '  --prebuilt-bench PATH         coupled_workloads bench binary' \
    '  --prebuilt-music-render PATH  music_render binary' \
    '  --bands PATH                  regression-bands.json (default perf-baselines/coupled-workloads/regression-bands.json)' \
    '  --reps N                      timed repetitions per workload (default 3)' \
    '  --warmup N                    warmup runs per workload (default 1)' \
    '  --repeatability               run twice and check same-machine noise band' \
    '  --retain DIR                  write 5 per-workload receipts and bands into DIR'
}

die() {
  printf 'coupled_perf_lane result=refused elapsed_s=%s reason=%s\n' "$SECONDS" "$*" >&2
  exit 2
}

abs_path() {
  local p="$1"
  if [[ "$p" = /* ]]; then printf '%s' "$p"; else printf '%s/%s' "$CALLER_PWD" "$p"; fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-dir) [[ $# -ge 2 && -n "${2:-}" ]] || die '--artifact-dir requires a path'; ARTIFACT_DIR="$(abs_path "$2")"; shift 2 ;;
    --prebuilt-roofline) [[ $# -ge 2 && -n "${2:-}" ]] || die '--prebuilt-roofline requires a path'; ROOFLINE_BIN="$(abs_path "$2")"; shift 2 ;;
    --prebuilt-bench) [[ $# -ge 2 && -n "${2:-}" ]] || die '--prebuilt-bench requires a path'; BENCH_BIN="$(abs_path "$2")"; shift 2 ;;
    --prebuilt-music-render) [[ $# -ge 2 && -n "${2:-}" ]] || die '--prebuilt-music-render requires a path'; MUSIC_BIN="$(abs_path "$2")"; shift 2 ;;
    --bands) [[ $# -ge 2 && -n "${2:-}" ]] || die '--bands requires a path'; BANDS_FILE="$(abs_path "$2")"; shift 2 ;;
    --reps) [[ $# -ge 2 && -n "${2:-}" ]] || die '--reps requires an integer'; REPS="$2"; shift 2 ;;
    --warmup) [[ $# -ge 2 && -n "${2:-}" ]] || die '--warmup requires an integer'; WARMUP="$2"; shift 2 ;;
    --repeatability) REPEATABILITY=1; shift ;;
    --retain) [[ $# -ge 2 && -n "${2:-}" ]] || die '--retain requires a dir'; RETAIN_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

[[ -n "$ARTIFACT_DIR" ]] || die '--artifact-dir is required'
[[ ! -e "$ARTIFACT_DIR" ]] || die "refusing existing artifact dir: $ARTIFACT_DIR"
command -v python3 >/dev/null 2>&1 || die 'python3 is required'

find_bin() {
  local name="$1"
  local base="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
  local cand
  for prof in release debug; do
    cand="$base/$prof/$name"
    if [[ -x "$cand" ]]; then printf '%s' "$cand"; return 0; fi
  done
  return 1
}

if [[ -z "$ROOFLINE_BIN" ]]; then
  ROOFLINE_BIN="$(find_bin roofline || true)"
fi
[[ -n "$ROOFLINE_BIN" && -x "$ROOFLINE_BIN" ]] || die 'roofline binary not found; build with cargo build --release -p fs-roofline --bin roofline or pass --prebuilt-roofline'

if [[ -z "$MUSIC_BIN" ]]; then
  MUSIC_BIN="$(find_bin music_render || true)"
fi
[[ -n "$MUSIC_BIN" && -x "$MUSIC_BIN" ]] || die 'music_render binary not found; pass --prebuilt-music-render'

if [[ -z "$BENCH_BIN" ]]; then
  BASE_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
  for prof in release debug; do
    while IFS= read -r cand; do
      if [[ -x "$cand" ]]; then BENCH_BIN="$cand"; break 2; fi
    done < <(find "$BASE_DIR/$prof/deps" -maxdepth 1 -type f -name 'coupled_workloads-*' ! -name '*.d' ! -name '*.rmeta' 2>/dev/null || true)
  done
fi
[[ -n "$BENCH_BIN" && -x "$BENCH_BIN" ]] || die 'coupled_workloads bench binary not found; build with cargo bench --no-run -p fs-cli --bench coupled_workloads or pass --prebuilt-bench'

mkdir -p "$ARTIFACT_DIR"

AXES_JSON="$ARTIFACT_DIR/axes.jsonl"
"$ROOFLINE_BIN" axes > "$AXES_JSON"

run_pass() {
  local raw_out="$1"
  local stamped_out="$2"
  "$BENCH_BIN" --json --root "$REPO_ROOT" --warmup "$WARMUP" --reps "$REPS" --music-render "$MUSIC_BIN" > "$raw_out"
  python3 - "$AXES_JSON" "$raw_out" "$stamped_out" "$ROOFLINE_BIN" "$BENCH_BIN" "$MUSIC_BIN" <<'PY'
import hashlib, json, os, pathlib, platform, sys

axes_path, raw_path, out_path, roof_bin, bench_bin, music_bin = sys.argv[1:7]
axes = json.loads(pathlib.Path(axes_path).read_text().strip().splitlines()[0])
load_1m = round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None
axes_plausible = (
    axes["bandwidth_single_gbs"] >= 5.0
    and axes["peak_single_gflops"] >= 5.0
    and axes["bandwidth_all_core_gbs"] >= 0.5 * axes["bandwidth_single_gbs"]
    and axes["peak_all_core_gflops"] >= 0.5 * axes["peak_single_gflops"]
)

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

bench_sha = sha256_file(bench_bin)
music_sha = sha256_file(music_bin)
roof_sha = sha256_file(roof_bin)
os_name = "macos" if platform.system() == "Darwin" else platform.system().lower()
arch_name = "aarch64" if platform.machine() in ("arm64", "aarch64") else platform.machine()

rows = []
for ln in pathlib.Path(raw_path).read_text().splitlines():
    if not ln.strip():
        continue
    row = json.loads(ln)
    row["schema"] = "frankensim.coupled-bench-receipt.v1"
    row["bead"] = "frankensim-rc-1109-root-3gc12.15.4"
    row["machine_fingerprint"] = axes["fingerprint"]
    row["cpu_brand"] = axes.get("cpu_brand") or axes["cpu"]
    row["logical_cpus"] = axes["logical_cpus"]
    row["os"] = os_name
    row["arch"] = arch_name
    row["firmware"] = f"{platform.system()}-{platform.release()}"
    row["axes"] = {
        "bandwidth_single_gbs": axes["bandwidth_single_gbs"],
        "bandwidth_all_core_gbs": axes["bandwidth_all_core_gbs"],
        "peak_single_gflops": axes["peak_single_gflops"],
        "peak_all_core_gflops": axes["peak_all_core_gflops"],
        "plausible": axes_plausible,
        "host_load_1m": load_1m,
    }
    row["binary_sha256"] = music_sha if row["workload"] == "instrument_note_reed" else bench_sha
    row["roofline_binary_sha256"] = roof_sha
    rows.append(row)

pathlib.Path(out_path).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
PY
}

RUN1_JSONL="$ARTIFACT_DIR/run1.jsonl"
run_pass "$ARTIFACT_DIR/raw1.jsonl" "$RUN1_JSONL"

REPEAT_ARGS=()
if [[ "$REPEATABILITY" -eq 1 ]]; then
  RUN2_JSONL="$ARTIFACT_DIR/run2.jsonl"
  run_pass "$ARTIFACT_DIR/raw2.jsonl" "$RUN2_JSONL"
  REPEAT_ARGS=(--repeat "$RUN2_JSONL")
fi

if [[ -n "$RETAIN_DIR" ]]; then
  mkdir -p "$RETAIN_DIR"
  python3 - "$RUN1_JSONL" "$RETAIN_DIR" <<'PY'
import json, pathlib, sys

run1 = pathlib.Path(sys.argv[1])
ret = pathlib.Path(sys.argv[2])
rows = [json.loads(ln) for ln in run1.read_text().splitlines() if ln.strip()]
quiet = bool(rows[0].get("axes", {}).get("plausible", False))
noise_band = 0.30 if quiet else 0.50
slowdown_lim = 1.50 if quiet else 1.75
bands = {
    "schema": "frankensim.coupled-bench-bands.v1",
    "bead": "frankensim-rc-1109-root-3gc12.15.4",
    "policy": "Opt-in same-host/same-profile regression bands: fails nonzero on wall slowdown, peak RSS growth, alloc/step growth, plan_hash drift, or repeatability spread beyond noise_band_ratio.",
    "reference_host": {
        "machine_fingerprint": rows[0]["machine_fingerprint"],
        "cpu_brand": rows[0]["cpu_brand"],
        "logical_cpus": rows[0]["logical_cpus"],
        "os": rows[0]["os"],
        "arch": rows[0]["arch"],
        "build_profile": rows[0]["build_profile"],
        "axes_plausible": quiet,
        "host_load_1m": rows[0].get("axes", {}).get("host_load_1m"),
    },
    "workloads": [],
}
for r in rows:
    wl = r["workload"]
    (ret / f"{wl}.jsonl").write_text(json.dumps(r, sort_keys=True) + "\n")
    alloc_base = r.get("allocs_per_step")
    alloc_lim = round(max(2.0, 0.25 * alloc_base + 2.0), 4) if alloc_base is not None else None
    bands["workloads"].append({
        "workload": wl,
        "baseline_wall_s": round(r["wall_s"], 6),
        "max_slowdown_ratio": slowdown_lim,
        "noise_band_ratio": noise_band,
        "baseline_peak_rss_bytes": r["peak_rss_bytes"],
        "max_rss_ratio": 1.50,
        "baseline_allocs_per_step": alloc_base,
        "max_alloc_increase_per_step": alloc_lim,
    })
(ret / "regression-bands.json").write_text(json.dumps(bands, indent=2, sort_keys=True) + "\n")
print(f"RETAINED 5 coupled workload receipts + regression-bands.json in {ret}")
PY
  BANDS_FILE="$RETAIN_DIR/regression-bands.json"
fi

[[ -f "$BANDS_FILE" ]] || die "regression-bands file not found: $BANDS_FILE"
"$ROOFLINE_BIN" check-coupled --bands "$BANDS_FILE" --receipts "$RUN1_JSONL" "${REPEAT_ARGS[@]}" | tee "$ARTIFACT_DIR/verdicts.jsonl"
printf 'coupled_perf_lane result=pass elapsed_s=%s workloads=5\n' "$SECONDS"
