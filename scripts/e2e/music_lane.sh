#!/usr/bin/env bash
# Music-program e2e lane engine (music bead frankensim-music-v8-root-3ez8g.16).
#
# Renders ONE pinned fixture through the committed music_render binary,
# proves same-host replay (two renders, byte-identical WAV + sidecar),
# checks the never-overwrite refusal arm, and emits one JSON-lines
# receipt per stage plus a terminal receipt chaining them. Artifacts
# (WAV + provenance sidecar) are the retained evidence.
#
# This validates software determinism and encoding law only. It is not
# a physical-validation, realism, or listening claim; those live in the
# claims registry's gates and listening receipts.
#
# Baseline discipline: WAV hashes are ONE-HOST bit-deterministic (the
# music stack claims no cross-ISA replay; zero cross-ISA goldens exist).
# The committed baseline in scripts/e2e/music-baselines.json is therefore
# compared as a NOTE by default (verdict matched|drifted|no-baseline) and
# enforced only under --enforce-baseline (the recording host / CI lane).
# A drift under enforcement is a golden event: explain the semantic cause
# and update the baseline in the same commit, never loosen the check.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

readonly BASELINES="scripts/e2e/music-baselines.json"

FIXTURE=""
OUT_DIR=""
BINARY=""
SECONDS_ARG="0.25"
ENFORCE_BASELINE=0
DRY_RUN=0
QUALIFICATION_LOG=""
CHAIN_PAGE=""

usage() {
  printf '%s\n' \
    'usage: scripts/e2e/music_lane.sh --fixture <reed|reed-graph|string|reed-flanged-baffled|modal-broadband|midi-reed|r13-wind> --out-dir PATH [options]' \
    '' \
    'Options:' \
    '  --binary PATH        music_render executable (default: auto-discover under' \
    '                       $CARGO_TARGET_DIR or target/, debug then release).' \
    '  --seconds S          Render length in seconds (default 0.25).' \
    '  --chain PAGE         Process the replay through this Iowa session in FRANKENSIM_REFERENCE_DIR.' \
    '                       Requires Python with NumPy, ffmpeg and IRP_LIBRARY for gap-only sessions.' \
    '  --qualification-log PATH  Native baffled_pressure test stdout (required for reed-flanged-baffled).' \
    '  --enforce-baseline   Fail (not note) on baseline hash drift for this host lane.' \
    '  --dry-run            Validate inputs, print the plan, create nothing.' \
    '  -h|--help            This help.' \
    '' \
    'The out dir must not exist; the lane creates it and refuses to overwrite' \
    'evidence. Receipts go to <out-dir>/receipts.jsonl.'
}

die() {
  printf '{"suite":"music-e2e","lane":"%s","verdict":"refused","elapsed_s":%s,"reason":"%s"}\n' \
    "${FIXTURE:-unset}" "$SECONDS" "$*" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fixture) [[ $# -ge 2 ]] || die '--fixture requires a lane name'; FIXTURE="$2"; shift 2 ;;
    --out-dir) [[ $# -ge 2 ]] || die '--out-dir requires a path'; OUT_DIR="$2"; shift 2 ;;
    --binary)  [[ $# -ge 2 ]] || die '--binary requires a path'; BINARY="$2"; shift 2 ;;
    --seconds) [[ $# -ge 2 ]] || die '--seconds requires a number'; SECONDS_ARG="$2"; shift 2 ;;
    --chain) [[ $# -ge 2 && -n "$2" ]] || die '--chain requires a session page'; CHAIN_PAGE="$2"; shift 2 ;;
    --qualification-log) [[ $# -ge 2 ]] || die '--qualification-log requires a path'; QUALIFICATION_LOG="$2"; shift 2 ;;
    --enforce-baseline) ENFORCE_BASELINE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

case "$FIXTURE" in
  reed|reed-graph|string|reed-flanged-baffled|modal-broadband|midi-reed|r13-wind) ;;
  *) die 'unknown fixture' ;;
esac
[[ -n "$OUT_DIR" ]] || die '--out-dir is required'
[[ ! -e "$OUT_DIR" ]] || die "refusing to overwrite existing out dir: $OUT_DIR"
if [[ -n "$CHAIN_PAGE" ]]; then
  [[ "$FIXTURE" != midi-reed && "$FIXTURE" != modal-broadband ]] || die '--chain requires a single replay WAV'
  [[ -d "${FRANKENSIM_REFERENCE_DIR:-}" ]] || die 'IRPCHAIN_AMBIENT_MISSING: set FRANKENSIM_REFERENCE_DIR'
  [[ "$CHAIN_PAGE" != -* ]] || die '--chain requires a session page'
fi
if [[ "$FIXTURE" == "r13-wind" ]]; then
  [[ "$SECONDS_ARG" == "0.25" ]] || die 'r13-wind owns its lowered 0.25 s duration; omit --seconds'
fi
ON_AXIS_ERROR=""
if [[ "$FIXTURE" == "reed-flanged-baffled" ]]; then
  [[ "$SECONDS_ARG" == "0.25" ]] || die 'reed-flanged-baffled duration is pinned to 0.25 s in its performance file'
  [[ -f "$QUALIFICATION_LOG" ]] || die 'reed-flanged-baffled requires --qualification-log from the native baffled_pressure qualification tests'
  ON_AXIS_ERROR="$(python3 -I -c '
import json,sys
rows=[]
for line in open(sys.argv[1]):
    # libtest --nocapture prints a test first row after its "test name ... " prefix.
    start=line.find("{\"case\"")
    if start<0: continue
    row=json.loads(line[start:].strip())
    if row.get("case")=="baffled_pressure_on_axis_piston": rows.append(row)
assert len(rows)==3 and {r["rung"] for r in rows}=={2,10,100}
assert all(r["verdict"]=="pass" and r["tol"]==1e-3 and 0<=r["err"]<=1e-3 for r in rows)
print(max(r["err"] for r in rows))' "$QUALIFICATION_LOG")" || die 'on-axis qualification is missing or outside its 1e-3 relative band'
fi

if [[ -z "$BINARY" ]]; then
  for candidate in \
    "${CARGO_TARGET_DIR:-target}/debug/music_render" \
    "${CARGO_TARGET_DIR:-target}/release/music_render" \
    "target/debug/music_render" "target/release/music_render"; do
    if [[ -x "$candidate" ]]; then BINARY="$candidate"; break; fi
  done
fi
[[ -n "$BINARY" && -x "$BINARY" ]] || \
  die 'music_render binary not found; build it (cargo build -p fs-couple --bin music_render) or pass --binary'

if [[ "$FIXTURE" == "midi-reed" ]]; then
  [[ "$SECONDS_ARG" == "0.25" ]] || die 'midi-reed owns its authored 0.5 s score duration; omit --seconds'
  args=(--out-dir "$OUT_DIR" --binary "$BINARY")
  if [[ "$DRY_RUN" == 1 ]]; then args+=(--dry-run); fi
  if [[ "$ENFORCE_BASELINE" == 1 ]]; then args+=(--enforce-baseline); fi
  exec bash scripts/e2e/midi_reed_lane.sh "${args[@]}"
fi

if [[ "$FIXTURE" == "modal-broadband" ]]; then
  [[ "$SECONDS_ARG" == "0.25" && "$ENFORCE_BASELINE" == 0 ]] || die 'modal-broadband has a pinned 0.25 s replay window and uses the required native qualification log as its numerical baseline'
  args=(--out-dir "$OUT_DIR" --binary "$BINARY" --qualification-log "$QUALIFICATION_LOG")
  if [[ "$DRY_RUN" == 1 ]]; then args+=(--dry-run); fi
  exec bash scripts/e2e/music_modal_broadband.sh "${args[@]}"
fi

if [[ $DRY_RUN -eq 1 ]]; then
  printf '{"suite":"music-e2e","lane":"%s","verdict":"dry-run","binary":"%s","seconds":%s,"out_dir":"%s"}\n' \
    "$FIXTURE" "$BINARY" "$SECONDS_ARG" "$OUT_DIR"
  exit 0
fi

mkdir -p "$OUT_DIR"
RECEIPTS="$OUT_DIR/receipts.jsonl"
: > "$RECEIPTS"

RUN_HEAD="$(git rev-parse HEAD)"
RUN_DIRTY="$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
RUN_HOST="$(uname -n)"
RUN_COMMAND="$BINARY $FIXTURE --seconds $SECONDS_ARG"
if [[ "$FIXTURE" == "reed-flanged-baffled" ]]; then
  RUN_COMMAND="$BINARY wind crates/fs-couple/examples/reed-flanged-baffled.performance OUT.wav --acceptance"
fi
R13_DESC="data/instruments/descriptions/clarinet/description.tsv"
R13_PERF="$OUT_DIR/r13-b4.performance"
R13_META_JSON=""
if [[ "$FIXTURE" == "r13-wind" ]]; then
  RUN_COMMAND="$BINARY wind $R13_PERF OUT.wav"
  R13_META_JSON="$(python3 -I - "$R13_DESC" "$R13_PERF" <<'PY'
import csv, json, math, os, sys
sys.path.insert(0, "data/instruments/descriptions")
import lower_reed_performance as lrp

desc_path, out_path = sys.argv[1], sys.argv[2]
desc = lrp.read_description(desc_path)
spec_dir = lrp.need(desc, "specimen_dir")
dims = lrp.dimensions(spec_dir)
chart = lrp.table(lrp.need(desc, "fingering_chart"), "frankensim.specimen-fingerings.v1")
row = next((r for r in chart if r["fingering"] == "b4"), None)
if row is None:
    raise SystemExit("b4 fingering missing from chart")
open_holes = {int(h) for h in row["open_holes"].split(",") if h and h != "-"}
segs = lrp.duct_records(desc, dims, open_holes)
cap = 256
if len(segs) > cap:
    raise SystemExit(f"segment cap exceeded: {len(segs)} > {cap}")

rest = float(lrp.need(desc, "reed.rest_opening_m"))
width = float(lrp.need(desc, "reed.width_m"))
ka = float(lrp.need(desc, "reed.stiffness_per_area_pa_m"))
sr = float(lrp.need(desc, "reed.effective_area_m2"))
ma = float(lrp.need(desc, "reed.mass_per_area_kg_m2"))
g = float(lrp.need(desc, "reed.damping_rate_1_s"))
closing = ka * rest
k = ka * sr
m = ma * sr
zeta = g / (2.0 * math.sqrt(k / m))
blow = float(lrp.need(desc, "reed.operating_blowing_pa"))

lines = [
    "frankensim-reed-performance-v1",
    "audio 48000 12000 20",
    f"ambient pack {lrp.need(desc, 'ambient.gas_pack')}",
    f"reed {rest} {width} {closing} {m} {k} {zeta}",
    lrp.need(desc, "observer.record"),
    f"exterior {lrp.need(desc, 'exterior.temperature_k')} {lrp.need(desc, 'exterior.pressure_pa')} {lrp.need(desc, 'exterior.relative_humidity')}",
    f"observer_law {lrp.need(desc, 'observer.law')}",
    f"termination {lrp.need(desc, 'observer.termination')}",
    f"segments {len(segs)}",
    *segs,
    f"compile_limits {lrp.need(desc, 'compile_limits')}",
    "schedule",
    "frankensim-gesture-schedule-v1",
    "control_rate_hz\t1000",
    "tracks\t1",
    "track\tblow\tblowing-pressure",
    "initial\tpressure-pa\t0e0",
    "events\t1",
    f"event\t1e-2\t2e-2\tpressure-pa\t{lrp.exp(blow)}",
]
with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")

print(json.dumps({
    "configuration": "b4",
    "segment_count": len(segs),
    "segment_cap": cap,
    "validator_verdict": "admitted",
    "admitted_band_hz": [100.0, 1900.0],
    "limitations": [
        "u-undercut: tone-hole undercuts not modelled in compact T-junction",
        "u-pad-geometry: pad diameter and key rise not modelled",
        "u-mouthpiece-interior: Vandoren M30 equivalent-volume cylinder",
        "u-vamp-map: lumped reed rather than spatial cane vamp profile",
        "cli-path-br04: 5 Pa sample -1 prime and flanged-pipe bell reduction",
    ],
}, separators=(",", ":")))
PY
)" || die 'failed to lower r13-wind performance'
  if command -v b3sum >/dev/null 2>&1; then
    R13_DESC_B3="$(b3sum --no-names "$R13_DESC")"
    R13_PERF_B3="$(b3sum --no-names "$R13_PERF")"
  else
    R13_DESC_B3="$(sha256sum "$R13_DESC" | awk '{print $1}')"
    R13_PERF_B3="$(sha256sum "$R13_PERF" | awk '{print $1}')"
  fi
fi
receipt() {
  python3 -I -c 'import json,sys; row=json.loads(sys.argv[1]); row.setdefault("lane", sys.argv[7]); row.update(git_sha=sys.argv[2],dirty=int(sys.argv[3])!=0,host=sys.argv[4],command=sys.argv[5],profile="supplied-binary",elapsed_s=int(sys.argv[6])); row.setdefault("contact_law_source","none/contact-free-string-control" if row.get("lane")=="string" else "not-retained-in-this-receipt"); [row.setdefault(key,None) for key in ("k_per_measure","alpha","chi","weight_measure","card_hash")]; print(json.dumps(row,separators=(",",":")))' \
    "$1" "$RUN_HEAD" "$RUN_DIRTY" "$RUN_HOST" "$RUN_COMMAND" "$SECONDS" "$FIXTURE" | tee -a "$RECEIPTS"
}

render() {
  if [[ "$FIXTURE" == "reed-flanged-baffled" ]]; then
    "$BINARY" wind crates/fs-couple/examples/reed-flanged-baffled.performance "$1" --acceptance
  elif [[ "$FIXTURE" == "r13-wind" ]]; then
    "$BINARY" wind "$R13_PERF" "$1"
  else
    "$BINARY" "$FIXTURE" "$1" --seconds "$SECONDS_ARG"
  fi
}

if [[ "$FIXTURE" == "r13-wind" ]]; then
  LOWER_ROW="$(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(stage="lower",description_blake3=sys.argv[2],lowered_performance_blake3=sys.argv[3]); print(json.dumps(d,separators=(",",":")))' "$R13_META_JSON" "$R13_DESC_B3" "$R13_PERF_B3")"
  receipt "$LOWER_ROW"
fi

hash_field() { # extract wav_blake3 from a provenance sidecar
  sed -n 's/.*"wav_blake3":"\([0-9a-f]*\)".*/\1/p' "$1"
}

# Stage 1+2: two independent renders (replay proof).
for run in a b; do
  WAV="$OUT_DIR/$FIXTURE-$run.wav"
  if ! render "$WAV" > "$OUT_DIR/render-$run.stdout"; then
    die "render $run refused; see $OUT_DIR/render-$run.stdout"
  fi
  [[ -s "$WAV" ]] || die "render $run produced no WAV"
  [[ -s "$OUT_DIR/$FIXTURE-$run.provenance.json" ]] || die "render $run produced no sidecar"
done
HASH_A="$(hash_field "$OUT_DIR/$FIXTURE-a.provenance.json")"
HASH_B="$(hash_field "$OUT_DIR/$FIXTURE-b.provenance.json")"
[[ -n "$HASH_A" && "$HASH_A" == "$HASH_B" ]] || \
  die "replay hash mismatch: $HASH_A vs $HASH_B (same-host determinism regression)"
cmp -s "$OUT_DIR/$FIXTURE-a.wav" "$OUT_DIR/$FIXTURE-b.wav" || \
  die 'replay byte mismatch: WAV files differ despite matching sidecars'
receipt "{\"stage\":\"replay\",\"lane\":\"$FIXTURE\",\"verdict\":\"bit-identical\",\"wav_blake3\":\"$HASH_A\",\"seconds\":$SECONDS_ARG}"

# The replay and baseline always refer to the unprocessed source.
if [[ -n "$CHAIN_PAGE" ]]; then
  CHAIN_ROW="$(python3 -I apps/instrument-lab/tools/instrgrade/chain.py apply \
    "$OUT_DIR/$FIXTURE-a.wav" "$OUT_DIR/$FIXTURE-chain.wav" "$CHAIN_PAGE" \
    --description "$FIXTURE/$HASH_A")" || die 'recording chain refused the replay'
  RUN_COMMAND="$RUN_COMMAND --chain $CHAIN_PAGE" receipt "$CHAIN_ROW"
fi

# Stage 3: the never-overwrite refusal arm must fire.
if render "$OUT_DIR/$FIXTURE-a.wav" \
    > "$OUT_DIR/refusal.stdout" 2>&1; then
  die 'overwrite refusal arm did not fire; the lane cannot trust the artifacts'
fi
REFUSAL_REASON='refuses to overwrite evidence'
if [[ "$FIXTURE" == "reed-flanged-baffled" || "$FIXTURE" == "r13-wind" ]]; then
  REFUSAL_REASON='output/sidecar paths must be distinct and must not already exist'
fi
grep -q "$REFUSAL_REASON" "$OUT_DIR/refusal.stdout" || \
  die 'overwrite refusal fired with the wrong reason'
receipt "{\"stage\":\"refusal-arm\",\"lane\":\"$FIXTURE\",\"verdict\":\"refused-as-required\"}"

# Stage 4: baseline comparison (note by default; gate under enforcement).
BASELINE_VERDICT="no-baseline"
BASELINE_FIXTURE="$FIXTURE"
if [[ "$FIXTURE" == "reed-graph" ]]; then BASELINE_FIXTURE=reed; fi
if [[ -f "$BASELINES" ]]; then
  RECORDED="$(sed -n "s/.*\"$BASELINE_FIXTURE\": *\"\([0-9a-f]*\)\".*/\1/p" "$BASELINES" | head -1)"
  if [[ -n "$RECORDED" ]]; then
    if [[ "$RECORDED" == "$HASH_A" ]]; then BASELINE_VERDICT="matched"; else BASELINE_VERDICT="drifted"; fi
  fi
fi
CHANGE_CAUSE=null
if [[ "$BASELINE_VERDICT" == "matched" ]]; then
  CHANGE_CAUSE="$(python3 -I -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])).get("baseline_change_causes", {}).get(sys.argv[2])))' "$BASELINES" "$BASELINE_FIXTURE")"
fi
receipt "{\"stage\":\"baseline\",\"lane\":\"$FIXTURE\",\"verdict\":\"$BASELINE_VERDICT\",\"recorded\":\"${RECORDED:-}\",\"observed\":\"$HASH_A\",\"determinism_class\":\"one-host\",\"change_cause\":$CHANGE_CAUSE}"
if [[ $ENFORCE_BASELINE -eq 1 && "$BASELINE_VERDICT" == "drifted" ]]; then
  die "baseline drift under enforcement: recorded ${RECORDED:-} vs observed $HASH_A (golden event: explain and update in the same commit)"
fi
if [[ $ENFORCE_BASELINE -eq 1 && "$FIXTURE" == "reed-flanged-baffled" && "$BASELINE_VERDICT" == "no-baseline" ]]; then
  die 'reed-flanged-baffled baseline has no native hash yet; record the first qualified one-host run before enforcement'
fi

if [[ "$FIXTURE" == "reed-flanged-baffled" ]]; then
  OBSERVATION="$(python3 -I -c 'import json,sys; p=json.load(open(sys.argv[1])); r=p["reed_input"]; o=r["outlet_receiver"]; assert r["observation_policy"]=="acceptance"; print(json.dumps(dict(stage="observation",observer="baffled_outlet",termination="flanged",rings=o["radial_rings"],angles=o["angular_points"],band_hz=o["maximum_frequency_hz"],filter_delay_samples=0,exterior_gas=o["gas"],on_axis_check_rel_err=float(sys.argv[2]),qualification=sys.argv[3],verdict="pass"),separators=(",",":")))' "$OUT_DIR/$FIXTURE-a.provenance.json" "$ON_AXIS_ERROR" "$QUALIFICATION_LOG")"
  receipt "$OBSERVATION"
fi

if [[ "$FIXTURE" == "reed-graph" ]]; then
  "$BINARY" reed "$OUT_DIR/reed-reference.wav" --seconds "$SECONDS_ARG" > "$OUT_DIR/reference.stdout" ||
    die 'hand-wired reed reference refused'
  REFERENCE="$(hash_field "$OUT_DIR/reed-reference.provenance.json")"
  if [[ "$HASH_A" != "$REFERENCE" ]] || ! cmp -s "$OUT_DIR/reed-graph-a.wav" "$OUT_DIR/reed-reference.wav"; then
    FIRST="$(python3 -I -c '
import itertools, sys, wave
with wave.open(sys.argv[1]) as graph, wave.open(sys.argv[2]) as reference:
    for sample in itertools.count():
        a, b = graph.readframes(1), reference.readframes(1)
        if a != b:
            print(sample)
            break
        if not a:
            print("null")
            break
' "$OUT_DIR/reed-graph-a.wav" "$OUT_DIR/reed-reference.wav")"
    receipt "{\"stage\":\"parity\",\"lane\":\"$FIXTURE\",\"verdict\":\"drifted\",\"wav_blake3\":\"$HASH_A\",\"reference_wav_blake3\":\"$REFERENCE\",\"first_divergent_sample\":$FIRST,\"seconds\":$SECONDS_ARG}"
    die 'reed graph differs from the hand-wired reference'
  fi
  receipt "{\"stage\":\"parity\",\"lane\":\"$FIXTURE\",\"verdict\":\"bit-identical\",\"wav_blake3\":\"$HASH_A\",\"reference_wav_blake3\":\"$REFERENCE\",\"first_divergent_sample\":null,\"seconds\":$SECONDS_ARG}"
fi

# Terminal receipt: chain the stages.
STAGES='["replay","refusal-arm","baseline"]'
if [[ "$FIXTURE" == "reed-flanged-baffled" ]]; then STAGES='["replay","refusal-arm","baseline","observation"]'; fi
if [[ "$FIXTURE" == "reed-graph" ]]; then STAGES='["replay","refusal-arm","baseline","parity"]'; fi
if [[ "$FIXTURE" == "r13-wind" ]]; then STAGES='["lower","replay","refusal-arm","baseline"]'; fi
if [[ -n "$CHAIN_PAGE" ]]; then STAGES="${STAGES/\"replay\"/\"replay\",\"chain\"}"; fi
if [[ "$FIXTURE" == "r13-wind" ]]; then
  TERM_ROW="$(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(stage="terminal",lane="r13-wind",verdict="green",stages=json.loads(sys.argv[2]),description_blake3=sys.argv[3],lowered_performance_blake3=sys.argv[4],wav_blake3=sys.argv[5],baseline=sys.argv[6],elapsed_s=int(sys.argv[7])); print(json.dumps(d,separators=(",",":")))' "$R13_META_JSON" "$STAGES" "$R13_DESC_B3" "$R13_PERF_B3" "$HASH_A" "$BASELINE_VERDICT" "$SECONDS")"
  receipt "$TERM_ROW"
else
  receipt "{\"stage\":\"terminal\",\"lane\":\"$FIXTURE\",\"verdict\":\"green\",\"stages\":$STAGES,\"wav_blake3\":\"$HASH_A\",\"baseline\":\"$BASELINE_VERDICT\",\"elapsed_s\":$SECONDS}"
fi
