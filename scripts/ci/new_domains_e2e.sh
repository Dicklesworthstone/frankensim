#!/usr/bin/env bash
# new-domains shared E2E runner (bead frankensim-ext-epic-gov-rjoq.8).
#
# Owns deterministic discovery, validation, isolation, execution, logging,
# and exit semantics for the E0a..E8 phase batteries. Phase batteries own
# fixtures, oracles, QoIs, tolerances, and promotion decisions in their
# versioned manifests at tests/e2e/new_domains/<phase>.toml; this runner
# never weakens a phase's scientific acceptance criteria.
#
# CLI:
#   Select exactly one --phase or --manifest in every mode.
#   --phase <e0a|e0b|e0c|e0d|e1|e2|e3|e4|e5|e6|e7|e8>
#   --case <id>            (repeatable; selects semantic case IDs)
#   --manifest <path>      (explicit repository-relative manifest)
#   --list                 (list selected cases, run nothing)
#   --check                (canonical validate spelling: source, manifest,
#                          route, capability, path, and schema closure
#                          WITHOUT production execution)
#   --validate-only        (compatibility alias of --check)
#   --self-test            (run only the source-closed runner fixtures)
#   --run smoke|full       (canonical run modes; full is the default;
#                          smoke executes only cases whose manifest
#                          declaration includes profiles = ["smoke"])
#   --output-dir <path>    (default: a fresh directory under the repo-local
#                           .e2e-out; never reused, never escaped)
#   --seed <u64>           (overrides a case seed ONLY if the manifest
#                           declares seed_overridable = true)
#   --max-wall-seconds <n> (tighten-only global budget override)
#   --negative <id>        (execute ONE immutable negative probe declared
#                           by the selected phase manifest's [[negative]];
#                           refuses undeclared ids)
#   --replay <receipt>     (artifact-only replay; canonical form REQUIRES
#                           --replay-input-root PATH --replay-output-root
#                           PATH: input read-only, output fresh and
#                           disjoint; equality, overlap, traversal, symlink
#                           escape, or preexisting output refuses BEFORE
#                           payload bytes are read)
#   --require-typed-obs    (replay requires native fs-obs evidence)
#   --cancel-after <s>     (cancel each case at a monotonic deadline, with
#                           TERM, bounded drain, and KILL escalation)
#   --determinism-repeat   (run repo-deterministic cases twice; stdout must
#                           agree byte-for-byte)
# EXIT CLASSES (stable):
#    0 every selected case reached its declared terminal authority/refusal
#   10 runner usage / manifest schema error
#   11 admission refusal mismatch (expected refusal did not match)
#   12 production failure (entry point failed where authority was expected)
#   13 scientific acceptance failure (checker command refused the result)
#   14 timeout / budget exhaustion (wall or output budget)
#   15 cancellation / drain failure
#   16 determinism mismatch
#   17 tamper / checker failure (replay disagreement, log truncation)
#   18 infrastructure unqualified (missing tool, non-file manifest, escape)
#
# A skipped, filtered, missing, or unqualified case NEVER counts as pass.
# Logging: bounded operational JSONL. Manifests with obs_event_identity_version
# additionally require a native fs-obs journal. Build the release fs-obs-journal
# binary or set FS_OBS_JOURNAL_BIN to its absolute path.
# Operational event cardinality per invocation:
# exactly one run-start and one run-terminal (first/last); one
# case-selected and one case-terminal per selected case; paired
# attempt-started/attempt-terminal per attempt; paired
# stage-started/stage-terminal per begun stage; exactly one summary after
# all case terminals; at most one first-divergence per case. Semantic rows
# carry no wall-clock timestamps or durations; the operational `at` field
# is transport metadata, and elapsed time lives only in the volatile
# per-case sidecar. Logs written before the cardinality contract replay as
# a typed refusal (schema migration is explicit, never silent).
set -u -o pipefail

SCHEMA_VERSION="frankensim.new-domains.case-manifest.v1"
LOG_SCHEMA="frankensim.new-domains.runner-log.v1"
SUMMARY_SCHEMA="frankensim.new-domains.runner-summary.v2"
OBS_IDENTITY_DOMAIN="org.frankensim.fs-obs.event-content.v10"
PHASES="e0a e0b e0c e0d e1 e2 e3 e4 e5 e6 e7 e8"

EXIT_OK=0
EXIT_USAGE=10
EXIT_ADMISSION=11
EXIT_PRODUCTION=12
EXIT_ACCEPTANCE=13
EXIT_BUDGET=14
EXIT_CANCEL=15
EXIT_DETERMINISM=16
EXIT_TAMPER=17
EXIT_UNQUALIFIED=18

# LITERAL HARD CAPS (acceptance contract). Declared manifest budgets may
# only tighten these ceilings; crossing any cap yields its stable typed
# nonzero exit class, preserves already committed bounded evidence, drains
# children, and can never be reported as pass.
CAP_CASES_PER_MANIFEST=256
CAP_SELECTED_CASES=256
CAP_RECORDS_PER_CASE=100000
CAP_RECORDS_PER_RUN=2000000
CAP_EVENT_BYTES=65536
CAP_DIAGNOSTIC_BYTES=16384
CAP_ARTIFACTS_PER_CASE=256
CAP_ARTIFACTS_PER_RUN=16384
CAP_ARTIFACT_INDEX_BYTES=16777216
CAP_CHILD_OUTPUT_BYTES=67108864

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"

RUNNER_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
CHILD_SUPERVISOR="$REPO_ROOT/scripts/ci/new_domains_child.py"
OBS_BRIDGE="$REPO_ROOT/scripts/ci/new_domains_observe.py"
OBS_BINARY="${FS_OBS_JOURNAL_BIN:-$REPO_ROOT/target/release/fs-obs-journal}"
die() { # class message
  local class="$1"; shift
  printf 'new-domains-e2e: ERROR class=%s: %s\n' "$class" "$*" >&2
  exit "$class"
}

command -v python3 >/dev/null 2>&1 || die "$EXIT_UNQUALIFIED" "python3 (tomllib) is required"

PHASE="" MANIFEST="" SELECTOR="" LIST=0 CHECK=0 OUTPUT_DIR="" SEED="" MAX_WALL="" REPLAY=""
REPLAY_IN_ROOT="" REPLAY_OUT_ROOT="" CANCEL_AFTER="" DETERMINISM_REPEAT=0
REQUIRE_TYPED_OBS=0
RUN_MODE="" NEGATIVE="" SELFTEST=0
declare -a CASES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --phase|--manifest)
      [ $# -ge 2 ] && [ -n "$2" ] || die "$EXIT_USAGE" "$1 needs a value"
      [ -z "$SELECTOR" ] || die "$EXIT_USAGE" "select exactly one --phase or --manifest"
      SELECTOR="$1"
      if [ "$1" = "--phase" ]; then PHASE="$2"; else MANIFEST="$2"; fi
      shift 2 ;;
    --case) [ $# -ge 2 ] || die "$EXIT_USAGE" "--case needs a value"; CASES+=("$2"); shift 2 ;;
    --list) LIST=1; shift ;;
    --check) CHECK=1; shift ;;
    --validate-only) CHECK=1; shift ;;  # compatibility alias of --check
    --self-test) SELFTEST=1; shift ;;
    --run) [ $# -ge 2 ] || die "$EXIT_USAGE" "--run needs a value"; RUN_MODE="$2"; shift 2 ;;
    --negative) [ $# -ge 2 ] || die "$EXIT_USAGE" "--negative needs a value"; NEGATIVE="$2"; shift 2 ;;
    --output-dir) [ $# -ge 2 ] || die "$EXIT_USAGE" "--output-dir needs a value"; OUTPUT_DIR="$2"; shift 2 ;;
    --seed) [ $# -ge 2 ] || die "$EXIT_USAGE" "--seed needs a value"; SEED="$2"; shift 2 ;;
    --max-wall-seconds) [ $# -ge 2 ] || die "$EXIT_USAGE" "--max-wall-seconds needs a value"; MAX_WALL="$2"; shift 2 ;;
    --replay) [ $# -ge 2 ] || die "$EXIT_USAGE" "--replay needs a value"; REPLAY="$2"; shift 2 ;;
    --replay-input-root) [ $# -ge 2 ] || die "$EXIT_USAGE" "--replay-input-root needs a value"; REPLAY_IN_ROOT="$2"; shift 2 ;;
    --replay-output-root) [ $# -ge 2 ] || die "$EXIT_USAGE" "--replay-output-root needs a value"; REPLAY_OUT_ROOT="$2"; shift 2 ;;
    --require-typed-obs) REQUIRE_TYPED_OBS=1; shift ;;
    --cancel-after) [ $# -ge 2 ] || die "$EXIT_USAGE" "--cancel-after needs a value"; CANCEL_AFTER="$2"; shift 2 ;;
    --determinism-repeat) DETERMINISM_REPEAT=1; shift ;;
    *) die "$EXIT_USAGE" "unknown argument: $1" ;;
  esac
done

if [ -n "$SEED" ] && ! printf '%s' "$SEED" | grep -Eq '^[0-9]{1,20}$'; then
  die "$EXIT_USAGE" "--seed must be an unsigned integer, got: $SEED"
fi
if [ -n "$MAX_WALL" ] && ! printf '%s' "$MAX_WALL" | grep -Eq '^[1-9][0-9]{0,8}$'; then
  die "$EXIT_USAGE" "--max-wall-seconds must be a positive integer"
fi
if [ -n "$CANCEL_AFTER" ] && ! printf '%s' "$CANCEL_AFTER" | grep -Eq '^[1-9][0-9]{0,4}$'; then
  die "$EXIT_USAGE" "--cancel-after must be a positive integer (seconds)"
fi
[ -n "$SELECTOR" ] || die "$EXIT_USAGE" "select exactly one --phase or --manifest"
if [ "$SELECTOR" = "--phase" ]; then
  case "$PHASE" in
    *[!a-z0-9]*) die "$EXIT_USAGE" "phase must be one admitted slug" ;;
  esac
  case " $PHASES " in
    *" $PHASE "*) : ;;
    *) die "$EXIT_USAGE" "unknown phase: $PHASE (admitted: $PHASES)" ;;
  esac
  MANIFEST="tests/e2e/new_domains/$PHASE.toml"
fi
if [ -n "$RUN_MODE" ]; then
  case "$RUN_MODE" in
    smoke|full) : ;;
    *) die "$EXIT_USAGE" "--run must be 'smoke' or 'full', got: $RUN_MODE" ;;
  esac
fi
if [ -n "$NEGATIVE" ] && ! printf '%s' "$NEGATIVE" | grep -Eq '^[a-z0-9][a-z0-9-]{2,63}$'; then
  die "$EXIT_USAGE" "--negative id is not a stable slug: $NEGATIVE"
fi
if [ -n "$REPLAY" ]; then
  [ -n "$REPLAY_IN_ROOT" ] || die "$EXIT_USAGE" "--replay requires --replay-input-root (canonical form)"
  [ -n "$REPLAY_OUT_ROOT" ] || die "$EXIT_USAGE" "--replay requires --replay-output-root (canonical form)"
fi
if [ -z "$REPLAY" ]; then
  [ -z "$REPLAY_IN_ROOT" ] || die "$EXIT_USAGE" "--replay-input-root is only valid with --replay"
  [ -z "$REPLAY_OUT_ROOT" ] || die "$EXIT_USAGE" "--replay-output-root is only valid with --replay"
  [ "$REQUIRE_TYPED_OBS" -eq 0 ] || die "$EXIT_USAGE" "--require-typed-obs is only valid with --replay"
fi

# Validate path components before opening any manifest or reserving output.
# Explicit manifests use paths relative to the physical repository root.
repository_path() {
  python3 - "$REPO_ROOT" "$1" "$2" <<'PYEOF'
from pathlib import Path
import sys

root, purpose, raw = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
is_output = purpose == "output"

def refuse(cls, reason):
    print(f"new-domains-e2e: ERROR class={cls}: {reason}", file=sys.stderr)
    sys.exit(cls)

path = Path(raw)
if (path.is_absolute() and not is_output) or ".." in path.parts or any(ord(c) < 32 or ord(c) == 127 for c in raw):
    refuse(18 if is_output else 10, f"invalid repository {purpose} path")
path = root / path
if path == root or not path.is_relative_to(root):
    refuse(18 if is_output else 10, f"{purpose} path must stay inside the repository")
current = root
for part in path.relative_to(root).parts:
    current /= part
    if current.is_symlink():
        refuse(18 if is_output else 10, f"{purpose} path contains a symbolic link")
if is_output:
    try:
        path.mkdir(parents=True)
    except OSError:
        refuse(18, "could not reserve a fresh output directory")
elif path.suffix != ".toml":
    refuse(10, "manifest path must name a .toml file")
elif purpose == "manifest" and not path.is_file():
    refuse(18, "manifest is not a regular file")
print(path)
PYEOF
}

# ---------------------------------------------------------------- replay --
# Artifact-only replay. The input root is read-only and must contain the
# receipt; the output root must be a fresh, repository-contained, disjoint
# destination. Refuse paths before reading payloads. Reserve output only
# after the case identities and retained verdicts agree.
if [ -n "$REPLAY" ]; then
  REPLAY_MANIFEST="$(repository_path replay-manifest "$MANIFEST")" || exit $?
  python3 -B - "$REPLAY" "$REPO_ROOT" "$REPLAY_IN_ROOT" "$REPLAY_OUT_ROOT" "$LOG_SCHEMA" "$SUMMARY_SCHEMA" \
    "$OBS_IDENTITY_DOMAIN" "${REPLAY_MANIFEST#"$REPO_ROOT"/}" "$CAP_RECORDS_PER_RUN" \
    "$CAP_RECORDS_PER_CASE" "$CAP_EVENT_BYTES" "$CAP_SELECTED_CASES" "$CAP_ARTIFACT_INDEX_BYTES" \
    "$OBS_BINARY" "$REQUIRE_TYPED_OBS" <<'PYEOF'
import collections, hashlib, json, os, sys

receipt_arg, repo_root, in_root, out_root, log_schema, summary_schema, obs_domain, manifest = sys.argv[1:9]
run_cap, case_cap, event_cap, case_count_cap, summary_cap = map(int, sys.argv[9:14])
obs_binary, require_typed = sys.argv[14:]
sys.path.insert(0, os.path.join(repo_root, "scripts", "ci"))
import new_domains_observe as observation

def refuse(cls, msg):
    print(f"replay refusal class={cls}: {msg}", file=sys.stderr)
    sys.exit(int(cls))

def real(p):
    return os.path.realpath(os.path.abspath(p))

ri, ro = real(in_root), real(out_root)
for p in (in_root, out_root):
    rp = real(p)
    if not (rp == real(repo_root) or rp.startswith(real(repo_root) + os.sep)):
        refuse(18, f"path escapes the repository: {p}")
if ri == ro:
    refuse(18, "replay input and output roots must be disjoint (equal after resolution)")
if ro.startswith(ri + os.sep) or ri.startswith(ro + os.sep):
    refuse(18, "replay input and output roots overlap (nested)")
if not os.path.isdir(in_root):
    refuse(18, f"replay input root is not a directory: {in_root}")
if os.path.lexists(out_root):
    refuse(18, f"replay output root already exists (must be fresh): {out_root}")

receipt_path = real(receipt_arg)
if not receipt_path.startswith(ri + os.sep):
    refuse(18, "receipt must live inside the replay input root")
if not os.path.isfile(receipt_path):
    refuse(18, f"replay receipt not found: {receipt_arg}")

# Payload is read only after the containment/disjointness preconditions.
def object_from_bytes(data, role):
    try:
        value = json.loads(data)
    except (TypeError, ValueError, RecursionError):
        refuse(17, f"{role} is not valid JSON")
    if not isinstance(value, dict):
        refuse(17, f"{role} must be a JSON object")
    return value

with open(receipt_path, "rb") as fh:
    summary_bytes = fh.read(summary_cap + 1)
if len(summary_bytes) > summary_cap:
    refuse(14, "retained summary exceeds its byte cap")
summary = object_from_bytes(summary_bytes, "retained summary")
if summary.get("schema") != summary_schema:
    refuse(17, "unknown retained summary schema")
if summary.get("truncated"):
    refuse(14, "retained summary is truncated")
log_rel = summary.get("log_file", "")
if not isinstance(log_rel, str) or not log_rel or os.path.isabs(log_rel) or "\0" in log_rel:
    refuse(17, "invalid retained log path")
log_path = os.path.realpath(os.path.join(os.path.dirname(receipt_path), log_rel))
if not log_path.startswith(ri + os.sep):
    refuse(17, "recorded log path escapes the replay input root")
if not os.path.isfile(log_path):
    refuse(17, "recorded log file missing")

def case_event(event, kind, cases):
    case = event.get("case")
    if not isinstance(case, str) or not 3 <= len(case) <= 64:
        refuse(17, "invalid retained case id")
    if kind == "case-selected":
        if case in cases or event.get("manifest") != manifest:
            refuse(17, "duplicate retained case or different manifest")
        if len(cases) >= case_count_cap:
            refuse(14, "selected case cap exceeded in retained log")
        cases[case] = {"records": 1, "attempts": 0, "open_attempt": None,
                       "stage": None, "terminal": None, "diverged": False}
        return
    if case not in cases or cases[case]["terminal"] is not None:
        refuse(17, "case event outside its selected lifecycle")
    st = cases[case]
    st["records"] += 1
    if st["records"] > case_cap:
        refuse(14, "record cap exceeded for a retained case")
    if kind == "attempt-started":
        st["attempts"] += 1
        if st["open_attempt"] is not None or event.get("attempt") != str(st["attempts"]):
            refuse(17, "misplaced attempt-started")
        st["open_attempt"] = event["attempt"]
    elif kind == "attempt-terminal":
        if st["open_attempt"] is None or st["stage"] is not None or event.get("attempt") != st["open_attempt"]:
            refuse(17, "unpaired attempt-terminal")
        st["open_attempt"] = None
    elif kind == "stage-started":
        stage = event.get("stage")
        if st["open_attempt"] is None or st["stage"] is not None or not isinstance(stage, str) or not stage:
            refuse(17, "misplaced stage-started")
        st["stage"] = stage
    elif kind == "stage-terminal":
        if st["stage"] is None or event.get("stage") != st["stage"]:
            refuse(17, "unpaired stage-terminal")
        st["stage"] = None
    elif kind == "first-divergence":
        if st["open_attempt"] is None or st["diverged"]:
            refuse(17, "duplicate or misplaced first-divergence")
        st["diverged"] = True
    elif kind in ("case-cancel-request", "case-cancel-drained"):
        if st["open_attempt"] is None:
            refuse(17, "cancellation evidence outside an open attempt")
    elif kind == "case-terminal":
        status = event.get("status")
        if st["open_attempt"] is not None or status not in ("passed", "expected-refused", "failed", "cancelled", "unqualified", "not-run"):
            refuse(17, "misplaced case-terminal or unsupported disposition")
        st["terminal"] = status
    else:
        refuse(17, "unsupported case event")

digest = hashlib.sha256()
cases = {}
head = None
declared_count = None
log_summary = None
terminal = None
projection = None
with open(log_path, "rb") as log:
    for seq, line in enumerate(iter(lambda: log.readline(event_cap + 1), b""), 1):
        if seq > run_cap or len(line) > event_cap:
            refuse(14, "retained log exceeds a record or event byte cap")
        if not line.endswith(b"\n"):
            refuse(17, "unterminated retained log record")
        digest.update(line)
        event = object_from_bytes(line, "retained log record")
        if event.get("schema") != log_schema or event.get("obs_identity_domain") != obs_domain:
            refuse(17, "retained event schema or identity domain mismatch")
        if type(event.get("seq")) is not int or event["seq"] != seq:
            refuse(17, "noncontiguous retained event sequence")
        kind = event.get("event")
        if seq == 1:
            head = event.get("head_sha")
            declared_count = event.get("case_count")
            if kind != "run-start" or not isinstance(head, str):
                refuse(17, "first retained event must declare the run and its source")
            try:
                projection = observation.from_header(event, case_count_cap)
            except observation.Refusal as error:
                refuse(error.exit_class, str(error))
        elif event.get("head_sha") != head or terminal is not None:
            refuse(17, "mixed-run or post-terminal retained event")
        elif log_summary is not None:
            if kind != "run-terminal":
                refuse(17, "summary must immediately precede run-terminal")
            terminal = event
        elif kind == "summary":
            if not cases or declared_count != str(len(cases)) or any(row["terminal"] is None for row in cases.values()):
                refuse(17, "summary precedes the complete set of declared case terminals")
            log_summary = event
        else:
            case_event(event, kind, cases)
            if projection is not None:
                try:
                    projection.record(event)
                except observation.Refusal as error:
                    refuse(error.exit_class, str(error))
if terminal is None:
    refuse(17, "retained run has no terminal")
if digest.hexdigest() != summary.get("log_sha256"):
    refuse(17, "retained log digest mismatch")

recorded = {}
rows = summary.get("cases")
if not isinstance(rows, list) or len(rows) != len(cases):
    refuse(17, "retained summary case count disagrees")
for row in rows:
    if not isinstance(row, dict) or not isinstance(row.get("case"), str) or row["case"] in recorded:
        refuse(17, "malformed or duplicate retained summary case")
    recorded[row["case"]] = row.get("status")
logged = {case: row["terminal"] for case, row in cases.items()}
if logged != recorded:
    refuse(17, "retained terminal statuses disagree")
counts = dict(collections.Counter(logged.values()))
recorded_class = summary.get("worst_exit_class")
if (summary.get("counts") != counts
    or object_from_bytes(log_summary.get("counts", ""), "summary event counts") != counts
    or type(recorded_class) is not int
    or recorded_class not in (0, *range(10, 19))
    or (recorded_class == 0 and set(counts) - {"passed", "expected-refused"})
    or log_summary.get("worst_class") != str(recorded_class)
    or terminal.get("worst_class") != str(recorded_class)):
    refuse(17, "retained summary counts or exit class disagree")

if projection is None:
    if require_typed == "1" or "observability" in summary:
        refuse(17, "retained run has no native observation identity")
    observation_level = "operational"
else:
    try:
        projection.verify(obs_binary, os.path.dirname(receipt_path), summary.get("observability"))
    except observation.Refusal as error:
        refuse(error.exit_class, str(error))
    observation_level = "native-fs-obs"

os.makedirs(out_root)
with open(os.path.join(out_root, "replay-verdict.json"), "w") as fh:
    json.dump({"schema": "frankensim.new-domains.replay-verdict.v1",
               "receipt": os.path.relpath(receipt_path, ri),
               "cases": len(recorded),
               "observations": observation_level,
               "verdict": "agree"}, fh, indent=2, sort_keys=True)
    fh.write("\n")
print(f"replay OK: {len(recorded)} case terminals agree; verdict retained under {os.path.relpath(out_root, real(repo_root))}")
PYEOF
  exit $?
fi

MANIFEST_PATH="$(repository_path manifest "$MANIFEST")" || exit $?
MANIFEST="${MANIFEST_PATH#"$REPO_ROOT"/}"

# ------------------------------------------- validation and case listing --
# Parses every selected manifest, applies the schema, and emits one JSON
# object per admitted case on stdout. Any violation is a typed refusal.
validate_and_project() {
  python3 -B - "$SCHEMA_VERSION" "$REPO_ROOT" "$CAP_CASES_PER_MANIFEST" "$CAP_CHILD_OUTPUT_BYTES" \
    "$CAP_ARTIFACT_INDEX_BYTES" "$MANIFEST_PATH" <<'PYEOF'
import hashlib, json, sys, os, re
try:
    import tomllib
except ModuleNotFoundError:
    print("python3 tomllib unavailable (need >=3.11)", file=sys.stderr); sys.exit(18)
schema, repo_root = sys.argv[1], sys.argv[2]
cap_cases_per_manifest, cap_child_output = int(sys.argv[3]), int(sys.argv[4])
manifest_cap, paths = int(sys.argv[5]), sys.argv[6:]
sys.path.insert(0, os.path.join(repo_root, "scripts", "ci"))
from new_domains_observe import IDENTITY_VERSION

REQUIRED_CASE_KEYS = {
    "id": str, "version": int, "purpose": str, "owning_bead": str,
    "gauntlet_tier": str, "entry_command": list, "seed": int,
    "max_wall_seconds": int, "expected": str,
}
OPTIONAL_CASE_KEYS = {
    "checker_command": list, "expected_refusal_pattern": str,
    "seed_overridable": bool, "expected_output_pattern": str,
    "qoi_notes": str, "determinism_class": str, "max_output_bytes": int,
    "profiles": list,
}
ADMITTED_EXPECTED = {"authority", "refusal"}
ADMITTED_PROFILES = {"smoke"}
ADMITTED_PROBES = {
    "schema-mismatch", "unknown-field", "duplicate-case-id",
    "path-escape-command", "refusal-pattern-missing", "output-cap-crossing",
}
ADMITTED_NEGATIVE_EXITS = {10, 11, 12, 13, 14, 15, 16, 17, 18}

def refuse(msg, exit_class=10):
    print(f"manifest refusal: {msg}", file=sys.stderr)
    sys.exit(exit_class)

def bounded(name, value, limit):
    if len(value) > limit:
        refuse(f"{name} exceeds its {limit}-byte bound")

def valid_case_id(case_id, phase):
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{2,63}", case_id):
        return True
    prefix, dot, name = case_id.partition(".")
    return (
        len(case_id) <= 64 and dot == "." and prefix == phase
        and re.fullmatch(r"[a-z][a-z0-9]*", prefix) is not None
        and re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name) is not None
    )

seen_ids = set()
negative_ids = set()
projected = []
negatives = []
obs_version = None
manifest_sha = ""
for path in paths:
    with open(path, "rb") as fh:
        manifest_bytes = fh.read(manifest_cap + 1)
    if len(manifest_bytes) > manifest_cap:
        refuse(f"{path}: manifest exceeds its byte cap", 14)
    try:
        doc = tomllib.loads(manifest_bytes.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        refuse(f"{path}: not valid TOML: {error}")
    if "obs_event_identity_version" in doc:
        obs_version = doc["obs_event_identity_version"]
        if type(obs_version) is not int or obs_version != IDENTITY_VERSION:
            refuse(f"{path}: unsupported native observation identity version", 17)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if doc.get("schema") != schema:
        refuse(f"{path}: schema is {doc.get('schema')!r}, runner admits only {schema!r}")
    phase = doc.get("phase")
    expected_phase = os.path.basename(path)[:-5]
    if phase != expected_phase:
        refuse(f"{path}: phase field {phase!r} must equal file stem {expected_phase!r}")
    cases = doc.get("case", [])
    declared_negatives = doc.get("negative", [])
    if not isinstance(cases, list):
        refuse(f"{path}: [[case]] must be an array of tables")
    if not isinstance(declared_negatives, list):
        refuse(f"{path}: [[negative]] must be an array of tables")
    if not cases and not declared_negatives:
        refuse(f"{path}: needs at least one [[case]] or one [[negative]]")
    if len(cases) > cap_cases_per_manifest:
        refuse(f"{path}: {len(cases)} cases exceed the hard cap of {cap_cases_per_manifest}")
    unknown_top = set(doc) - {"schema", "phase", "case", "negative", "obs_event_identity_version"}
    if unknown_top:
        refuse(f"{path}: unknown top-level fields {sorted(unknown_top)} (no silent semantics)")
    for negative in doc.get("negative", []):
        unknown = set(negative) - {"id", "purpose", "probe", "expect_exit"}
        if unknown:
            refuse(f"{path}: negative {negative.get('id')!r} has unknown fields {sorted(unknown)}")
        for key in ("id", "purpose", "probe", "expect_exit"):
            if key not in negative:
                refuse(f"{path}: negative entry missing {key!r}")
        nid = negative["id"]
        if not isinstance(nid, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,63}", nid):
            refuse(f"{path}: negative id {nid!r} is not a stable slug")
        if nid in seen_ids or nid in negative_ids:
            refuse(f"duplicate id {nid!r} across cases and negatives")
        negative_ids.add(nid)
        if not isinstance(negative["purpose"], str):
            refuse(f"{path}: negative {nid!r} purpose must be a string")
        bounded(f"{path}: negative {nid!r} purpose", negative["purpose"], 512)
        if negative["probe"] not in ADMITTED_PROBES:
            refuse(f"{path}: negative {nid!r} probe must be one of {sorted(ADMITTED_PROBES)}")
        if not isinstance(negative["expect_exit"], int) or negative["expect_exit"] not in ADMITTED_NEGATIVE_EXITS:
            refuse(f"{path}: negative {nid!r} expect_exit must be a stable exit class {sorted(ADMITTED_NEGATIVE_EXITS)}")
        entry = dict(negative)
        entry["_phase"] = phase
        entry["_manifest"] = os.path.relpath(path, repo_root)
        negatives.append(entry)
    for case in cases:
        unknown = set(case) - set(REQUIRED_CASE_KEYS) - set(OPTIONAL_CASE_KEYS)
        if unknown:
            refuse(f"{path}: case {case.get('id')!r} has unknown fields {sorted(unknown)}")
        for key, kind in REQUIRED_CASE_KEYS.items():
            if not isinstance(case.get(key), kind):
                refuse(f"{path}: case {case.get('id')!r} field {key!r} missing or not {kind.__name__}")
        for key, kind in OPTIONAL_CASE_KEYS.items():
            if key in case and not isinstance(case[key], kind):
                refuse(f"{path}: case {case['id']!r} field {key!r} not {kind.__name__}")
        if not valid_case_id(case["id"], phase):
            refuse(f"{path}: case id {case['id']!r} must be a stable slug or a phase-qualified snake_case id")
        if case["id"] in seen_ids or case["id"] in negative_ids:
            refuse(f"duplicate id {case['id']!r} across cases and negatives")
        seen_ids.add(case["id"])
        if obs_version is not None and (type(case["seed"]) is not int or not 0 <= case["seed"] < 2**64):
            refuse(f"{path}: case {case['id']!r} native observation seed must be a u64")
        if case["expected"] not in ADMITTED_EXPECTED:
            refuse(f"{path}: case {case['id']!r} expected must be one of {sorted(ADMITTED_EXPECTED)}")
        if case["expected"] == "refusal" and "expected_refusal_pattern" not in case:
            refuse(f"{path}: refusal case {case['id']!r} must declare expected_refusal_pattern")
        if case["max_wall_seconds"] < 1 or case["max_wall_seconds"] > 7200:
            refuse(f"{path}: case {case['id']!r} max_wall_seconds outside [1, 7200]")
        if "max_output_bytes" in case and not (1 <= case["max_output_bytes"] <= cap_child_output):
            refuse(f"{path}: case {case['id']!r} max_output_bytes outside [1, {cap_child_output}]")
        if "profiles" in case:
            profiles = case["profiles"]
            if any(p not in ADMITTED_PROFILES for p in profiles):
                refuse(f"{path}: case {case['id']!r} profiles must be a subset of {sorted(ADMITTED_PROFILES)}")
            if len(set(profiles)) != len(profiles):
                refuse(f"{path}: case {case['id']!r} profiles contain duplicates")
        bounded(f"{path}: case {case['id']!r} purpose", case["purpose"], 512)
        bounded(f"{path}: case {case['id']!r} owning_bead", case["owning_bead"], 64)
        bounded(f"{path}: case {case['id']!r} gauntlet_tier", case["gauntlet_tier"], 32)
        if "qoi_notes" in case:
            bounded(f"{path}: case {case['id']!r} qoi_notes", case["qoi_notes"], 512)
        if "determinism_class" in case:
            bounded(f"{path}: case {case['id']!r} determinism_class", case["determinism_class"], 64)
        for pattern_key in ("expected_refusal_pattern", "expected_output_pattern"):
            if pattern_key in case:
                bounded(f"{path}: case {case['id']!r} {pattern_key}", case[pattern_key], 256)
                try:
                    re.compile(case[pattern_key])
                except re.error as error:
                    refuse(f"{path}: case {case['id']!r} {pattern_key} is not a valid regex: {error}")
        for word in case["entry_command"] + case.get("checker_command", []):
            if not isinstance(word, str):
                refuse(f"{path}: case {case['id']!r} command words must be strings")
            if word.startswith("/") or ".." in word.split(os.sep):
                refuse(f"{path}: case {case['id']!r} command word {word!r} escapes the repo (absolute or ..)")
            bounded(f"{path}: case {case['id']!r} command word", word, 4096)
        if len(case["entry_command"]) > 64 or len(case.get("checker_command", [])) > 64:
            refuse(f"{path}: case {case['id']!r} command exceeds 64 words")
        rel_manifest = os.path.relpath(path, repo_root)
        bounded(f"{path}: manifest path", rel_manifest, 200)
        case["_phase"] = phase
        case["_manifest"] = rel_manifest
        projected.append(case)
print(json.dumps({"cases": projected, "negatives": negatives,
                  "obs_version": obs_version or "", "manifest_sha": manifest_sha}))
PYEOF
}

PROJECTED="$(validate_and_project)" || exit $?
# The source-closed self-test exercises the runner under fixture manifests.
# Selecting a phase here never invokes that phase's production entries.
if [ "$SELFTEST" -eq 1 ]; then
  exec bash "$REPO_ROOT/scripts/ci/new_domains_e2e_selftest.sh"
fi
NEGATIVES_JSON="$(printf '%s' "$PROJECTED" | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["negatives"]))')"
read -r OBS_VERSION OBS_MANIFEST_SHA <<< "$(printf '%s' "$PROJECTED" | python3 -c '
import json, sys
doc = json.load(sys.stdin)
print(doc["obs_version"], doc["manifest_sha"])')"
PROJECTED="$(printf '%s' "$PROJECTED" | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["cases"]))')"

# Case selection (repeatable --case); unknown selections are usage errors.
if [ "${#CASES[@]}" -gt 0 ]; then
  PROJECTED="$(printf '%s' "$PROJECTED" | python3 -c '
import json, sys
selected = set(sys.argv[1:])
cases = json.load(sys.stdin)
known = {case["id"] for case in cases}
missing = selected - known
if missing:
    print(f"unknown case id(s): {sorted(missing)}", file=sys.stderr)
    sys.exit(10)
print(json.dumps([case for case in cases if case["id"] in selected]))
' "${CASES[@]}")" || exit $?
fi

# Canonical run modes: smoke executes only cases whose manifest declaration
# includes profiles = ["smoke"]; bare invocation and --run full execute the
# full admitted selection.
if [ "$RUN_MODE" = "smoke" ]; then
  PROJECTED="$(printf '%s' "$PROJECTED" | python3 -c '
import json, sys
cases = json.load(sys.stdin)
print(json.dumps([c for c in cases if "smoke" in c.get("profiles", [])]))
')" || exit $?
  SMOKE_COUNT="$(printf '%s' "$PROJECTED" | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))')"
  [ "$SMOKE_COUNT" -gt 0 ] || die "$EXIT_USAGE" "--run smoke selected no cases: no selected case declares profiles = [\"smoke\"]"
fi

COUNT="$(printf '%s' "$PROJECTED" | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))')"
if [ "$COUNT" -gt "$CAP_SELECTED_CASES" ]; then
  die "$EXIT_USAGE" "$COUNT selected cases exceed the hard cap of $CAP_SELECTED_CASES"
fi
if [ -n "$OBS_VERSION" ] && [ "$LIST" -eq 0 ] && [ -z "$NEGATIVE" ]; then
  if [ -n "$SEED" ]; then
    python3 -c 'import sys; sys.exit(int(int(sys.argv[1]) >= 2**64))' "$SEED" ||
      die "$EXIT_USAGE" "native observation seed must fit in a u64"
  fi
  python3 "$OBS_BRIDGE" "$OBS_BINARY" || exit $?
fi

# Canonical --check (and its --validate-only alias): source, manifest,
# route, capability, path, and schema closure WITHOUT production execution.
if [ "$CHECK" -eq 1 ]; then
  python3 "$CHILD_SUPERVISOR" --check ||
    die "$EXIT_UNQUALIFIED" "capability closure: POSIX child supervision is unavailable"
  CHECK_FAILURES="$(printf '%s' "$PROJECTED" | CHECK_REPO_ROOT="$REPO_ROOT" python3 -c '
import json, os, shutil, sys
repo = os.environ["CHECK_REPO_ROOT"]
failures = []
for case in json.load(sys.stdin):
    for role in ("entry_command", "checker_command"):
        words = case.get(role, [])
        if not words:
            continue
        first = words[0]
        resolved = shutil.which(first) is not None
        if not resolved:
            candidate = os.path.join(repo, first)
            resolved = os.path.isfile(candidate)
        if not resolved:
            cid = case["id"]
            failures.append(f"{cid}: {role} entry {first!r} does not resolve on PATH or under the repo")
print("; ".join(failures))
')"
  [ -z "$CHECK_FAILURES" ] || die "$EXIT_USAGE" "closure failures: $CHECK_FAILURES"
  NEG_COUNT="$(printf '%s' "$NEGATIVES_JSON" | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))')"
  echo "check OK: 1 manifest(s), $COUNT case(s), $NEG_COUNT negative(s) admitted; route/capability/path/schema closure verified"
  exit "$EXIT_OK"
fi

# Frozen negative probes: --negative executes exactly one immutable probe
# declared by a [[negative]] entry in the selected phase manifests. The
# probes are source-closed runner-contract checks; they run no phase
# production entries.
if [ -n "$NEGATIVE" ]; then
  DECLARED="$(printf '%s' "$NEGATIVES_JSON" | python3 -c '
import json, sys
nid = sys.argv[1]
for n in json.load(sys.stdin):
    if n["id"] == nid:
        print(json.dumps(n))
        break
' "$NEGATIVE")"
  [ -n "$DECLARED" ] || die "$EXIT_USAGE" "--negative id is not declared by any selected manifest: $NEGATIVE"
  PROBE="$(printf '%s' "$DECLARED" | python3 -c 'import json,sys; print(json.load(sys.stdin)["probe"])')"
  EXPECT="$(printf '%s' "$DECLARED" | python3 -c 'import json,sys; print(json.load(sys.stdin)["expect_exit"])')"
  NEG_DIR="$REPO_ROOT/.e2e-out/negative-$(date -u +%Y%m%dT%H%M%SZ)-$$"
  NEG_DIR="$(repository_path output "$NEG_DIR")" || exit $?
  M="$NEG_DIR/fixture.toml"
  CASE_HEADER='schema = "frankensim.new-domains.case-manifest.v1"'
  good_case() { # id extra-lines...
    local id="$1"; shift
    printf '[[case]]\nid = "%s"\nversion = 1\npurpose = "negative fixture"\nowning_bead = "fixture"\ngauntlet_tier = "G0"\n' "$id"
    printf '%s\n' "$@"
  }
  expect_probe() { # description expected-command...
    local desc="$1"; shift
    "${@}" >/dev/null 2>&1
    local got=$?
    [ "$got" -eq "$EXPECT" ] || { rm -rf "$NEG_DIR"; die 17 "negative $NEGATIVE ($desc): expected exit $EXPECT, got $got"; }
  }
  R=(bash "$RUNNER_PATH" --manifest "${M#"$REPO_ROOT"/}")
  case "$PROBE" in
    schema-mismatch)
      { printf '%s\n' 'schema = "wrong.schema.v9"' 'phase = "fixture"'; } > "$M"
      expect_probe "schema-mismatch" "${R[@]}" --list ;;
    unknown-field)
      { printf '%s\n' "$CASE_HEADER" 'phase = "fixture"' 'undeclared_field = 1'; } > "$M"
      expect_probe "unknown-field" "${R[@]}" --list ;;
    duplicate-case-id)
      { printf '%s\n' "$CASE_HEADER" 'phase = "fixture"'
        good_case dup-case 'entry_command = ["true"]' 'expected = "authority"'
        good_case dup-case 'entry_command = ["true"]' 'expected = "authority"'
      } > "$M"
      expect_probe "duplicate-case-id" "${R[@]}" --list ;;
    path-escape-command)
      { printf '%s\n' "$CASE_HEADER" 'phase = "fixture"'
        good_case esc-case 'entry_command = ["/bin/echo", "hi"]' 'expected = "authority"'
      } > "$M"
      expect_probe "path-escape-command" "${R[@]}" --list ;;
    refusal-pattern-missing)
      { printf '%s\n' "$CASE_HEADER" 'phase = "fixture"'
        good_case ref-case 'entry_command = ["false"]' 'expected = "refusal"'
      } > "$M"
      expect_probe "refusal-pattern-missing" "${R[@]}" --list ;;
    output-cap-crossing)
      { printf '%s\n' "$CASE_HEADER" 'phase = "fixture"'
        good_case flood-case 'entry_command = ["bash", "-c", "printf %s $(seq 1 200000)"]' 'expected = "authority"' 'max_output_bytes = 1024'
      } > "$M"
      expect_probe "output-cap-crossing" "${R[@]}" --output-dir "$NEG_DIR/out" ;;
    *) rm -rf "$NEG_DIR"; die "$EXIT_UNQUALIFIED" "unimplemented negative probe: $PROBE" ;;
  esac
  rm -rf "$NEG_DIR"
  echo "negative OK: $NEGATIVE (probe=$PROBE) refused with declared class $EXPECT"
  exit "$EXIT_OK"
fi

if [ "$LIST" -eq 1 ]; then
  printf '%s' "$PROJECTED" | python3 -c '
import json, sys
for case in json.load(sys.stdin):
    row = [case["_phase"], case["id"], "v%d" % case["version"], case["expected"], case["_manifest"]]
    print("\t".join(row))' || exit "$EXIT_UNQUALIFIED"
  exit "$EXIT_OK"
fi
[ "$COUNT" -gt 0 ] || die "$EXIT_USAGE" "no cases selected"

# -------------------------------------------------------------- execution --
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [ -z "$OUTPUT_DIR" ]; then
  OUTPUT_DIR="$REPO_ROOT/.e2e-out/new-domains-$STAMP-$$"
fi
OUTPUT_DIR="$(repository_path output "$OUTPUT_DIR")" || exit $?

# Redaction by construction: credential-shaped variables never reach a
# child process, so no log or retained artifact can leak them.
declare -a ENV_SCRUB=()
while IFS='=' read -r name _; do
  case "$name" in
    *SECRET*|*TOKEN*|*PASSWORD*|*CREDENTIAL*|*API_KEY*|*APIKEY*|AWS_*|GH_*|GITHUB_*)
      ENV_SCRUB+=("-u" "$name") ;;
  esac
done < <(env)

LOG="$OUTPUT_DIR/runner-log.jsonl"
SUMMARY="$OUTPUT_DIR/summary.json"
SEQ=0
HEAD_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"

emit() { # event-name json-fields...
  SEQ=$((SEQ + 1))
  if [ "$SEQ" -gt "$CAP_RECORDS_PER_RUN" ]; then
    touch "$OUTPUT_DIR/.cap-breach-records"
    return 1
  fi
  python3 - "$LOG" "$LOG_SCHEMA" "$OBS_IDENTITY_DOMAIN" "$SEQ" "$HEAD_SHA" "$CAP_EVENT_BYTES" "$@" <<'PYEOF'
import json, sys, datetime
log, schema, domain, seq, head, cap_bytes = sys.argv[1:7]
event = {"schema": schema, "obs_identity_domain": domain, "seq": int(seq),
         "head_sha": head,
         "at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
event["event"] = sys.argv[7]
for pair in sys.argv[8:]:
    key, _, value = pair.partition("=")
    event[key] = value
line = json.dumps(event, sort_keys=True) + "\n"
if len(line.encode()) > int(cap_bytes):
    print(f"canonical event exceeds {cap_bytes} bytes ({len(line.encode())})", file=sys.stderr)
    sys.exit(1)
with open(log, "a") as fh:
    fh.write(line)
PYEOF
  if [ $? -ne 0 ]; then
    touch "$OUTPUT_DIR/.cap-breach-event"
    return 1
  fi
}

# Volatile operational envelope: wall-clock durations live here and never
# enter the canonical semantic log.
volatile_note() { # elapsed_seconds extra...
  python3 - "$CASE_DIR/volatile.jsonl" "$@" <<'PYEOF'
import json, sys, datetime
path = sys.argv[1]
rec = {"at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
for pair in sys.argv[2:]:
    key, _, value = pair.partition("=")
    rec[key] = value
with open(path, "a") as fh:
    fh.write(json.dumps(rec, sort_keys=True) + "\n")
PYEOF
}

# The runner supplies a fresh output directory. Keep actual overrides and
# quote manifest paths so the retained command works from the repository root.
repro_command() {
  local -a args=(--run "${RUN_MODE:-full}" "$@")
  if [ -n "$SEED" ]; then args+=(--seed "$SEED"); fi
  if [ -n "$MAX_WALL" ]; then args+=(--max-wall-seconds "$MAX_WALL"); fi
  if [ -n "$CANCEL_AFTER" ]; then args+=(--cancel-after "$CANCEL_AFTER"); fi
  if [ "$DETERMINISM_REPEAT" -eq 1 ]; then args+=(--determinism-repeat); fi
  printf '%s' 'scripts/ci/new_domains_e2e.sh'
  printf ' %q' "${args[@]}"
}

RUN_INTERRUPTED=0
ACTIVE_WRAPPER=0
interrupt_runner() {
  RUN_INTERRUPTED=1
  if [ "$ACTIVE_WRAPPER" -eq 1 ]; then
    # Refer to Bash's live job so a reaped numeric PID cannot be reused.
    kill -TERM %+ 2>/dev/null || true
  fi
}
trap 'interrupt_runner' HUP INT TERM

run_case_stage() {
  local stage="$1" directory="$2" prefix="$3"
  local receipt="$directory/$stage-supervision.tsv" wrapper status reason retained drain elapsed_ns
  shift 3
  STAGE_CODE=-1 STAGE_CLASS="$EXIT_OK" STAGE_REASON="" STAGE_RESULT="failed"
  reason="interrupted" retained=0 drain="not-started" elapsed_ns=0
  emit stage-started "case=$ID" "stage=$stage"
  if [ "$RUN_INTERRUPTED" -eq 0 ]; then
    (
      cd "$REPO_ROOT" || exit 1
      exec env "${ENV_SCRUB[@]}" NEW_DOMAINS_SEED="$CASE_SEED" NEW_DOMAINS_CASE_DIR="$directory" \
        python3 "$CHILD_SUPERVISOR" "$receipt" "$directory/${prefix}stdout.txt" \
          "$directory/${prefix}stderr.txt" "$OUTPUT_CAP" "$WALL" "$CASE_CANCEL_NS" "$@"
    ) &
    wrapper=$!
    ACTIVE_WRAPPER=1
    if [ "$RUN_INTERRUPTED" -ne 0 ]; then interrupt_runner; fi
    while :; do
      wait "$wrapper"
      status=$?
      if [ "$RUN_INTERRUPTED" -ne 0 ] &&
         [[ $'\n'"$(jobs -pr)"$'\n' == *$'\n'"${wrapper}"$'\n'* ]]; then
        continue
      fi
      break
    done
    ACTIVE_WRAPPER=0
    if { [ "$status" -eq 0 ] || [ "$RUN_INTERRUPTED" -eq 1 ]; } &&
       [ -f "$receipt" ] && [ ! -L "$receipt" ] &&
       IFS=$'\t' read -r reason STAGE_CODE retained drain elapsed_ns < "$receipt"; then
      :
    elif [ "$RUN_INTERRUPTED" -eq 1 ] && [ ! -e "$receipt" ]; then
      reason="interrupted" drain="not-started"
    else
      reason="supervisor-failure" drain="incomplete"
    fi
  fi

  case "$reason" in
    exit) ;;
    wall-budget|output-budget)
      STAGE_CLASS="$EXIT_BUDGET"; STAGE_REASON="$reason-exhausted" ;;
    cancelled|interrupted)
      if [ "$drain" != "not-started" ]; then
        emit case-cancel-request "case=$ID" "stage=$stage" "trigger=$reason"
        if [ "$drain" != "incomplete" ]; then
          emit case-cancel-drained "case=$ID" "stage=$stage" "drain=$drain"
        fi
      fi
      STAGE_CLASS="$EXIT_CANCEL"
      if [ "$drain" = "killed" ]; then
        STAGE_REASON="cancel-drain-failure"
      else
        STAGE_RESULT="cancelled"; STAGE_REASON="operator-cancellation"
      fi ;;
    left-descendants|unowned-output)
      STAGE_CLASS="$EXIT_CANCEL"; STAGE_REASON="$reason" ;;
    *)
      STAGE_CLASS="$EXIT_UNQUALIFIED"; STAGE_REASON="child-$reason" ;;
  esac
  if [ "$drain" = "incomplete" ]; then
    STAGE_CLASS="$EXIT_CANCEL"; STAGE_RESULT="failed"; STAGE_REASON="child-drain-incomplete"
  fi
  if [ "$stage" != "production" ] && [ -n "$STAGE_REASON" ]; then
    STAGE_REASON="$stage-$STAGE_REASON"
  fi
  emit stage-terminal "case=$ID" "stage=$stage" "status=${STAGE_REASON:-exit-$STAGE_CODE}" \
    "trigger=$reason" "drain=$drain"
  volatile_note "stage=$stage" "captured_bytes=$retained" "exit_code=$STAGE_CODE" "elapsed_ns=$elapsed_ns"
}

RUN_OBSERVATION=()
if [ -n "$OBS_VERSION" ]; then
  RUN_OBSERVATION+=("obs_event_identity_version=$OBS_VERSION" "obs_manifest_sha256=$OBS_MANIFEST_SHA")
fi
emit run-start "manifest_count=1" "case_count=$COUNT" \
  "seed_override=${SEED:-none}" "max_wall_override=${MAX_WALL:-none}" "${RUN_OBSERVATION[@]}"

WORST="$EXIT_OK"
while IFS= read -r case_json; do
  [ -f "$OUTPUT_DIR/.cap-breach-records" ] || [ -f "$OUTPUT_DIR/.cap-breach-event" ] && break
  ID="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')"
  EXPECTED="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["expected"])')"
  WALL="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["max_wall_seconds"])')"
  CASE_SEED="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["seed"])')"
  OVERRIDABLE="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(str(json.load(sys.stdin).get("seed_overridable", False)).lower())')"
  REFUSAL_PATTERN="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("expected_refusal_pattern", ""))')"
  OUTPUT_PATTERN="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("expected_output_pattern", ""))')"
  MANIFEST_REL="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["_manifest"])')"
  REPRO="$(repro_command --manifest "$MANIFEST_REL" --case "$ID")"

  # Cardinality: exactly one CaseSelected per selected case, emitted before
  # any disposition (including unqualified) is decided.
  if [ -n "$SEED" ] && [ "$OVERRIDABLE" = "true" ]; then CASE_SEED="$SEED"; fi
  CASE_OBSERVATION=()
  if [ -n "$OBS_VERSION" ]; then CASE_OBSERVATION+=("obs_seed=$CASE_SEED"); fi
  emit case-selected "case=$ID" "expected=$EXPECTED" "manifest=$MANIFEST_REL" "${CASE_OBSERVATION[@]}"
  if [ "$RUN_INTERRUPTED" -eq 1 ]; then
    emit case-terminal "case=$ID" "status=not-run" "reason=operator-interruption" "repro_cmd=$REPRO"
    [ "$WORST" -lt "$EXIT_CANCEL" ] && WORST="$EXIT_CANCEL"
    continue
  fi

  # Budget overrides only tighten the admitted manifest.
  if [ -n "$MAX_WALL" ] && [ "$MAX_WALL" -lt "$WALL" ]; then WALL="$MAX_WALL"; fi
  if [ -n "$SEED" ]; then
    if [ "$OVERRIDABLE" != "true" ]; then
      # Zero-attempt terminal: the refusal is admission-side, no production
      # attempt ever begins.
      emit case-terminal "case=$ID" "status=unqualified" "reason=seed-not-overridable" \
        "wall_budget=$WALL" "repro_cmd=$REPRO"
      [ "$WORST" -lt "$EXIT_UNQUALIFIED" ] && WORST="$EXIT_UNQUALIFIED"
      continue
    fi
  fi

  CASE_DIR="$OUTPUT_DIR/$ID"
  if ! mkdir "$CASE_DIR"; then
    emit case-terminal "case=$ID" "status=unqualified" "reason=case-directory-unavailable" "repro_cmd=$REPRO"
    [ "$WORST" -lt "$EXIT_UNQUALIFIED" ] && WORST="$EXIT_UNQUALIFIED"
    continue
  fi
  emit attempt-started "case=$ID" "attempt=1"

  # One word per line, read into an array so multi-word arguments (e.g. a
  # bash -c body) keep their boundaries. Newlines inside words are refused
  # at validation time by the slug/word rules.
  declare -a ENTRY_WORDS=()
  while IFS= read -r word; do
    ENTRY_WORDS+=("$word")
  done < <(printf '%s' "$case_json" | python3 -c 'import json,sys
for word in json.load(sys.stdin)["entry_command"]:
    print(word)')
  OUTPUT_CAP="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("max_output_bytes", 1048576))')"
  CASE_CANCEL_NS=0
  if [ -n "$CANCEL_AFTER" ]; then
    CASE_CANCEL_NS="$(python3 -c 'import sys,time; print(time.monotonic_ns() + int(sys.argv[1]) * 10**9)' "$CANCEL_AFTER")"
  fi
  run_case_stage production "$CASE_DIR" "" "${ENTRY_WORDS[@]}"

  RESULT="" REASON=""
  if [ "$STAGE_CLASS" -ne "$EXIT_OK" ]; then
    RESULT="$STAGE_RESULT"; REASON="$STAGE_REASON"; CLASS="$STAGE_CLASS"
  elif [ "$EXPECTED" = "authority" ]; then
    if [ "$STAGE_CODE" -eq 0 ]; then
      if [ -n "$OUTPUT_PATTERN" ] && ! grep -Eq "$OUTPUT_PATTERN" "$CASE_DIR/stdout.txt" "$CASE_DIR/stderr.txt"; then
        RESULT="failed"; REASON="authority-output-pattern-unmatched"; CLASS="$EXIT_ACCEPTANCE"
      else
        RESULT="passed"; REASON="authority"; CLASS="$EXIT_OK"
      fi
    else
      RESULT="failed"; REASON="production-exit-$STAGE_CODE"; CLASS="$EXIT_PRODUCTION"
    fi
  else # expected refusal
    if [ "$STAGE_CODE" -ne 0 ] && grep -Eq "$REFUSAL_PATTERN" "$CASE_DIR/stdout.txt" "$CASE_DIR/stderr.txt"; then
      RESULT="expected-refused"; REASON="refusal-matched"; CLASS="$EXIT_OK"
    elif [ "$STAGE_CODE" -eq 0 ]; then
      RESULT="failed"; REASON="expected-refusal-but-authority"; CLASS="$EXIT_ADMISSION"
    else
      RESULT="failed"; REASON="refusal-pattern-unmatched-exit-$STAGE_CODE"; CLASS="$EXIT_ADMISSION"
    fi
  fi

  # Determinism repeat: a declared repo-deterministic case must reproduce
  # its stdout byte-for-byte on an immediate second run. The first
  # divergence is recorded as at most one bounded, content-free event.
  if [ "$RESULT" = "passed" ] && [ "$DETERMINISM_REPEAT" -eq 1 ]; then
    DET_CLASS_DECL="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("determinism_class", ""))')"
    case "$DET_CLASS_DECL" in
      repo-deterministic*)
        if ! REPEAT_DIR="$(repository_path output "$CASE_DIR/repeat")"; then
          RESULT="unqualified"; REASON="repeat-directory-unavailable"; CLASS="$EXIT_UNQUALIFIED"
        else
          run_case_stage repeat "$REPEAT_DIR" "" "${ENTRY_WORDS[@]}"
          if [ "$STAGE_CLASS" -ne "$EXIT_OK" ]; then
            RESULT="$STAGE_RESULT"; REASON="$STAGE_REASON"; CLASS="$STAGE_CLASS"
          elif [ "$STAGE_CODE" -ne 0 ]; then
            RESULT="failed"; REASON="determinism-repeat-exit-$STAGE_CODE"; CLASS="$EXIT_DETERMINISM"
          elif ! cmp -s "$CASE_DIR/stdout.txt" "$REPEAT_DIR/stdout.txt"; then
            DIV_OFFSET="$(LC_ALL=C cmp "$CASE_DIR/stdout.txt" "$REPEAT_DIR/stdout.txt" 2>/dev/null |
              sed -n 's/.*byte \([0-9][0-9]*\).*/\1/p')"
            emit first-divergence "case=$ID" "offset=${DIV_OFFSET:-unknown}"
            RESULT="failed"; REASON="determinism-mismatch"; CLASS="$EXIT_DETERMINISM"
          fi
        fi
        ;;
    esac
  fi

  # Independent checker phase (only meaningful after a passing production).
  if [ "$RESULT" = "passed" ]; then
    CHECKER_LEN="$(printf '%s' "$case_json" | python3 -c 'import json,sys; print(len(json.load(sys.stdin).get("checker_command", [])))')"
    if [ "$CHECKER_LEN" -gt 0 ]; then
      declare -a CHECKER_WORDS=()
      while IFS= read -r word; do
        CHECKER_WORDS+=("$word")
      done < <(printf '%s' "$case_json" | python3 -c 'import json,sys
for word in json.load(sys.stdin).get("checker_command", []):
    print(word)')
      run_case_stage checker "$CASE_DIR" "checker-" "${CHECKER_WORDS[@]}"
      if [ "$STAGE_CLASS" -ne "$EXIT_OK" ]; then
        RESULT="$STAGE_RESULT"; REASON="$STAGE_REASON"; CLASS="$STAGE_CLASS"
      elif [ "$STAGE_CODE" -ne 0 ]; then
        RESULT="failed"; REASON="checker-refused"; CLASS="$EXIT_ACCEPTANCE"
      fi
    fi
  fi

  # Retained-artifact cap per case: crossing it can never count as pass.
  CASE_ARTIFACTS="$(find "$CASE_DIR" -type f | wc -l | tr -d ' ')"
  if [ "$CASE_ARTIFACTS" -gt "$CAP_ARTIFACTS_PER_CASE" ] && { [ "$RESULT" = "passed" ] || [ "$RESULT" = "expected-refused" ]; }; then
    RESULT="failed"; REASON="artifact-cap-exhausted"; CLASS="$EXIT_BUDGET"
  fi
  emit attempt-terminal "case=$ID" "attempt=1" "status=$RESULT"
  emit case-terminal "case=$ID" "status=$RESULT" "reason=$REASON" \
    "wall_budget=$WALL" "repro_cmd=$REPRO"
  [ "$WORST" -lt "$CLASS" ] && WORST="$CLASS"
done < <(printf '%s' "$PROJECTED" | python3 -c '
import json, sys
for case in json.load(sys.stdin):
    print(json.dumps(case))')

# Cap breaches recorded during the run force the budget class; committed
# bounded evidence is preserved exactly as written.
if [ -f "$OUTPUT_DIR/.cap-breach-records" ]; then
  echo "record cap breached ($CAP_RECORDS_PER_RUN per run); further logging stopped" >&2
  [ "$WORST" -lt "$EXIT_BUDGET" ] && WORST="$EXIT_BUDGET"
fi
if [ -f "$OUTPUT_DIR/.cap-breach-event" ]; then
  echo "canonical event byte cap breached ($CAP_EVENT_BYTES)" >&2
  [ "$WORST" -lt "$EXIT_BUDGET" ] && WORST="$EXIT_BUDGET"
fi

# Retained-artifact cap across the whole run.
RUN_ARTIFACTS="$(find "$OUTPUT_DIR" -type f | wc -l | tr -d ' ')"
RUN_ARTIFACTS=$((RUN_ARTIFACTS + 1))
if [ -n "$OBS_VERSION" ]; then RUN_ARTIFACTS=$((RUN_ARTIFACTS + 1)); fi
if [ "$RUN_ARTIFACTS" -gt "$CAP_ARTIFACTS_PER_RUN" ]; then
  echo "retained artifact cap breached ($CAP_ARTIFACTS_PER_RUN per run): $RUN_ARTIFACTS present" >&2
  [ "$WORST" -lt "$EXIT_BUDGET" ] && WORST="$EXIT_BUDGET"
fi

# Copy-pasteable repository-relative reproduction command for the run.
declare -a RUN_SELECTION=()
if [ "$SELECTOR" = "--phase" ]; then
  RUN_SELECTION+=(--phase "$PHASE")
else
  RUN_SELECTION+=(--manifest "$MANIFEST")
fi
for c in "${CASES[@]}"; do RUN_SELECTION+=(--case "$c"); done
RUN_REPRO="$(repro_command "${RUN_SELECTION[@]}")"

# Cardinality: exactly one summary after all case terminals, then exactly
# one run-terminal closing the invocation.
COUNTS_JSON="$(python3 - "$LOG" <<'PYEOF'
import json, sys, collections
c = collections.Counter()
for line in open(sys.argv[1]):
    event = json.loads(line)
    if event["event"] == "case-terminal":
        c[event["status"]] += 1
print(json.dumps(dict(c), sort_keys=True))
PYEOF
)"
emit summary "counts=$COUNTS_JSON" "worst_class=$WORST" "repro_cmd=$RUN_REPRO"
emit run-terminal "worst_class=$WORST" "repro_cmd=$RUN_REPRO"

python3 -B - "$SUMMARY" "$LOG" "$WORST" "$CAP_ARTIFACT_INDEX_BYTES" "$SUMMARY_SCHEMA" \
  "$REPO_ROOT" "$OBS_BINARY" "$CAP_SELECTED_CASES" "$OBS_VERSION" <<'PYEOF'
import json, sys, hashlib, os, collections
summary_path, log_path = sys.argv[1], sys.argv[2]
worst, index_cap = int(sys.argv[3]), int(sys.argv[4])
summary_schema, repo_root, obs_binary, case_cap, obs_version = sys.argv[5:]
sys.path.insert(0, os.path.join(repo_root, "scripts", "ci"))
import new_domains_observe as observation

rows = []
projection, obs_metadata = None, None
last_event = None
try:
    log_digest = hashlib.sha256()
    with open(log_path, "rb") as log:
        for line in log:
            log_digest.update(line)
            event = json.loads(line)
            last_event = event["event"]
            if obs_version:
                if last_event == "run-start":
                    projection = observation.Projection(event, int(case_cap))
                elif projection is not None:
                    projection.record(event)
            if last_event == "case-terminal":
                rows.append({"case": event["case"], "status": event["status"],
                             "reason": event.get("reason", ""),
                             "repro_cmd": event.get("repro_cmd", "")})
    if obs_version:
        if projection is None or last_event != "run-terminal":
            raise observation.Refusal(14, "operational event cap prevented native finalization")
        obs_metadata = projection.retain(obs_binary, os.path.dirname(summary_path))
except observation.Refusal as error:
    print(f"native observation refusal class={error.exit_class}: {error}", file=sys.stderr)
    sys.exit(error.exit_class)
except OSError as error:
    print(f"could not retain run evidence: {error}", file=sys.stderr)
    sys.exit(18)

counts = dict(collections.Counter(row["status"] for row in rows))
summary = {
    "schema": summary_schema,
    "log_file": os.path.basename(log_path),
    "log_sha256": log_digest.hexdigest(),
    "worst_exit_class": worst,
    "counts": counts,
    "cases": rows,
}
if obs_metadata is not None:
    summary["observability"] = obs_metadata
payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
truncated = False
while len(payload.encode()) > index_cap:
    truncated = True
    rows = rows[: len(rows) // 2]
    summary["cases"] = rows
    summary["truncated"] = True
    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
with open(summary_path, "w") as fh:
    fh.write(payload)
if truncated:
    print(f"artifact index exceeded {index_cap} bytes; summary truncated (class stays budgeted)", file=sys.stderr)
print(f"summary: {json.dumps(counts, sort_keys=True)} -> exit {worst}")
print(f"retained: {summary_path}")
PYEOF
SUMMARY_EXIT=$?
[ "$SUMMARY_EXIT" -eq 0 ] || exit "$SUMMARY_EXIT"

exit "$WORST"
