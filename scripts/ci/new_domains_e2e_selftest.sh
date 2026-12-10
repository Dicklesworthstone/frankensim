#!/usr/bin/env bash
# Self-test battery for scripts/ci/new_domains_e2e.sh (bead rjoq.8).
#
# Proves the runner's own contract with fixture manifests in a scratch
# directory: argument refusals, manifest schema refusals, deterministic
# listing, tighten-only overrides, exit-class mapping for authority /
# refusal / production-failure / budget cases, summary+log agreement, and
# replay tamper detection. Set FS_OBS_JOURNAL_BIN to also exercise the native
# evidence contract with a prebuilt binary. Every runner invocation is real.
set -u -o pipefail

RUNNER="$(cd "$(dirname "$0")" && pwd)/new_domains_e2e.sh"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
SCRATCH="$REPO_ROOT/.e2e-out/selftest-$$"
[ ! -L "$REPO_ROOT/.e2e-out" ] && mkdir -p "$REPO_ROOT/.e2e-out" && mkdir "$SCRATCH" || exit 18
trap 'rm -rf "$SCRATCH"' EXIT

run_manifest() {
  local manifest="$1"; shift
  bash "$RUNNER" --manifest "${manifest#"$REPO_ROOT"/}" "$@"
}

PASS=0
FAIL=0
check() { # description expected-exit actual-exit
  if [ "$2" -eq "$3" ]; then
    PASS=$((PASS + 1))
  else
    FAIL=$((FAIL + 1))
    echo "SELFTEST FAIL: $1 (expected exit $2, got $3)" >&2
  fi
}

fixture() { # name body...
  local path="$SCRATCH/$1"
  shift
  printf '%s\n' "$@" > "$path"
  echo "$path"
}

CASE_HEADER='schema = "frankensim.new-domains.case-manifest.v1"'

# --- usage refusals -------------------------------------------------------
bash "$RUNNER" --no-such-flag >/dev/null 2>&1
check "unknown flag refuses as usage" 10 $?
bash "$RUNNER" --phase nope --list >/dev/null 2>&1
check "unknown phase refuses as usage" 10 $?
bash "$RUNNER" --phase e1 --manifest x.toml >/dev/null 2>&1
check "phase+manifest are mutually exclusive" 10 $?
bash "$RUNNER" --manifest x.toml --phase e1 --list >/dev/null 2>&1
check "manifest+phase are mutually exclusive in reverse order" 10 $?
bash "$RUNNER" --manifest x.toml --manifest y.toml --check >/dev/null 2>&1
check "repeating the manifest selector refuses before opening either path" 10 $?
bash "$RUNNER" --phase e0a --phase e0a --list >/dev/null 2>&1
check "repeating the phase selector refuses even for the same phase" 10 $?
for MODE in --check --list --self-test --negative --replay --run; do
  case "$MODE" in
    --negative) EXTRA=(neg-probe) ;;
    --replay) EXTRA=(receipt.json) ;;
    --run) EXTRA=(full) ;;
    *) EXTRA=() ;;
  esac
  bash "$RUNNER" "$MODE" "${EXTRA[@]}" >/dev/null 2>&1
  check "$MODE refuses without a selector" 10 $?
done
bash "$RUNNER" --manifest "" --list >/dev/null 2>&1
check "empty manifest selector refuses" 10 $?
bash "$RUNNER" --phase 'e0a e0b' --list >/dev/null 2>&1
check "phase must be one slug" 10 $?
bash "$RUNNER" --seed not-a-number --list >/dev/null 2>&1
check "non-integer seed refuses" 10 $?
run_manifest "$SCRATCH/absent.toml" --list >/dev/null 2>&1
check "missing manifest is unqualified infrastructure" 18 $?
bash "$RUNNER" --manifest "$SCRATCH/absent.toml" --list >/dev/null 2>&1
check "absolute manifest is rejected as a selector" 10 $?
bash "$RUNNER" --manifest '../e0a.toml' --list >/dev/null 2>&1
check "manifest traversal is rejected before looking for the file" 10 $?
ln -s ../missing.toml "$SCRATCH/linked.toml"
run_manifest "$SCRATCH/linked.toml" --list >/dev/null 2>&1
check "symlinked manifest is rejected before opening it" 10 $?

# --- manifest schema refusals --------------------------------------------
M="$(fixture e1.toml 'schema = "wrong.schema.v9"' 'phase = "e1"')"
run_manifest "$M" --validate-only >/dev/null 2>&1
check "wrong schema string refuses" 10 $?

M="$(fixture e1.toml "$CASE_HEADER" 'phase = "e2"')"
run_manifest "$M" --validate-only >/dev/null 2>&1
check "phase/file-stem mismatch refuses" 10 $?

M="$(fixture e1.toml "$CASE_HEADER" 'phase = "e1"' 'undeclared_field = 1' '[[case]]' 'id = "a-case-x"')"
run_manifest "$M" --validate-only >/dev/null 2>&1
check "unknown top-level field refuses (no silent semantics)" 10 $?

good_case() { # id extra-lines...
  local id="$1"; shift
  printf '%s\n' '[[case]]' "id = \"$id\"" 'version = 1' 'purpose = "p"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'gauntlet_tier = "G0"' \
    'seed = 7' 'max_wall_seconds = 60' "$@"
}

M="$SCRATCH/e1.toml"
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case case-dup 'entry_command = ["true"]' 'expected = "authority"'
  good_case case-dup 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
run_manifest "$M" --validate-only >/dev/null 2>&1
check "duplicate semantic case id refuses" 10 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case esc-case 'entry_command = ["/bin/echo", "hi"]' 'expected = "authority"'
} > "$M"
run_manifest "$M" --validate-only >/dev/null 2>&1
check "absolute command word refuses as path escape" 10 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case ref-case 'entry_command = ["false"]' 'expected = "refusal"'
} > "$M"
run_manifest "$M" --validate-only >/dev/null 2>&1
check "refusal case without pattern refuses" 10 $?

# --- listing and selection ------------------------------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case list-b 'entry_command = ["true"]' 'expected = "authority"'
  good_case list-a 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
LISTED="$(run_manifest "$M" --list 2>/dev/null | cut -f2 | paste -sd, -)"
[ "$LISTED" = "list-b,list-a" ]
check "listing preserves deterministic manifest order" 0 $?
run_manifest "$M" --case no-such-case --list >/dev/null 2>&1
check "unknown --case selection refuses" 10 $?

E0A="$SCRATCH/e0a.toml"
{ printf '%s\n' "$CASE_HEADER" 'phase = "e0a"'
  good_case e0a-legacy 'entry_command = ["true"]' 'expected = "authority"'
  good_case e0a.ledger_package_migration 'entry_command = ["true"]' 'expected = "authority"'
} > "$E0A"
LISTED="$(run_manifest "$E0A" --case e0a.ledger_package_migration --list | cut -f2)"
[ "$LISTED" = "e0a.ledger_package_migration" ]
check "phase-qualified --case selects only the exact id" 0 $?
for BAD_CASE in e0b.ledger_package_migration e0a..migration e0a.migration_ e0a.migration/escape; do
  { printf '%s\n' "$CASE_HEADER" 'phase = "e0a"'
    good_case "$BAD_CASE" 'entry_command = ["true"]' 'expected = "authority"'
  } > "$E0A"
  run_manifest "$E0A" --check >/dev/null 2>&1
  check "unsafe or mismatched case id $BAD_CASE refuses" 10 $?
done

# --- execution exit classes ----------------------------------------------
run_one() { # manifest extra-args...
  local manifest="$1"; shift
  run_manifest "$manifest" --output-dir "$SCRATCH/out-$RANDOM$RANDOM" "$@" >/dev/null 2>&1
}

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case ok-auth 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
run_one "$M"
check "authority case passes with exit 0" 0 $?
run_manifest "$M" --output-dir "$SCRATCH/../outside-$PPID" >/dev/null 2>&1
check "output traversal refuses before creating a directory" 18 $?
ln -s "$SCRATCH/never-created" "$SCRATCH/out-link"
run_manifest "$M" --output-dir "$SCRATCH/out-link/nested" >/dev/null 2>&1
check "symbolic output parent refuses before creating a directory" 18 $?
test ! -e "$SCRATCH/never-created"
check "the output refusal created no target" 0 $?
mkdir "$SCRATCH/existing-output"
run_manifest "$M" --output-dir "$SCRATCH/existing-output" >/dev/null 2>&1
check "an existing output directory cannot be reused" 18 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case prod-fail 'entry_command = ["false"]' 'expected = "authority"'
} > "$M"
run_one "$M"
check "failing production maps to class 12" 12 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case ref-ok 'entry_command = ["grep", "--no-such-flag-zz"]' 'expected = "refusal"' \
    'expected_refusal_pattern = "unrecognized option|unknown option|usage"'
} > "$M"
run_one "$M"
check "matched refusal is exit 0" 0 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case ref-mismatch 'entry_command = ["true"]' 'expected = "refusal"' \
    'expected_refusal_pattern = "never-printed"'
} > "$M"
run_one "$M"
check "expected-refusal-but-authority maps to class 11" 11 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case checker-refuses 'entry_command = ["true"]' 'expected = "authority"' \
    'checker_command = ["false"]'
} > "$M"
run_one "$M"
check "independent checker refusal maps to class 13" 13 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  printf '%s\n' '[[case]]' 'id = "budget-case"' 'version = 1' 'purpose = "p"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'gauntlet_tier = "G0"' \
    'seed = 7' 'max_wall_seconds = 1' 'entry_command = ["sleep", "10"]' \
    'expected = "authority"'
} > "$M"
run_one "$M"
check "wall-budget exhaustion maps to class 14" 14 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case ordinary-124 'entry_command = ["bash", "-c", "echo declared-refusal; exit 124"]' \
    'expected = "refusal"' 'expected_refusal_pattern = "declared-refusal"'
} > "$M"
run_one "$M"
check "an ordinary exit 124 retains its distinct declared refusal" 0 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case seed-locked 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
run_one "$M" --seed 99
check "seed override on a non-overridable case is unqualified (18)" 18 $?

# --- tighten-only budget override ----------------------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  printf '%s\n' '[[case]]' 'id = "tighten-case"' 'version = 1' 'purpose = "p"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'gauntlet_tier = "G0"' \
    'seed = 7' 'max_wall_seconds = 3600' 'entry_command = ["sleep", "5"]' \
    'expected = "authority"'
} > "$M"
run_manifest "$M" --output-dir "$SCRATCH/tighten-out" --max-wall-seconds 1 >/dev/null 2>&1
check "--max-wall-seconds tightens the manifest budget" 14 $?

# --- cancellation and drain ----------------------------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  printf '%s\n' '[[case]]' 'id = "cancel-clean"' 'version = 1' 'purpose = "p"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'gauntlet_tier = "G0"' \
    'seed = 7' 'max_wall_seconds = 60' 'entry_command = ["sleep", "30"]' \
    'expected = "authority"'
} > "$M"
run_one "$M" --cancel-after 1
check "clean cancellation drains and maps to class 15" 15 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  printf '%s\n' '[[case]]' 'id = "cancel-stubborn"' 'version = 1' 'purpose = "p"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'gauntlet_tier = "G0"' \
    'seed = 7' 'max_wall_seconds = 60' \
    'entry_command = ["bash", "-c", "trap \"\" TERM; sleep 60"]' \
    'expected = "authority"'
} > "$M"
run_one "$M" --cancel-after 1
check "TERM-ignoring child is KILLed and maps to class 15 (drain failure)" 15 $?

# A descendant can change process group, close its output pipes and outlive
# the leader. A runner that checks only the leader would count this as pass.
DESCENDANT="$SCRATCH/descendant.py"
cat > "$DESCENDANT" <<'PYEOF'
from pathlib import Path
import os, signal, subprocess, sys, time

directory = Path(os.environ["NEW_DOMAINS_CASE_DIR"])
if len(sys.argv) == 2:
    def drained(_signal, _frame):
        (directory / "drained").touch()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, drained)
    (directory / "ready").touch()
    time.sleep(30)
else:
    worker = subprocess.Popen(
        [sys.executable, __file__, "worker"], process_group=0,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    until = time.monotonic() + 3
    while not (directory / "ready").is_file():
        if worker.poll() is not None or time.monotonic() >= until:
            raise SystemExit(1)
        time.sleep(0.01)
PYEOF
DESC_REL="${DESCENDANT#"$REPO_ROOT"/}"
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case descendant-left "entry_command = [\"python3\", \"$DESC_REL\"]" 'expected = "authority"'
} > "$M"
OUT="$SCRATCH/descendant-out"
run_manifest "$M" --output-dir "$OUT" >/dev/null 2>&1
check "an exited leader cannot pass with a live worker in another session group" 15 $?
test -f "$OUT/descendant-left/drained"
check "the separately grouped worker receives TERM and completes its cleanup" 0 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case interrupt-active \
    'entry_command = ["bash", "-c", "trap \"touch \\\"${NEW_DOMAINS_CASE_DIR}/drained\\\"; exit 0\" TERM; touch \"${NEW_DOMAINS_CASE_DIR}/ready\"; sleep 30"]' \
    'expected = "authority"'
  good_case interrupt-next 'entry_command = ["false"]' 'expected = "authority"'
} > "$M"
INTERRUPT_OUT="$SCRATCH/interrupted"
python3 - "$RUNNER" "${M#"$REPO_ROOT"/}" "$INTERRUPT_OUT" <<'PYEOF'
from pathlib import Path
import json, subprocess, sys, time

runner, manifest, output_path = sys.argv[1:]
output = Path(output_path)
case = output / "interrupt-active"
process = subprocess.Popen(
    ["bash", runner, "--manifest", manifest, "--output-dir", output_path],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
try:
    until = time.monotonic() + 6
    while not (case / "ready").exists():
        if process.poll() is not None or time.monotonic() >= until:
            process.terminate()
            raise AssertionError("runner never reached the active case")
        time.sleep(0.02)
    process.terminate()
    assert process.wait(timeout=15) == 15
finally:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
rows = json.loads((output / "summary.json").read_bytes())["cases"]
assert [row["status"] for row in rows] == ["cancelled", "not-run"], rows
assert (case / "drained").is_file()
assert not (output / "interrupt-next").exists()
PYEOF
check "caller TERM drains the active case and leaves every later case unlaunched" 0 $?
run_manifest "$M" --replay "$INTERRUPT_OUT/summary.json" --replay-input-root "$INTERRUPT_OUT" \
  --replay-output-root "$SCRATCH/interrupted-replay" >/dev/null 2>&1
check "the interrupted run retains a complete replayable case set" 0 $?

# --- output budget --------------------------------------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  printf '%s\n' '[[case]]' 'id = "output-hog"' 'version = 1' 'purpose = "p"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'gauntlet_tier = "G0"' \
    'seed = 7' 'max_wall_seconds = 60' 'max_output_bytes = 1024' \
    'entry_command = ["bash", "-c", "yes overflow | head -c 100000"]' \
    'expected = "authority"'
} > "$M"
run_one "$M"
check "output over the declared cap maps to class 14" 14 $?

for BYTES in 1023 1024 1025; do
  { printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
    good_case combined-output \
      "entry_command = [\"python3\", \"-c\", \"import os,sys; os.write(1, b'a'*512); os.write(2, b'b'*(int(sys.argv[1])-512))\", \"$BYTES\"]" \
      'max_output_bytes = 1024' 'expected = "authority"'
  } > "$M"
  OUT="$SCRATCH/output-$BYTES"
  EXPECT=0 CAPTURED="$BYTES"
  if [ "$BYTES" -gt 1024 ]; then EXPECT=14 CAPTURED=1024; fi
  run_manifest "$M" --output-dir "$OUT" >/dev/null 2>&1
  check "combined live output enforces the boundary at $BYTES bytes" "$EXPECT" $?
  SIZE=$(( $(wc -c < "$OUT/combined-output/stdout.txt") + $(wc -c < "$OUT/combined-output/stderr.txt") ))
  [ "$SIZE" -eq "$CAPTURED" ]
  check "combined retained bytes at $BYTES total $CAPTURED" 0 $?
done

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case live-flood \
    'entry_command = ["bash", "-c", "while true; do printf abcdefghijklmnop; printf abcdefghijklmnop >&2; done"]' \
    'max_output_bytes = 1024' 'expected = "authority"'
} > "$M"
OUT="$SCRATCH/live-flood-out"
run_manifest "$M" --output-dir "$OUT" >/dev/null 2>&1
check "an ongoing combined flood is terminated as budget exhaustion" 14 $?
python3 -c 'from pathlib import Path; import sys
case = Path(sys.argv[1])
reason, code, count, drain, duration = (case / "production-supervision.tsv").read_text().split()
assert (reason, count, drain) == ("output-budget", "1024", "terminated")
assert int(duration) < 10_000_000_000
assert sum((case/name).stat().st_size for name in ("stdout.txt","stderr.txt")) == 1024' "$OUT/live-flood"
check "the flood drains before wall expiry and retains only the admitted bytes" 0 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case repeat-flood \
    'entry_command = ["bash", "-c", "printf ok; if [ \"${NEW_DOMAINS_CASE_DIR##*/}\" = repeat ]; then yes repeat; fi"]' \
    'max_output_bytes = 1024' 'expected = "authority"' 'determinism_class = "repo-deterministic"'
} > "$M"
run_one "$M" --determinism-repeat
check "deterministic repeat enforces the live output cap" 14 $?
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case checker-flood 'entry_command = ["true"]' 'checker_command = ["yes", "checker"]' \
    'max_output_bytes = 1024' 'expected = "authority"'
} > "$M"
run_one "$M"
check "independent checker enforces the live output cap" 14 $?

# --- determinism repeat ---------------------------------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case det-stable 'entry_command = ["echo", "stable"]' 'expected = "authority"' \
    'determinism_class = "repo-deterministic"'
} > "$M"
run_one "$M" --determinism-repeat
check "byte-identical repeat stays exit 0" 0 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case det-drifty 'entry_command = ["bash", "-c", "echo $RANDOM$$"]' \
    'expected = "authority"' 'determinism_class = "repo-deterministic"'
} > "$M"
run_one "$M" --determinism-repeat
check "drifting stdout under --determinism-repeat maps to class 16" 16 $?
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case det-repeat-fails 'entry_command = ["bash", "-c", "printf same; [ \"${NEW_DOMAINS_CASE_DIR##*/}\" != repeat ]"]' \
    'expected = "authority"' 'determinism_class = "repo-deterministic"'
} > "$M"
run_one "$M" --determinism-repeat
check "identical stdout cannot hide a failing repeat process" 16 $?
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case det-repeat-short 'entry_command = ["bash", "-c", "printf prefix; if [ \"${NEW_DOMAINS_CASE_DIR##*/}\" != repeat ]; then printf tail; fi"]' \
    'expected = "authority"' 'determinism_class = "repo-deterministic"'
} > "$M"
run_one "$M" --determinism-repeat
check "a strict stdout prefix is an explicit determinism failure" 16 $?

# --- redaction by construction --------------------------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case no-secret-env \
    'entry_command = ["bash", "-c", "[ -z \"${SELFTEST_FAKE_SECRET_TOKEN:-}\" ]"]' \
    'expected = "authority"'
} > "$M"
SELFTEST_FAKE_SECRET_TOKEN="must-never-reach-children" run_one "$M"
check "credential-shaped env vars are scrubbed from children" 0 $?
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case no-secret-checker 'entry_command = ["true"]' \
    'checker_command = ["bash", "-c", "[ -z \"${SELFTEST_FAKE_SECRET_TOKEN:-}\" ]"]' \
    'expected = "authority"'
} > "$M"
SELFTEST_FAKE_SECRET_TOKEN="must-never-reach-checkers" run_one "$M"
check "independent checker gets the same scrubbed environment" 0 $?

# --- summary, log agreement, replay, and tamper ---------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case replay-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
OUT="$SCRATCH/replay-out"
run_manifest "$M" --output-dir "$OUT" >/dev/null 2>&1
check "replay fixture run passes" 0 $?
REPLAY_IN="$SCRATCH/replay-in"; REPLAY_OUT="$SCRATCH/replay-out-root"
mkdir -p "$REPLAY_IN" && cp "$OUT/summary.json" "$OUT/runner-log.jsonl" "$REPLAY_IN/"
run_manifest "$M" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" --replay-output-root "$REPLAY_OUT" >/dev/null 2>&1
check "replay agrees with an untouched run (canonical roots form)" 0 $?
[ -f "$REPLAY_OUT/replay-verdict.json" ]
check "replay retains a verdict artifact in the fresh output root" 0 $?
run_manifest "$SCRATCH/different/e1.toml" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" --replay-output-root "$SCRATCH/wrong-manifest-replay" >/dev/null 2>&1
check "replay rejects the same phase stem at a different manifest path" 17 $?
test ! -e "$SCRATCH/wrong-manifest-replay"
check "a mismatched replay manifest creates no output" 0 $?
ln -s "$OUT/summary.json" "$REPLAY_IN/linked-receipt.json"
run_manifest "$M" --replay "$REPLAY_IN/linked-receipt.json" --replay-input-root "$REPLAY_IN" --replay-output-root "$SCRATCH/linked-receipt-out" >/dev/null 2>&1
check "a receipt resolving outside its input root refuses before reading" 18 $?
mv "$M" "$SCRATCH/original-e1.toml"
run_manifest "$M" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" --replay-output-root "$SCRATCH/no-live-source-replay" >/dev/null 2>&1
check "the selected retained manifest can replay without a live definition" 0 $?
mv "$SCRATCH/original-e1.toml" "$M"
for BYTES in 65535 65536 65537; do
  PADDED_IN="$SCRATCH/replay-$BYTES-input"
  mkdir "$PADDED_IN"
  python3 - "$OUT" "$PADDED_IN" "$BYTES" <<'PYEOF'
from pathlib import Path
import hashlib, json, sys
source, target = map(Path, sys.argv[1:3])
limit = int(sys.argv[3])
summary = json.loads((source / "summary.json").read_bytes())
head, tail = (source / summary["log_file"]).read_bytes().split(b"\n", 1)
raw = head.ljust(limit - 1, b" ") + b"\n" + tail
assert raw.find(b"\n") == limit - 1
(target / summary["log_file"]).write_bytes(raw)
summary["log_sha256"] = hashlib.sha256(raw).hexdigest()
(target / "summary.json").write_text(json.dumps(summary))
PYEOF
  EXPECT=0
  if [ "$BYTES" -gt 65536 ]; then EXPECT=14; fi
  run_manifest "$M" --replay "$PADDED_IN/summary.json" --replay-input-root "$PADDED_IN" --replay-output-root "$SCRATCH/replay-$BYTES-output" >/dev/null 2>&1
  check "replay enforces the event-byte boundary at $BYTES" "$EXPECT" $?
done
LARGE_SUMMARY="$SCRATCH/large-summary-input"
mkdir "$LARGE_SUMMARY"
python3 -c 'import sys; f=open(sys.argv[1],"wb"); f.truncate(16777217); f.close()' "$LARGE_SUMMARY/summary.json"
run_manifest "$M" --replay "$LARGE_SUMMARY/summary.json" --replay-input-root "$LARGE_SUMMARY" --replay-output-root "$SCRATCH/large-summary-output" >/dev/null 2>&1
check "replay refuses an oversized summary before decoding it" 14 $?
test ! -e "$SCRATCH/replay-65537-output" && test ! -e "$SCRATCH/large-summary-output"
check "a replay budget refusal leaves the output absent" 0 $?
run_manifest "$M" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" --replay-output-root "$REPLAY_IN" >/dev/null 2>&1
check "replay refuses equal input and output roots as class 18" 18 $?
NESTED_IN="$SCRATCH/nested-in"; mkdir -p "$NESTED_IN"
cp "$OUT/summary.json" "$OUT/runner-log.jsonl" "$NESTED_IN/"
mkdir -p "$NESTED_IN/child"
run_manifest "$M" --replay "$NESTED_IN/summary.json" --replay-input-root "$NESTED_IN" --replay-output-root "$NESTED_IN/child" >/dev/null 2>&1
check "replay refuses nested (overlapping) roots as class 18" 18 $?
ESCAPED_OUT="$SCRATCH/escape-parent/child"
run_manifest "$M" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" --replay-output-root "/tmp/nd-e2e-escape-$$" >/dev/null 2>&1
check "replay refuses repository-external output root as class 18" 18 $?
PREEXISTING="$SCRATCH/preexisting-out"; mkdir -p "$PREEXISTING"
run_manifest "$M" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" --replay-output-root "$PREEXISTING" >/dev/null 2>&1
check "replay refuses a preexisting output root as class 18" 18 $?
[ ! -e "$REPLAY_OUT.x" ]
printf '%s\n' '{"schema":"x","seq":999,"event":"case-terminal","case":"replay-case","status":"passed"}' >> "$REPLAY_IN/runner-log.jsonl"
run_manifest "$M" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" --replay-output-root "$SCRATCH/tamper-out" >/dev/null 2>&1
check "appended (tampered) log fails replay as class 17" 17 $?

# --- property/metamorphic battery ----------------------------------------
# Manifest key order must not change the projection or the verdict.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  printf '%s\n' '[[case]]' 'id = "key-order-case"' 'version = 1' 'purpose = "p"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'gauntlet_tier = "G0"' \
    'seed = 7' 'max_wall_seconds = 60' 'entry_command = ["true"]' \
    'expected = "authority"'
} > "$M"
LIST_A="$(run_manifest "$M" --list 2>/dev/null)"
{ printf '%s\n' 'phase = "e1"' "$CASE_HEADER"
  printf '%s\n' '[[case]]' 'expected = "authority"' 'entry_command = ["true"]' \
    'max_wall_seconds = 60' 'seed = 7' 'gauntlet_tier = "G0"' \
    'owning_bead = "frankensim-ext-epic-gov-rjoq.8"' 'purpose = "p"' \
    'version = 1' 'id = "key-order-case"'
} > "$M"
LIST_B="$(run_manifest "$M" --list 2>/dev/null)"
[ -n "$LIST_A" ] && [ "$LIST_A" = "$LIST_B" ]
check "manifest key order does not change the projection" 0 $?

# Case-selection permutations must produce the same summary counts.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case perm-a 'entry_command = ["true"]' 'expected = "authority"'
  good_case perm-b 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
run_manifest "$M" --output-dir "$SCRATCH/perm-ab" --case perm-a --case perm-b >/dev/null 2>&1
run_manifest "$M" --output-dir "$SCRATCH/perm-ba" --case perm-b --case perm-a >/dev/null 2>&1
python3 - "$SCRATCH/perm-ab/summary.json" "$SCRATCH/perm-ba/summary.json" <<'PYCMP'
import json, sys
ab, ba = (json.load(open(path)) for path in sys.argv[1:3])
assert ab["counts"] == ba["counts"] == {"passed": 2}, (ab["counts"], ba["counts"])
assert sorted(row["case"] for row in ab["cases"]) == sorted(row["case"] for row in ba["cases"])
PYCMP
check "case-selection permutation is semantically invariant" 0 $?

# The declared seed must actually reach the child.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case seed-visible \
    'entry_command = ["bash", "-c", "[ \"$NEW_DOMAINS_SEED\" = 7 ]"]' \
    'expected = "authority"'
} > "$M"
run_one "$M"
check "the manifest seed reaches the child environment" 0 $?

# A truncated log must fail replay as tamper.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case trunc-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
OUT="$SCRATCH/trunc-out"
run_manifest "$M" --output-dir "$OUT" >/dev/null 2>&1
sed -i '' -e '$d' "$OUT/runner-log.jsonl" 2>/dev/null || sed -i -e '$d' "$OUT/runner-log.jsonl"
TRUNC_IN="$SCRATCH/trunc-in"; mkdir -p "$TRUNC_IN"
cp "$OUT/summary.json" "$OUT/runner-log.jsonl" "$TRUNC_IN/"
run_manifest "$M" --replay "$TRUNC_IN/summary.json" --replay-input-root "$TRUNC_IN" --replay-output-root "$SCRATCH/trunc-replay" >/dev/null 2>&1
check "a truncated log fails replay as class 17" 17 $?

# An in-place event edit (no append) must also fail replay.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case edit-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
OUT="$SCRATCH/edit-out"
run_manifest "$M" --output-dir "$OUT" >/dev/null 2>&1
sed -i '' -e 's/"status": "passed"/"status": "failed"/' "$OUT/runner-log.jsonl" 2>/dev/null \
  || sed -i -e 's/"status": "passed"/"status": "failed"/' "$OUT/runner-log.jsonl"
EDIT_IN="$SCRATCH/edit-in"; mkdir -p "$EDIT_IN"
cp "$OUT/summary.json" "$OUT/runner-log.jsonl" "$EDIT_IN/"
run_manifest "$M" --replay "$EDIT_IN/summary.json" --replay-input-root "$EDIT_IN" --replay-output-root "$SCRATCH/edit-replay" >/dev/null 2>&1
check "an in-place edited log fails replay as class 17" 17 $?

# Repository-relative selectors stay stable across working directories.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case pathform-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
ROOT_OUT="$(cd "$REPO_ROOT" && run_manifest "$M" --validate-only 2>/dev/null)"
NESTED_OUT="$(cd "$SCRATCH" && run_manifest "$M" --validate-only 2>/dev/null)"
[ -n "$ROOT_OUT" ] && [ "$ROOT_OUT" = "$NESTED_OUT" ]
check "repository-relative manifest selection is independent of the working directory" 0 $?
PHASE_LIST="$(bash "$RUNNER" --phase e0a --list 2>/dev/null)"
MANIFEST_LIST="$(bash "$RUNNER" --manifest tests/e2e/new_domains/e0a.toml --list 2>/dev/null)"
[ -n "$PHASE_LIST" ] && [ "$PHASE_LIST" = "$MANIFEST_LIST" ]
check "an official phase and its explicit manifest select the same case set" 0 $?

# --- canonical modes: --check and --run smoke|full -------------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case check-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
CHECK_OUT="$(run_manifest "$M" --check 2>/dev/null)"
case "$CHECK_OUT" in "check OK:"*) : ;; *) false ;; esac
check "--check performs closure without execution and renders canonically" 0 $?
run_manifest "$M" --validate-only >/dev/null 2>&1
check "--validate-only remains a compatibility alias of --check" 0 $?

# Route closure: an entry point resolving neither on PATH nor under the
# repository is a typed refusal.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case ghost-case 'entry_command = ["./no-such-helper-anywhere"]' 'expected = "authority"'
} > "$M"
run_manifest "$M" --check >/dev/null 2>&1
check "--check refuses an unresolvable route entry as class 10" 10 $?

# Smoke mode executes only cases whose manifest declaration includes
# profiles = ["smoke"]; a failing full-only case would poison the verdict.
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case smoke-only 'entry_command = ["true"]' 'expected = "authority"' 'profiles = ["smoke"]'
  good_case full-only-fails 'entry_command = ["false"]' 'expected = "authority"'
} > "$M"
run_manifest "$M" --run smoke --output-dir "$SCRATCH/smoke-out" >/dev/null 2>&1
check "--run smoke executes only the declared smoke case" 0 $?
python3 - "$SCRATCH/smoke-out/summary.json" <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))
ids = [row["case"] for row in s["cases"]]
raise SystemExit(0 if ids == ["smoke-only"] else 1)
PYEOF
check "--run smoke selected exactly the smoke-profiled case" 0 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case plain-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
run_manifest "$M" --run smoke >/dev/null 2>&1
check "--run smoke with no smoke-profiled cases refuses as class 10" 10 $?

# --- frozen negative probes via [[negative]] declarations ------------------
NEG_M="$SCRATCH/neg-dir-e1/e1.toml"; mkdir -p "$(dirname "$NEG_M")"
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"' \
    '' '[[negative]]' 'id = "neg-schema-mismatch"' \
    'purpose = "runner refuses a wrong schema string"' \
    'probe = "schema-mismatch"' 'expect_exit = 10'
} > "$NEG_M"
run_manifest "$NEG_M" --negative neg-schema-mismatch >/dev/null 2>&1
check "declared negative probe agrees with its frozen expectation (exit 0)" 0 $?
run_manifest "$NEG_M" --negative not-declared-anywhere >/dev/null 2>&1
check "undeclared negative id refuses as class 10" 10 $?
sed -i '' 's/expect_exit = 10/expect_exit = 14/' "$NEG_M" 2>/dev/null \
  || sed -i 's/expect_exit = 10/expect_exit = 14/' "$NEG_M"
run_manifest "$NEG_M" --negative neg-schema-mismatch >/dev/null 2>&1
check "negative probe disagreeing with a tampered expectation fails as class 17" 17 $?

# --- literal hard caps ------------------------------------------------------
CAPS_M="$SCRATCH/caps/e1.toml"
mkdir -p "$(dirname "$CAPS_M")"
{
  printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  i=1
  while [ "$i" -le 257 ]; do
    good_case "cap-case-$i" 'entry_command = ["true"]' 'expected = "authority"'
    i=$((i + 1))
  done
} > "$CAPS_M"
CAP_FAILURE="$(run_manifest "$CAPS_M" --list 2>&1)"
check "a 257-case manifest exceeds the per-manifest cap as class 10" 10 $?
case "$CAP_FAILURE" in *'257 cases exceed the hard cap of 256') : ;; *) false ;; esac
check "the case cap fixture reaches the count guard" 0 $?

{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case big-cap 'entry_command = ["true"]' 'expected = "authority"' 'max_output_bytes = 999999999'
} > "$M"
run_manifest "$M" --list >/dev/null 2>&1
check "declared output budget above the child ceiling refuses as class 10" 10 $?

# --- reproduction commands and redaction of durations ----------------------
{ printf '%s\n' "$CASE_HEADER" 'phase = "e1"'
  good_case repro-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$M"
OUT="$SCRATCH/repro-out"
run_manifest "$M" --output-dir "$OUT" >/dev/null 2>&1
python3 - "$OUT/summary.json" <<'PYEOF'
import json, os, sys
s = json.load(open(sys.argv[1]))
rows = s["cases"]
base = os.path.dirname(sys.argv[1])
ok = len(rows) == 1 and rows[0].get("repro_cmd", "").startswith(
    "scripts/ci/new_domains_e2e.sh --run full --manifest ")
canonical_clean = True
for line in open(os.path.join(base, s["log_file"])):
    if "elapsed_seconds" in json.loads(line):
        canonical_clean = False
volatile_exists = os.path.isfile(os.path.join(base, rows[0]["case"], "volatile.jsonl"))
raise SystemExit(0 if ok and canonical_clean and volatile_exists else 1)
PYEOF
check "terminals carry repro commands; durations stay out of canonical rows" 0 $?

QUOTED_M="$SCRATCH/manifest with space/e0a.toml"
mkdir -p "$(dirname "$QUOTED_M")"
{ printf '%s\n' "$CASE_HEADER" 'phase = "e0a"'
  good_case e0a.ledger_package_migration 'entry_command = ["true"]' 'expected = "authority"'
} > "$QUOTED_M"
OUT="$SCRATCH/repro-exact-out"
run_manifest "$QUOTED_M" --case e0a.ledger_package_migration --output-dir "$OUT" >/dev/null 2>&1
REPRO="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cases"][0]["repro_cmd"])' "$OUT/summary.json")"
case "$REPRO" in *' --seed '*|*' --output-dir '*) false ;; *' --case e0a.ledger_package_migration') : ;; *) false ;; esac
check "case reproduction leaves the locked seed and fresh output to the runner" 0 $?
QUOTED_REL="${QUOTED_M#"$REPO_ROOT"/}"
python3 -c 'import shlex,sys; assert shlex.split(sys.argv[1]) == [
    "scripts/ci/new_domains_e2e.sh", "--run", "full", "--manifest", sys.argv[2],
    "--case", "e0a.ledger_package_migration",
]' "$REPRO" "$QUOTED_REL"
check "the case reproduction command preserves the quoted manifest path" 0 $?

# A cardinality violation that is digest-consistent (log rewritten AND the
# summary digest recomputed) must still fail the structural replay.
CARD_IN="$SCRATCH/card-in"; mkdir -p "$CARD_IN"
cp "$OUT/summary.json" "$OUT/runner-log.jsonl" "$CARD_IN/"
python3 - "$CARD_IN" <<'PYEOF'
import hashlib, json, os, sys
d = sys.argv[1]
log_path = os.path.join(d, "runner-log.jsonl")
lines = open(log_path).read().splitlines()
forged = json.loads(lines[0])
forged["seq"] = 999999
lines.insert(5, json.dumps(forged, sort_keys=True))
open(log_path, "w").write("\n".join(lines) + "\n")
s_path = os.path.join(d, "summary.json")
s = json.load(open(s_path))
s["log_sha256"] = hashlib.sha256(open(log_path, "rb").read()).hexdigest()
json.dump(s, open(s_path, "w"), indent=2, sort_keys=True)
PYEOF
run_manifest "$QUOTED_M" --replay "$CARD_IN/summary.json" --replay-input-root "$CARD_IN" --replay-output-root "$SCRATCH/card-replay" >/dev/null 2>&1
check "digest-consistent cardinality violation still fails replay as class 17" 17 $?

# --- frozen native observation journal ------------------------------------
TYPED="$SCRATCH/typed.toml"
{ printf '%s\n' "$CASE_HEADER" 'phase = "typed"' 'obs_event_identity_version = 9'
  good_case typed-case 'entry_command = ["true"]' 'expected = "authority"'
} > "$TYPED"
run_manifest "$TYPED" --list >/dev/null 2>&1
check "unsupported native identity revision refuses" 17 $?
{ printf '%s\n' "$CASE_HEADER" 'phase = "typed"' 'obs_event_identity_version = 10'
  good_case typed-case 'entry_command = ["printf", "native-child-only"]' \
    'checker_command = ["true"]' 'expected = "authority"' \
    'seed_overridable = true' 'determinism_class = "repo-deterministic"'
  good_case typed-fail 'entry_command = ["false"]' 'expected = "authority"'
  good_case typed-terminated 'entry_command = ["sleep", "30"]' 'expected = "authority"'
  good_case typed-killed 'entry_command = ["bash", "-c", "trap \"\" TERM; exec sleep 30"]' \
    'expected = "authority"'
} > "$TYPED"
FS_OBS_JOURNAL_BIN="$SCRATCH/no-native-bridge" run_manifest "$TYPED" --check >/dev/null 2>&1
check "missing native bridge refuses before production" 18 $?
FS_OBS_JOURNAL_BIN="/usr/bin/true" run_manifest "$TYPED" --check >/dev/null 2>&1
check "native bridge contract mismatch refuses before production" 17 $?

run_manifest "$M" --replay "$REPLAY_IN/summary.json" --replay-input-root "$REPLAY_IN" \
  --replay-output-root "$SCRATCH/legacy-as-native" --require-typed-obs >/dev/null 2>&1
check "legacy receipts cannot satisfy a required native evidence check" 17 $?

if [ -n "${FS_OBS_JOURNAL_BIN:-}" ]; then
  TYPED_OUT="$SCRATCH/typed-run"
  run_manifest "$TYPED" --case typed-case --seed 18446744073709551615 \
    --determinism-repeat --output-dir "$TYPED_OUT"
  check "typed case, repeat, and checker succeed" 0 $?
  python3 - "$TYPED" "$TYPED_OUT" <<'PYEOF'
from pathlib import Path
import hashlib, json, sys
manifest, result = map(Path, sys.argv[1:])
summary = json.loads((result / "summary.json").read_bytes())
metadata = summary["observability"]
wire = (result / metadata["file"]).read_bytes()
events = [json.loads(line) for line in wire.splitlines()]
assert metadata["event_identity_version"] == 10
assert metadata["sha256"] == hashlib.sha256(wire).hexdigest()
assert [e["kind"] for e in events] == ["artifact_lifecycle", *["lifecycle_transition"] * 3, "conformance_case"]
assert events[0]["payload"]["artifact"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
assert all(e["v"] == 1 and "wall_ns" not in e for e in events)
assert events[-1]["payload"]["seed"] == 18446744073709551615 and events[-1]["payload"]["pass"]
assert b"native-child-only" not in wire
PYEOF
  check "native events bind admitted manifest and seed, finalizations, and case verdict" 0 $?
  mv "$TYPED" "$SCRATCH/typed-held.toml"
  run_manifest "$TYPED" --replay "$TYPED_OUT/summary.json" --replay-input-root "$TYPED_OUT" \
    --replay-output-root "$SCRATCH/typed-replay" --require-typed-obs
  check "native replay agrees without reading the live manifest" 0 $?
  mv "$SCRATCH/typed-held.toml" "$TYPED"

  TYPED_BAD="$SCRATCH/typed-failed"
  run_manifest "$TYPED" --case typed-fail --output-dir "$TYPED_BAD"
  check "failed case keeps its production exit class under native observation" 12 $?
  python3 - "$TYPED_BAD/observations.events.jsonl" <<'PYEOF'
import json, sys
event = json.loads(open(sys.argv[1]).read().splitlines()[-1])
assert event["severity"] == "error" and not event["payload"]["pass"]
assert event["payload"]["detail"] == "failed/production-exit-1"
PYEOF
  check "typed failure includes a lint-valid cause" 0 $?

  for DRAIN in terminated killed; do
    CANCEL_OUT="$SCRATCH/typed-$DRAIN"
    run_manifest "$TYPED" --case "typed-$DRAIN" --cancel-after 1 --output-dir "$CANCEL_OUT"
    check "successful $DRAIN drain preserves the typed cancellation exit class" 15 $?
    python3 - "$CANCEL_OUT/observations.events.jsonl" "$DRAIN" <<'PYEOF'
import json, sys
with open(sys.argv[1]) as source:
    events = [json.loads(line) for line in source]
drain = sys.argv[2]
if drain == "terminated":
    disposition, cause, severity = "cancelled", "operator-cancellation", "warn"
else:
    disposition, cause, severity = "failed", "cancel-drain-failure", "error"
assert events[-2]["kind"] == "lifecycle_transition"
assert events[-2]["payload"]["transition"] == "finalize"
assert events[-2]["payload"]["detail"] == f"{cause}/{drain}"
assert events[-1]["severity"] == severity and not events[-1]["payload"]["pass"]
assert events[-1]["payload"]["detail"] == f"{disposition}/{cause}"
PYEOF
    check "$DRAIN drain is recorded as finalization and the case stays unpassed" 0 $?
    run_manifest "$TYPED" --replay "$CANCEL_OUT/summary.json" --replay-input-root "$CANCEL_OUT" \
      --replay-output-root "$CANCEL_OUT-replay" --require-typed-obs
    check "$DRAIN drain and cancellation can replay through native events" 0 $?
  done

  mkdir "$SCRATCH/typed-forged"
  cp "$TYPED_OUT/"{summary.json,runner-log.jsonl,observations.events.jsonl} "$SCRATCH/typed-forged/"
  python3 - "$SCRATCH/typed-forged" <<'PYEOF'
from pathlib import Path
import hashlib, json, sys
root = Path(sys.argv[1])
summary_path = root / "summary.json"
summary = json.loads(summary_path.read_bytes())
journal = root / summary["observability"]["file"]
forged = journal.read_bytes().replace(b"passed/authority", b"passed/forged")
journal.write_bytes(forged)
summary["observability"]["sha256"] = hashlib.sha256(forged).hexdigest()
summary_path.write_text(json.dumps(summary))
PYEOF
  run_manifest "$TYPED" --replay "$SCRATCH/typed-forged/summary.json" \
    --replay-input-root "$SCRATCH/typed-forged" --replay-output-root "$SCRATCH/typed-forged-out" \
    --require-typed-obs >/dev/null 2>&1
  check "replay refuses native event changes even with the journal digest recomputed" 17 $?
  test ! -e "$SCRATCH/typed-forged-out"
  check "native replay refusal does not reserve output" 0 $?
fi

echo "selftest: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] || exit 1
