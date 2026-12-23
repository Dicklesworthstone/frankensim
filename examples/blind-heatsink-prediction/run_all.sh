#!/bin/bash
# Runs the blind heat-sink prediction (frankensim-rc-1109-root-3gc12.29.10) end to end with one frankensim binary.
#
#   bash examples/blind-heatsink-prediction/run_all.sh FRANKENSIM CASE...
#   cargo run --release -p fs-cli --bin frankensim \
#     --config 'target.x86_64-unknown-linux-gnu.runner=["bash","examples/blind-heatsink-prediction/run_all.sh"]' -- CASE...
#
# The second form (x86-64 Linux) makes cargo hand this script the binary it has just built, so a remote build machine
# runs the prediction with the binary of the commit it built. CASE is <rf7|pf7>-<variant>, the variants being those
# of gen_fsim.py (nominal, ladder, flow-low, flow-high, share-low, share-high).
#
# Works in a new temporary folder and never writes beside itself. Steps: regenerate both STLs (prints their sha256),
# compile the AlSi12 card folder, read the card hash and state, read each STL's import hash from the refusal that a
# placeholder hash draws, write the project files with gen_fsim.py, then validate, import and run each CASE.
# Every step prints its output between "=== <case> <step> begin/end" lines with its exit code and seconds; each run
# is followed by its report.json and the heated face's temperatures (field_stats.py). Limits: each step has its own time limit, runs on at most 8 cores (taskset, where
# present) and is stopped above 14 GiB resident; when cargo started this script, no step may end later than 55 min
# after cargo started, build included, and later cases are skipped.
set -u
BIN=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/blind-heatsink.XXXXXX") || exit 1
cd "$W" || exit 1
AGE=$(ps -o etimes= -p "$PPID" 2>/dev/null | tr -d ' ')
case $AGE in '' | *[!0-9]*) AGE=0 ;; esac
END=$(( $(date +%s) + 3300 - AGE ))
PIN=
if command -v taskset > /dev/null 2>&1; then
  n=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1); [ "$n" -gt 8 ] && n=8
  PIN="taskset -c 0-$((n - 1))"
fi
echo "=== workdir $W"
echo "=== binary $BIN: $("$BIN" --version 2>&1 | head -1)"
echo "=== host $(uname -sm), $(getconf _NPROCESSORS_ONLN 2>/dev/null) cores; parent age ${AGE} s; pin '${PIN}'"

step() {  # step CASE NAME LIMIT COMMAND...
  local case=$1 name=$2 limit=$3; shift 3
  local left=$(( END - $(date +%s) )) t0=$SECONDS pid rc rss why
  [ "$left" -lt "$limit" ] && limit=$left
  if [ "$limit" -le 30 ]; then echo "=== $case $name skipped: the hour is nearly up"; return 124; fi
  echo "=== $case $name begin (limit ${limit} s)"
  $PIN "$@" > "$W/$case.$name.out" 2> "$W/$case.$name.err" &
  pid=$!
  while kill -0 "$pid" 2> /dev/null; do
    sleep 1
    rss=$(ps -o rss= -p "$pid" 2> /dev/null | tr -d ' ')
    why=
    [ $((SECONDS - t0)) -gt "$limit" ] && why="time limit"
    [ -n "$rss" ] && [ "$rss" -gt 14680064 ] && why="memory limit (rss ${rss} KiB)"
    [ -z "$why" ] && continue
    echo "=== $case $name stopped: $why"
    kill -TERM "$pid" 2> /dev/null; sleep 5; kill -KILL "$pid" 2> /dev/null
    break
  done
  wait "$pid"; rc=$?
  cat "$W/$case.$name.out"; echo "--- stderr"; tail -c 6000 "$W/$case.$name.err"
  echo "=== $case $name end rc=$rc seconds=$((SECONDS - t0))"
  return $rc
}

python3 -I "$HERE/make_heatsinks.py" "$W/geom" || { echo "=== geometry failed"; exit 1; }
sha256sum "$W/geom/rf7.stl" "$W/geom/pf7.stl" 2> /dev/null || shasum -a 256 "$W/geom/rf7.stl" "$W/geom/pf7.stl"
cat "$W/geom/geometry.json"; echo

step setup compile 300 "$BIN" --json material compile "$HERE/alsi12-cast" "$W/alsi12-cast.fsmcdpk" || exit 1
CARD=$(sed -n 's/.*"card":"\([0-9a-f]*\)".*/\1/p' "$W/setup.compile.out" | head -1)
STATE=$(sed -n 's/.*"state":"\([^"]*\)".*/\1/p' "$W/setup.compile.out" | head -1)
echo "=== card $CARD state $STATE"
[ -n "$CARD" ] && [ -n "$STATE" ] || { echo "=== no card hash or state"; exit 1; }

python3 -I "$HERE/gen_fsim.py" "$W/probe" "$CARD" "$STATE" 0000000000000000 0000000000000000 > /dev/null || exit 1
for g in rf7 pf7; do
  step "probe-$g" import 600 "$BIN" --json import "$W/probe/$g-nominal.fsim" "$W/geom/$g.stl" "$W/probe-$g.db" --unit m --max-hole-edges 0
  h=$(cat "$W/probe-$g.import.out" "$W/probe-$g.import.err" | sed -n 's/.*raw source hashes to \([0-9a-f]\{16\}\).*/\1/p' | head -1)
  echo "=== source-hash $g $h"
  [ -n "$h" ] || { echo "=== no source hash for $g"; exit 1; }
  case $g in rf7) HASH_rf7=$h ;; pf7) HASH_pf7=$h ;; esac
done
python3 -I "$HERE/gen_fsim.py" "$W/fsim" "$CARD" "$STATE" "$HASH_rf7" "$HASH_pf7" > /dev/null || exit 1
sha256sum "$W"/fsim/*.fsim 2> /dev/null || shasum -a 256 "$W"/fsim/*.fsim

for case in "$@"; do
  g=${case%%-*}
  if ! mkdir -p "$W/runs/$case" || ! cd "$W/runs/$case"; then continue; fi
  limit=900; [ "${case#*-}" = ladder ] && limit=1800
  step "$case" validate 120 "$BIN" --json validate "$W/fsim/$case.fsim" &&
    step "$case" import 600 "$BIN" --json import "$W/fsim/$case.fsim" "$W/geom/$g.stl" "$W/runs/$case/$case.db" --unit m --max-hole-edges 0 &&
    step "$case" run "$limit" "$BIN" --json run "$W/fsim/$case.fsim" "$W/runs/$case/$case.db" --materials "$W/alsi12-cast.fsmcdpk"
  for report in "$W/runs/$case"/*.report.json; do
    [ -e "$report" ] || continue
    echo "=== $case report $(basename "$report") begin"; cat "$report"; echo; echo "=== $case report end"
  done
  for field in "$W/runs/$case"/*.field.vtu; do
    [ -e "$field" ] && echo "=== $case field $(python3 -I "$HERE/field_stats.py" "$field")"
  done
  cd "$W" || exit 1
done
echo "=== all done"
