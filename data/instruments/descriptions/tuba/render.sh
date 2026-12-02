#!/usr/bin/env bash
# Native lip-valve renders of the Mirafone 186 CC tuba description (authored-v1), including C2!
#   BIN=<music_render> PACKS=<gas-packs dir> OUT=<output dir> data/instruments/descriptions/tuba/render.sh
set -euo pipefail

BIN=${BIN:?set BIN to music_render}
PACKS=${PACKS:?set PACKS to directory containing N2, O2, Ar, CO2, H2O gas packs}
OUT=${OUT:-/tmp/frankensim-tuba-renders}
DIR=data/instruments/descriptions/tuba
RATE=${RATE:-12000}
HOLD_SECONDS=${HOLD_SECONDS:-3}
NOTES=${NOTES:-"C2 G2 Bb2 B2 C3 G3"}

mkdir -p "$OUT"

GAS=()
for sp in N2 O2 Ar CO2 H2O; do
  GAS+=(--gas-component "$PACKS/$sp.species.pack" "$PACKS/$sp.nasa9.pack" "$PACKS/$sp.transport.pack")
done
GAS+=(--gas-water H2O --gas-phase frozen)

compose() {
  local file=$1 head=$2 pre_stress=$3 attack_pa=$4 sustain_pa=$5 lip_q=$6 atk_rise=$7 atk_hold=$8
  {
    printf 'frankensim-lip-performance-v1\naudio %d %d\n' "$RATE" $((RATE * HOLD_SECONDS))
    cat "$DIR/$head"
    if [ "$lip_q" != "-" ]; then printf 'lip_area_exponent %s\n' "$lip_q"; fi
    printf 'schedule\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t700\ntracks\t2\n'
    printf 'track\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t2\n'
    printf 'event\t0e0\t%s\tpressure-pa\t%s\n' "$atk_rise" "$attack_pa"
    printf 'event\t%s\t1.2e-1\tpressure-pa\t%s\n' "$atk_hold" "$sustain_pa"
    printf 'track\tlip\tpre-stress\ninitial\tmultiplier\t%s\nevents\t0\n' "$pre_stress"
  } > "$file"
}

for note in $NOTES; do
  case "$note" in
    C2)  head=tuba-cc-open.head; ps=7.2e-1; atk=8.5e3; sus=5.2e3; q=-; rise=4e-2; hold=2e-1 ;;
    G2)  head=tuba-cc-open.head; ps=9.6e-1; atk=1.4e4; sus=7.5e3; q=-; rise=2e-2; hold=1e-1 ;;
    Bb2) head=tuba-cc-v1.head;   ps=1.17e0; atk=1.5e4; sus=8e3;   q=-; rise=2e-2; hold=1e-1 ;;
    B2)  head=tuba-cc-v2.head;   ps=1.26e0; atk=1.1e4; sus=8.2e3; q=-; rise=4e-2; hold=2e-1 ;;
    C3)  head=tuba-cc-open.head; ps=1.3e0;  atk=1.5e4; sus=7.5e3; q=-; rise=2e-2; hold=1e-1 ;;
    G3)  head=tuba-cc-open.head; ps=2.05e0; atk=1.6e4; sus=8.8e3; q=-; rise=2e-2; hold=1e-1 ;;
    *) echo "Unknown note $note" >&2; exit 1 ;;
  esac
  perf="$OUT/Tuba.mf.$note.performance"
  wav="$OUT/Tuba.mf.$note.wav"
  compose "$perf" "$head" "$ps" "$atk" "$sus" "$q" "$rise" "$hold"
  "$BIN" lip "$perf" "$wav" "${GAS[@]}" > "$OUT/Tuba.mf.$note.log" 2>&1
  echo "rendered $note -> $wav"
done
