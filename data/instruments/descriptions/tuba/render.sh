#!/usr/bin/env bash
# Native lip-valve renders of the Mirafone 186 CC tuba description (authored-v1), including C2!
#   BIN=<music_render> PACKS=<gas-packs dir> OUT=<output dir> data/instruments/descriptions/tuba/render.sh
set -euo pipefail

BIN=${BIN:?set BIN to music_render}
PACKS=${PACKS:?set PACKS to directory containing N2, O2, Ar, CO2, H2O gas packs}
OUT=${OUT:-/tmp/frankensim-tuba-renders}
DESC=data/instruments/descriptions/tuba/description.tsv
LOWER=data/instruments/descriptions/lower_lip_performance.py
RATE=${RATE:-12000}
HOLD_SECONDS=${HOLD_SECONDS:-3}
NOTES=${NOTES:-"C2 G2 Bb2 B2 C3 G3"}

mkdir -p "$OUT"

GAS=()
for sp in N2 O2 Ar CO2 H2O; do
  GAS+=(--gas-component "$PACKS/$sp.species.pack" "$PACKS/$sp.nasa9.pack" "$PACKS/$sp.transport.pack")
done
GAS+=(--gas-water H2O --gas-phase frozen)

python3 -I "$LOWER" "$DESC" "$OUT" "$NOTES" --rate "$RATE" --duration "$HOLD_SECONDS"
while IFS=$'\t' read -r note _ _ _ _ _ fname; do
  perf="$OUT/$fname"
  wav="${perf%.performance}.wav"
  log="${perf%.performance}.log"
  "$BIN" lip "$perf" "$wav" "${GAS[@]}" > "$log" 2>&1
  echo "rendered $note -> $wav"
done < <(tail -n +2 "$OUT/index.tsv")
