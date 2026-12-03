#!/usr/bin/env bash
# Native double-reed renders of the modern Conservatoire Loree-class oboe (authored-v1): Db4, F4, G5, Ab5, Eb6.
#   BIN=<music_render> OUT=<output dir> data/instruments/descriptions/oboe/render.sh
# Lowers oboe/description-conservatoire-v1.tsv via lower_reed_performance.py (staple_recovery, contraction,
# per-note Ob2 ff blowing pressures, and Eb6 altissimo embouchure all live in description-conservatoire-v1.tsv).
set -euo pipefail

BIN=${BIN:?set BIN to music_render}
PACKS=${PACKS:-/data/tmp/wa-inst/packs}
OUT=${OUT:-/tmp/frankensim-oboe-renders}
NOTES_CSV=${NOTES_CSV:-"db4,d4,f4,bb4,d5,g5,ab5,eb6"}
DESC=data/instruments/descriptions/oboe/description-conservatoire-v1.tsv
LOWER=data/instruments/descriptions/lower_reed_performance.py

GAS=()
if [ -d "$PACKS" ]; then
  for sp in N2 O2 Ar CO2 H2O; do
    GAS+=(--gas-component "$PACKS/$sp.species.pack" "$PACKS/$sp.nasa9.pack" "$PACKS/$sp.transport.pack")
  done
  GAS+=(--gas-water H2O --gas-phase frozen)
fi

mkdir -p "$OUT"
python3 -I "$LOWER" "$DESC" "$OUT" "$NOTES_CSV"
while IFS=$'\t' read -r _ _ _ _ _ p_pa _ _ _ fname; do
  perf="$OUT/$fname"
  wav="${perf%.performance}.wav"
  "$BIN" wind "$perf" "$wav" ${GAS[@]+"${GAS[@]}"} </dev/null > "${perf%.performance}.log" 2>&1
  echo "rendered $(basename "$perf") (P=${p_pa} Pa) -> $wav"
done < <(tail -n +2 "$OUT/index.tsv")
