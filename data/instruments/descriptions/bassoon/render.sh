#!/usr/bin/env bash
# Native double-reed renders of the modern German-system Heckel bassoon (authored-v1): D2 (mf!), C3, Bb3, C5.
#   BIN=<music_render> OUT=<output dir> data/instruments/descriptions/bassoon/render.sh
# Lowers bassoon/description.tsv via lower_reed_performance.py (staple_recovery, line_ladder, and per-note
# Fuks & Sundberg 1996 Table A7 Bn1 mf blowing pressures all live in description.tsv).
set -euo pipefail

BIN=${BIN:?set BIN to music_render}
PACKS=${PACKS:-/data/tmp/wa-inst/packs}
OUT=${OUT:-/tmp/frankensim-bassoon-renders}
NOTES_CSV=${NOTES_CSV:-"d2,f2,g2,a2,bb2,c3,d3,e3,f3,bb3"}
DESC=data/instruments/descriptions/bassoon/description.tsv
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
