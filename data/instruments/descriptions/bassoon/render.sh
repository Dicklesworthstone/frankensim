#!/usr/bin/env bash
# Native double-reed renders of the modern German-system Heckel bassoon (authored-v1): D2 (mf!), C3, Bb3, C5.
#   BIN=<music_render> OUT=<output dir> data/instruments/descriptions/bassoon/render.sh
# Lowers bassoon/description.tsv via lower_reed_performance.py, injects staple_recovery 0.75 2.8e-5 and
# published Fuks & Sundberg (1996) Table A7 Bn1 mf per-note blowing pressures in canonical e-notation.
set -euo pipefail

BIN=${BIN:?set BIN to music_render}
OUT=${OUT:-/tmp/frankensim-bassoon-renders}
NOTES_CSV=${NOTES_CSV:-"d2,c3,bb3,c5"}
DESC=data/instruments/descriptions/bassoon/description.tsv
LOWER=data/instruments/descriptions/lower_reed_performance.py

mkdir -p "$OUT"
python3 -I "$LOWER" "$DESC" "$OUT" "$NOTES_CSV"
for perf in "$OUT"/Bassoon.*.performance; do
  note="$(basename "$perf" .performance | awk -F. '{print $NF}')"
  case "$note" in
    D2)  p_pa="1.961e3" ;;
    C3)  p_pa="2.2e3" ;;
    Bb3) p_pa="2.6e3" ;;
    C5)  p_pa="3.8e3" ;;
    *)   p_pa="1.961e3" ;;
  esac
  python3 -I - "$perf" "$p_pa" <<'PY'
import sys
from pathlib import Path
path, p_pa = Path(sys.argv[1]), sys.argv[2]
text = path.read_text(encoding="utf-8")
if "\nstaple_recovery " not in text:
    text = text.replace("\nbaffled_outlet ", "\nstaple_recovery 0.75 2.8e-5\nbaffled_outlet ", 1)
text = text.replace("\tpressure-pa\t1.961e3\n", f"\tpressure-pa\t{p_pa}\n")
path.write_text(text, encoding="utf-8", newline="\n")
PY
  wav="${perf%.performance}.wav"
  "$BIN" wind "$perf" "$wav" > "${perf%.performance}.log" 2>&1
  echo "rendered $(basename "$perf") (P=${p_pa} Pa) -> $wav"
done
