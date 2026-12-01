#!/usr/bin/env bash
# Native double-reed renders of the modern Conservatoire Loree-class oboe (authored-v1): Db4, F4, G5, Ab5, Eb6.
#   BIN=<music_render> OUT=<output dir> data/instruments/descriptions/oboe/render.sh
# Lowers oboe/description-conservatoire-v1.tsv via lower_reed_performance.py, injects staple_recovery 0.8 4.0e-6
# and published Fuks & Sundberg (1996) Table A6 Ob2 ff per-note blowing pressures in canonical e-notation.
set -euo pipefail

BIN=${BIN:?set BIN to music_render}
OUT=${OUT:-/tmp/frankensim-oboe-renders}
NOTES_CSV=${NOTES_CSV:-"db4,f4,g5,ab5,eb6"}
DESC=data/instruments/descriptions/oboe/description-conservatoire-v1.tsv
LOWER=data/instruments/descriptions/lower_reed_performance.py

mkdir -p "$OUT"
python3 -I "$LOWER" "$DESC" "$OUT" "$NOTES_CSV"
for perf in "$OUT"/Oboe.*.performance; do
  note="$(basename "$perf" .performance | awk -F. '{print $NF}')"
  case "$note" in
    Db4) p_pa="5.908e3" ;;
    F4)  p_pa="6.865e3" ;;
    G5)  p_pa="1.0689e4" ;;
    Ab5) p_pa="1.0983e4" ;;
    Eb6) p_pa="1.14e4" ;;
    *)   p_pa="6.865e3" ;;
  esac
  python3 -I - "$perf" "$p_pa" <<'PY'
import sys
from pathlib import Path
path, p_pa = Path(sys.argv[1]), sys.argv[2]
text = path.read_text(encoding="utf-8")
if "\nstaple_recovery " not in text:
    text = text.replace("\nbaffled_outlet ", "\nstaple_recovery 0.8 4.0e-6\nbaffled_outlet ", 1)
text = text.replace("\tpressure-pa\t6.865e3\n", f"\tpressure-pa\t{p_pa}\n")
path.write_text(text, encoding="utf-8", newline="\n")
PY
  wav="${perf%.performance}.wav"
  "$BIN" wind "$perf" "$wav" > "${perf%.performance}.log" 2>&1
  echo "rendered $(basename "$perf") (P=${p_pa} Pa) -> $wav"
done
