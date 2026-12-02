#!/usr/bin/env bash
# Native double-reed renders of the modern Conservatoire Loree-class oboe (authored-v1): Db4, F4, G5, Ab5, Eb6.
#   BIN=<music_render> OUT=<output dir> data/instruments/descriptions/oboe/render.sh
# Lowers oboe/description-conservatoire-v1.tsv via lower_reed_performance.py, injects staple_recovery 0.8 4.0e-6
# and published Fuks & Sundberg (1996) Table A6 Ob2 ff per-note blowing pressures in canonical e-notation.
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
while IFS= read -r fname; do
  perf="$OUT/$fname"
  note="$(basename "$perf" .performance | awk -F. '{print $NF}')"
  case "$note" in
    Db4) p_pa="5.908e3" ;;
    D4)  p_pa="6.178e3" ;;
    F4)  p_pa="6.865e3" ;;
    Bb4) p_pa="7.551e3" ;;
    D5)  p_pa="8.041e3" ;;
    G5)  p_pa="1.0689e4" ;;
    Ab5) p_pa="1.0983e4" ;;
    Eb6) p_pa="1.14e4" ;;
    *)   p_pa="6.865e3" ;;
  esac
  python3 -I - "$perf" "$p_pa" "$note" <<'PY'
import sys
from pathlib import Path
path, p_pa, note = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = path.read_text(encoding="utf-8")
if "\nstaple_recovery " not in text:
    extra = "\nstaple_recovery 0.8 4.0e-6\n" if note == "Eb6" else "\nstaple_recovery 0.8 4.0e-6\ncontraction 0.611\n"
    text = text.replace("\nbaffled_outlet ", f"{extra}baffled_outlet ", 1)
if note == "Eb6":
    # Pinched altissimo embouchure (lip-damped higher reed stiffness/resonance for 3rd register Eb6)
    text = text.replace(
        "reed 0.00036 0.0056 14894 9.61e-6 2297 0.145",
        "reed 0.00024 0.0056 16800 7.20e-6 2950 0.16",
    )
text = text.replace("\tpressure-pa\t6.865e3\n", f"\tpressure-pa\t{p_pa}\n")
path.write_text(text, encoding="utf-8", newline="\n")
PY
  wav="${perf%.performance}.wav"
  "$BIN" wind "$perf" "$wav" ${GAS[@]+"${GAS[@]}"} </dev/null > "${perf%.performance}.log" 2>&1
  echo "rendered $(basename "$perf") (P=${p_pa} Pa) -> $wav"
done < <(tail -n +2 "$OUT/index.tsv" | awk -F'\t' '{print $NF}')
