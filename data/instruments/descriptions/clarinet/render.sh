#!/usr/bin/env bash
# Native renders of the committed Buffet-Prestige/Taillard reed performances (pexfp.228).
# Run on trj against a pushed SHA whose release music_render exists:
#   SHA12=<sha12> PACKS=<gas-packs-dir> data/instruments/descriptions/clarinet/render.sh
# Each note is mf at 48 kHz mono, 2.5 s, observed at the physical baffled_outlet receiver.
# References (grading only, never an input): UIowa MIS BbClar.mf.D3B3 / C4B4 / C5B5 / C6A6 aiff, concert pitch.
set -euo pipefail

SHA12=${SHA12:?set SHA12 to the pushed sha12 that was built}
BIN=${BIN:-/data/tmp/wa-inst/bin/$SHA12/music_render}
SNAP=${SNAP:-/data/tmp/wa-inst/snap/$SHA12/frankensim}
PACKS=${PACKS:-/data/tmp/wa-inst/packs}
OUT=${OUT:-/data/tmp/wa-inst/renders/clarinet/$SHA12}
NOTES=${NOTES:-"D3 G3 Bb3 D4 G4 D5 Bb5 F6"}
PERF=data/instruments/descriptions/clarinet/performances

GAS=()
if [ -d "$PACKS" ]; then
  for sp in N2 O2 Ar CO2 H2O; do
    GAS+=(--gas-component "$PACKS/$sp.species.pack" "$PACKS/$sp.nasa9.pack" "$PACKS/$sp.transport.pack")
  done
  GAS+=(--gas-water H2O --gas-phase frozen)
fi

MAX_JOBS=${MAX_JOBS:-6}
mkdir -p "$OUT"
cd "$SNAP"
for note in $NOTES; do
  if [ "$note" = "F6" ]; then
    card="data/instruments/descriptions/clarinet/BbClar.mf.F6.altissimo-tract.performance"
  else
    card="$PERF/BbClar.mf.$note.performance"
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n || true; done
  nohup nice -n 10 "$BIN" wind "$card" "$OUT/BbClar.mf.$note.wav" ${GAS[@]+"${GAS[@]}"} \
    >"$OUT/BbClar.mf.$note.log" 2>&1 &
done
wait
ls -l "$OUT"/*.wav
