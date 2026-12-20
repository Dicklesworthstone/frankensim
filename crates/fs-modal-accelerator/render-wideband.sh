#!/bin/sh
# Render an opt-in 8 kHz Model D candidate through the physical stereo observer.
# From a release build:
#   sh render-wideband.sh --performance score.csv --duration 8.28 --render wide.wav
# Any ordinary performance, MIDI, pedal or note controls are forwarded unchanged.
# Set PIANO_RENDERER to a built fs-modal-accelerator (or native grand_piano) binary.
set -eu

exec "${PIANO_RENDERER:-fs-modal-accelerator}" \
    --preset steinway-d --wav-format float32 --sample-rate 48000 --substeps 4 \
    --rt0425-string-damping --modes auto \
    --board-band-hz 8000 --board-reduction octave-pod,128,64,16,8000 \
    --acoustic-refinement-levels 2 \
    --microphone 0.2,0.8,1.0 --microphone-right 1.2,0.8,1.0 \
    "$@"
