#!/usr/bin/env bash
# Bass open-string arco notes: 3.0 s, 48 kHz, mono, one WAV per string, bowed at constant
# speed and force with a constant-acceleration onset (inputs and sources in sources.tsv,
# citations.tsv; what is missing in unknowns.tsv). A labelled diagnostic baseline: one-string
# point bow with a one-way one-oscillator body, not the instrument.
# PCM full scale 0.1 Pa is chosen only to use the 16-bit range (probe peaks were 1e-3 to 5e-2 Pa).
# usage: render.sh MUSIC_RENDER_BIN OUT_DIR
# Matching UIowa MIS reference (the first note of each file is the open string):
#   E1  Bass.arco.mf.sulE.E1B1
#   A1  Bass.arco.mf.sulA.A1B1
#   D2  Bass.arco.mf.sulD.D2B2
#   G2  Bass.arco.mf.sulG.G2B2
set -euo pipefail
bin="${1:?usage: render.sh MUSIC_RENDER_BIN OUT_DIR}"
out="${2:?usage: render.sh MUSIC_RENDER_BIN OUT_DIR}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../../../.." && pwd -P)"
desc="$here/description.tsv"
desc_tool="$repo/apps/instrument-lab/tools/string_instrument_description.py"
mkdir -p "$out" "$out/_lowered"
python3 "$desc_tool" "$desc" --lower "$out/_lowered" >/dev/null
full_scale_pa="$(python3 "$desc_tool" "$desc" --meta full_scale_pa)"
block_frames="$(python3 "$desc_tool" "$desc" --meta block_frames)"
prefix="$(python3 "$desc_tool" "$desc" --meta output_prefix)"
if [ -n "${NOTES:-}" ]; then
    read -r -a notes <<< "$NOTES"
else
    notes=()
    while IFS= read -r note; do
        [ -n "$note" ] && notes+=("$note")
    done < <(python3 "$desc_tool" "$desc" --list-notes)
fi
for note in "${notes[@]}"; do
    "$bin" ensemble "$out/$prefix-$note.wav" \
        --bow "$out/_lowered/arco-open-$note.performance" --full-scale-pa "$full_scale_pa" --block "$block_frames"
done
