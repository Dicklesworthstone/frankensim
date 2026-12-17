#!/usr/bin/env bash
# Cello open-string arco notes: 3.0 s, 48 kHz, mono, one WAV per string, bowed at constant
# speed and force with a constant-acceleration onset (inputs and sources in sources.tsv,
# citations.tsv; what is missing in unknowns.tsv). A labelled diagnostic baseline: one-string
# point bow with a one-way one-oscillator body, not the instrument.
# PCM full scale 0.04 Pa is chosen only to use the 16-bit range (probe peaks were 1e-3 to 5e-2 Pa).
# usage: render.sh MUSIC_RENDER_BIN OUT_DIR [BOW_CHANGE_SECONDS]
# With a change time, also render a continuous reversal and its rest control.
# Example: NOTES=A3 bash render.sh MUSIC_RENDER_BIN OUT_DIR 1.25
# Reuse completed pairs without running the solver (b3sum, NumPy, Pillow required)
#   bash render.sh --phrases OUT_DIR 1.25 NEW_PHRASES_DIR
# Matching UIowa MIS reference (the first note of each file is the open string):
#   C2  Cello.arco.mf.sulC.C2Ab2
#   G2  Cello.arco.mf.sulG.G2Bb2
#   D3  Cello.arco.mf.sulD.D3B3
#   A3  Cello.arco.mf.sulA.A3B3
set -euo pipefail
bin="${1:?usage: render.sh MUSIC_RENDER_BIN OUT_DIR}"
out="${2:?usage: render.sh MUSIC_RENDER_BIN OUT_DIR}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../../../.." && pwd -P)"
desc="$here/description.tsv"
desc_tool="$repo/apps/instrument-lab/tools/string_instrument_description.py"
if [[ "$bin" == --phrases ]]; then
    change="${3:?expected the original change time}"
    phrases="${4:?expected a new phrase directory}"
    tools="$repo/apps/instrument-explorer/tools/phrases"
    plan="$(python3 "$desc_tool" "$desc" --bow-phrases "$out" --bow-change-s "$change")"
    mkdir "$phrases"
    printf '%s\n' "$plan" > "$phrases/plan.json"
    python3 "$tools/phrasekit.py" "$out" "$phrases/plan.json" "$phrases/extra.json" "$phrases"
    python3 "$tools/analyze.py" "$phrases"
    exit
fi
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
    if [[ -n "${3:-}" ]]; then
        for history in reversal rest; do
            card="$out/_lowered/arco-open-$note-$history.performance"
            args=(--note "$note" --bow-change-s "$3")
            if [[ "$history" == rest ]]; then args+=(--rest-first); fi
            python3 "$desc_tool" "$desc" "${args[@]}" > "$card"
            "$bin" ensemble "$out/$prefix-$note-$history.wav" \
                --bow "$card" --full-scale-pa "$full_scale_pa" --block "$block_frames"
        done
    fi
done
