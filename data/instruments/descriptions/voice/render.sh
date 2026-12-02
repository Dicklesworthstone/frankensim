#!/usr/bin/env bash
# Renders the voice description set with the generic `music_render voice` command.
# Usage (from the repository root): render.sh <path-to-music_render> <output-directory>
# Each file declares 3 s at 48 kHz mono; outputs are physically scaled, never normalized.
# story2008-u-Ds3, -u-C3, -u-C4 and their -wall/-flanagan variants run at the 96 kHz clock; they were refused before the DC-bin
# fix 2e629d5f3 (a defect in the mouth-flow line), which is why the -r1 files (48 kHz clock) exist. Use binary >= da31fbd67ee9.
# The -wall file carries an AUTHORED ESTIMATE wall (see its header). The -flanagan files carry the CITED yielding wall
# (Flanagan et al. via Birkholz, Haesner and Kuerbis, ICASSP 2022); each differs from its rigid twin only by that wall and its
# pitch factor q. C3, C4 and F4 are the notes VocalSet's singers sang (the only notes with a same-note reference).
# F4 exists for /a/ /e/ /o/ rigid and /a/ /o/ with the wall only (no stable F4 was found for the others).
# The -flanagan-r4 files are the same descriptions at a 192 kHz mechanics clock (ratio 4): the 96 kHz clock leaves the fold contact
# under-resolved (with an ideal-open mouth the /a/ C4 non-harmonic floor is converged by 192 kHz). The graded harmonics-to-noise barely
# moves (mean +0.6 dB over nine slots), so the clock is chosen for the converged fold contact, not for the grade. /a/ has none: the
# flanged mouth bound was lifted (ka 20 to 24) and /a/ was measured at 192 kHz, but C3 and C4 do not change (21.50 to 21.52 and
# 26.59 to 26.42 dB) and F4 gains 5 dB with its f0 outside the 3-cent trim, so /a/ stays at 96 kHz (status.json).
set -euo pipefail
BIN=${1:?path to the music_render binary}
OUT=${2:?output directory}
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../../../.." && pwd -P)"
desc="$here/description.tsv"
desc_tool="$repo/apps/instrument-lab/tools/voice_instrument_description.py"
mkdir -p "$OUT" "$OUT/_lowered"
python3 "$desc_tool" "$desc" --lower "$OUT/_lowered" >/dev/null
if [ -n "${CONFIGS:-}" ]; then
  read -r -a configs <<< "$CONFIGS"
else
  configs=()
  while IFS= read -r cfg; do
    [ -n "$cfg" ] && configs+=("$cfg")
  done < <(python3 "$desc_tool" "$desc" --default-configs)
fi
for cfg in "${configs[@]}"; do
  "$BIN" voice "$OUT/_lowered/$cfg.performance" "$OUT/$cfg.wav"
done
