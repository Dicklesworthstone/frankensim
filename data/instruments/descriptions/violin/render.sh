#!/usr/bin/env bash
# Four material strings coupled to the sourced il Cannone shell assembly and
# enclosed air, using the existing material_strings engine. The old .performance
# cards supply ONLY bow speed/force/articulation and duration; their one-way body,
# EI=0 string and constant modal damping are no longer the rendering route.
# The body is the 6 mm rung (cannone-h6.assembly, shell-assembly-h6.tsv) with all
# 134 modes of its 15 Hz-5 kHz window (cannone-dominant-g3-h6.material-strings).
# ASSEMBLY_OPTIONS, SHELL_TABLE and MATERIAL_STRINGS_PERFORMANCE select another
# rung or card; README.md gives the 8 mm commands of the variant experiments.
# usage: render.sh MATERIAL_STRINGS_BIN NEW_OUT_DIR [launcher options]
# See README.md for sources, limitations, material/gas variants and lab export.
set -euo pipefail
bin="${1:?usage: render.sh MATERIAL_STRINGS_BIN NEW_OUT_DIR [launcher options]}"
out="${2:?usage: render.sh MATERIAL_STRINGS_BIN NEW_OUT_DIR [launcher options]}"
shift 2
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../../../.." && pwd -P)"
desc="$here/description.tsv"
desc_tool="$repo/apps/instrument-lab/tools/string_instrument_description.py"
overrides=()
[ -n "${MATERIAL_STRINGS_PERFORMANCE:-}" ] && overrides+=(--performance "$MATERIAL_STRINGS_PERFORMANCE")
[ -n "${SHELL_TABLE:-}" ] && overrides+=(--shell-table "$SHELL_TABLE")
[ -n "${ASSEMBLY_OPTIONS:-}" ] && overrides+=(--assembly-options "$ASSEMBLY_OPTIONS")
if [ -n "${NOTES:-}" ]; then
    read -r -a notes <<< "$NOTES"
else
    notes=()
    while IFS= read -r note; do
        [ -n "$note" ] && notes+=("$note")
    done < <(python3 "$desc_tool" "$desc" --list-notes)
fi
for note in "${notes[@]}"; do
    python3 "$repo/apps/instrument-lab/tools/render_material_strings.py" \
        --renderer "$bin" --out "$out/$note" \
        --instrument "$desc" --note "$note" \
        "${overrides[@]}" "$@"
done
