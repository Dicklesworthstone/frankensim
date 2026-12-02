#!/usr/bin/env bash
# Native material_strings renders of the Seagull S6 Cedar Original (2008) steel-string dreadnought.
# usage: render.sh MATERIAL_STRINGS_BIN XTASK_BIN NEW_OUT_DIR [launcher options]
set -euo pipefail
bin="${1:?usage: render.sh MATERIAL_STRINGS_BIN XTASK_BIN NEW_OUT_DIR [launcher options]}"
xtask="${2:?usage: render.sh MATERIAL_STRINGS_BIN XTASK_BIN NEW_OUT_DIR [launcher options]}"
out="${3:?usage: render.sh MATERIAL_STRINGS_BIN XTASK_BIN NEW_OUT_DIR [launcher options]}"
shift 3
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../../../.." && pwd -P)"
materials="$repo/crates/fs-couple/examples/material_strings"
geometry="$repo/data/instruments/geometry/guitar-steel-seagull-2008"
mkdir -p "$out" "$out/packs"
cp "$here/ej16-strings.tsv" "$here/ej16-strings-manifest.tsv" "$out/packs/"
(cd "$repo" && "$xtask" matdb-pack --manifest "$out/packs/ej16-strings-manifest.tsv" --out "$out/packs/ej16-strings.fsmatpk")
(cd "$repo" && "$xtask" matdb-pack --manifest "$repo/data/matdb/seed-v1/guitar-cherry-wild-3ply-fpl-gtr282-shell/manifest.tsv" --out "$out/packs/guitar-cherry-wild-3ply-fpl-gtr282-shell.fsmatpk")
for note in ${NOTES:-E2 A2 D3 G3 B3 E4}; do
    slug="$(echo "$note" | tr A-Z a-z)"
    if [ "$slug" = "strum-open" ] || [ "$slug" = "arpeggio-open" ]; then
        asm="$here/seagull-s6-six-string.assembly"
        obs="3D dreadnought coupled 6-string shell-volume and cavity pressure at 1.524 m; compact receiver"
    else
        asm="$here/seagull-s6-$slug.assembly"
        obs="3D dreadnought shell-volume and cavity pressure at 1.524 m; compact receiver"
    fi
    python3 "$repo/apps/instrument-lab/tools/render_material_strings.py" \
        --renderer "$bin" --out "$out/$note" \
        --performance "$here/seagull-s6-$slug.material-strings" \
        --pack-root "$materials/packs" \
        --pack "ej16-strings.fsmatpk=$out/packs/ej16-strings.fsmatpk" \
        --pack "guitar-cherry-wild-3ply-fpl-gtr282-shell.fsmatpk=$out/packs/guitar-cherry-wild-3ply-fpl-gtr282-shell.fsmatpk" \
        --shell-table "$geometry/shell-assembly-dreadnought.tsv" \
        --assembly-options "$asm" \
        --family guitar-steel --note "$note" \
        --observer "$obs" \
        --recipe data/instruments/descriptions/guitar-steel/render.sh "$@"
done
