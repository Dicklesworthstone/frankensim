#!/usr/bin/env bash
# Pack frankensim for people who have neither Rust nor this repository.
#
#   scripts/release/pack_cli.sh <commit> <folder with the built programs> <target triple> <output folder> [<catalog>]
#
# The archive holds `frankensim`, `fs-checker`, docs/START_HERE.md, the licence, the examples, and every
# file that the program's help and messages name, under the paths they print. The kitchen assemblies
# use the cards in materials, next to the executable. All files come from <commit>.
# The programs are refused unless they were built from it. Build them with `dsr` first. An existing output
# is never overwritten. <catalog> is a folder that build_catalog.py made from the same commit; it becomes `catalog`.
set -euo pipefail

die() {
    echo "pack_cli: $*" >&2
    exit 1
}

[ $# -eq 4 ] || [ $# -eq 5 ] ||
    die "expected <commit> <folder with the built programs> <target triple> <output folder> [<catalog>]"
programs=$(cd "$2" && pwd)
target=$3
out=$(cd "$4" && pwd)
catalog=${5:+$(cd "$5" && pwd)}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
commit=$(git rev-parse --verify "$1^{commit}")
version=$(git show "$commit:Cargo.toml" | sed -n 's/^version = "\(.*\)"$/\1/p' | head -n 1)
[ -n "$version" ] || die "no version in Cargo.toml at $commit"

for program in frankensim fs-checker; do
    [ -x "$programs/$program" ] || die "$programs/$program is missing"
done
grep -aq "$commit" "$programs/frankensim" || die "$programs/frankensim was not built from $commit"
# A program for another system cannot say here whether its source was clean; its first run there does.
if about=$("$programs/frankensim" --version 2>/dev/null); then
    case $about in
    *" dirty"*) die "$programs/frankensim was built from changed files: $about" ;;
    esac
fi

if [ -n "$catalog" ]; then
    head -n 1 "$catalog/CATALOG.tsv" | grep -q "from $commit\$" || die "$catalog was not built from $commit"
fi

name=frankensim-$version-$target
[ ! -e "$out/$name" ] && [ ! -e "$out/$name.tar.gz" ] || die "$out/$name exists already"
mkdir "$out/$name"

kitchen=crates/fs-cli/tests
# Include the citations for the assembly packs and the three delivery walls.
# The owner's decision of 2026-12-21 covers example data, not an entire catalog
# or a licence for anyone else. Keep the basis from the same commit as the data.
sources=(
    aluminum-pure-thermal-nbs-c447 shell-heat-transfer-oil-s2-2011
    steel-a36-onlinemetals-reference water-liquid-iapws-sr6-08
    atkins-1964-al6061t6-lathe-0p30um-vacuum-interface
    fsri-pe-foam-pipe-unconditioned-2022 fsri-pp-unconditioned-2021 fsri-xps-board-unconditioned-2022
)
manifests=()
for id in "${sources[@]}"; do
    manifests+=("data/matdb/seed-v1/$id/manifest.tsv")
done
git archive "$commit" -- \
    LICENSE \
    vv-scorecard.json \
    data/vv-corpus/ledgered-runs.jsonl \
    examples \
    data/reference-project \
    data/kitchens/appliances \
    'data/kitchens/descriptions/*/*.fsim' \
    data/kitchens/references \
    data/kitchens/scenarios \
    data/kitchens/wave2b/appliances \
    data/kitchens/wave2c/assemblies \
    data/matdb/SOURCES.tsv "${manifests[@]}" \
    assets/kitchens/specs \
    docs/COOLING_CHT_MATERIALS.md \
    docs/ELECTRICAL_CONTACTS.md \
    docs/ELECTROTHERMAL_RADIATION.md \
    docs/MATERIAL_ELECTROTHERMAL.md \
    docs/MATERIAL_ELECTROTHERMAL_FLUID.md \
    docs/MATERIAL_ELECTROTHERMAL_TRANSIENT.md \
    docs/THERMAL_FACE_CONTACTS.md \
    $kitchen/kitchen_capex/quick_service_day.json \
    $kitchen/kitchen_checkup/fryer-240v-elements.readings.json \
    $kitchen/kitchen_checkup/fryer-240v-elements.spec.json \
    $kitchen/kitchen_coldwatch/walk_in_cooler.made_up_log.csv \
    $kitchen/kitchen_coldwatch/walk_in_cooler.request.json \
    $kitchen/kitchen_cook_yield/chicken_breasts.json \
    $kitchen/kitchen_delivery/fries_and_drumsticks.json \
    $kitchen/kitchen_motion/speed_rack.json \
    $kitchen/kitchen_rush/mall_lunch.request.json \
    $kitchen/kitchen_rush/mall_lunch.tickets.csv \
    $kitchen/kitchen_rush/menu_routes.json \
    $kitchen/kitchen_service/commissary_models_3200.wiring.json \
    $kitchen/kitchen_spatial/morning_prep.json \
    $kitchen/kitchen_uq/fryer.spec.json \
    $kitchen/kitchen_vent/climate_two_season.csv \
    $kitchen/kitchen_wasm_parity/commissary_models_3200.request.json \
    $kitchen/kitchen_wasm_parity/mall_qsr_400.changes.json \
    $kitchen/kitchen_wasm_parity/mall_qsr_400.request.json |
    tar -xf - -C "$out/$name"
for id in "${sources[@]}"; do
    awk -F '\t' -v id="$id" '$1 == id {
        print "kitchen material", $1, $3, $6, $7
        ok = $3 ~ /^(public-domain|permission|licensed|facts-with-citation|own-work)$/ ||
             ($3 == "not-established" && $6 == "the owner let it stay public" && $7 == "2026-12-21")
    } END { exit !ok }' "$out/$name/data/matdb/SOURCES.tsv" || die "missing or withdrawn kitchen source: $id"
    awk -F '\t' '$1 == "citation" && length($2) { print "  ", $2; cited = 1 } END { exit !cited }' \
        "$out/$name/data/matdb/seed-v1/$id/manifest.tsv" || die "missing kitchen citation: $id"
done
mkdir "$out/$name/materials"
packs="$out/$name/examples/assemblies/packs"
cp "$packs"/{aluminum-pure-thermal-nbs-c447,shell-heat-transfer-oil-s2-2011,steel-a36-onlinemetals-reference,water-liquid-iapws-sr6-08}.fsmcdpk \
    "$packs/al6061t6-lathe-0p30um-vacuum.fsintpk" \
    "$out/$name/examples/contact-pair/cold-hot.fsintpk" "$out/$name/materials/"
echo "kitchen joint cold-hot.fsintpk is the synthetic fixture in examples/contact-pair/README.md"
# Not in materials: there a card answers to any word of its name, and `mild steel` would fit two. In the catalog it
# answers to its whole name.
if [ -n "$catalog" ]; then
    mkdir "$out/$name/catalog"
    cp "$catalog"/*.fsmcdpk "$catalog/CATALOG.tsv" "$catalog/LEFT_OUT.tsv" "$out/$name/catalog/"
    head -n 1 "$catalog/CATALOG.tsv"
fi
git show "$commit:docs/START_HERE.md" >"$out/$name/START_HERE.md"
cp "$programs/frankensim" "$programs/fs-checker" "$out/$name/"

COPYFILE_DISABLE=1 tar -czf "$out/$name.tar.gz" -C "$out" "$name"
(cd "$out" && shasum -a 256 "$name.tar.gz" | tee "$name.tar.gz.sha256")
echo "$out/$name.tar.gz"
