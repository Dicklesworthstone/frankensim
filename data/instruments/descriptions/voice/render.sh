#!/usr/bin/env bash
# Singers use music_render voice. For the DVTD 26 and 40 kHz research rigs,
# set FSIM_VOICE_RIG to the fs-couple voice_rig executable or pass it as BIN.
# Their output keeps the rig clock and is unsuitable as a 48 kHz site clip.
# Usage: render.sh BIN OUT [CONFIG [phrase controls]]. A single sung CONFIG also saves the glottal trace.
# PACKS=/path/to/packs bash data/instruments/descriptions/voice/render.sh BIN NEW_OUT \
#   dvtd-s1-ala-C3-vcv --via-tract dvtd-s1-11-bass-s-rig-1003mW-stevens --move-s .35 .45 .55 .65 --steps-per-move 2
# Replace the controls with --hold-tract for the matched vowel. Times and pressure are authored inputs.
# Use --prepare-only in place of BIN to save a portable .native.json for Instrument Lab (requires Node).
# Without PACKS this embeds the original gas tables. Render those with the Lab's --material-compiler.
# Each card declares its duration and rate. Output is physically scaled, never normalized.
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
BIN=${1:?path to the music_render binary or --prepare-only}
OUT=${2:?output directory}
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../../../.." && pwd -P)"
desc="$here/description.tsv"
desc_tool="$repo/apps/instrument-lab/tools/voice_instrument_description.py"
render_voice() {
  local cfg=$1 sp renderer=voice rig
  local card="$OUT/_lowered/$cfg.performance"
  shift
  if ! grep -q '^audio 48000 ' "$card"; then
    renderer=voice-rig
    if [[ $BIN != --prepare-only ]]; then
      rig=${FSIM_VOICE_RIG:-}
      if [[ ${BIN##*/} == voice_rig ]]; then rig=$BIN; fi
      if [[ -z $rig ]]; then
        echo "$cfg requires the native voice_rig example. Set FSIM_VOICE_RIG or pass voice_rig as BIN." >&2
        return 2
      fi
      "$rig" "$card" "$OUT/$cfg.wav"
      return
    fi
  fi
  if grep -q '^ambient thermochemical ' "$card"; then
    set -- N2 O2 Ar CO2 H2O
  fi
  if [[ $BIN == --prepare-only ]]; then
    node --input-type=module - "$repo" "$card" "$OUT/$cfg.native.json" "$renderer" "${PACKS:-}" "$@" <<'JS'
import {readFileSync, statSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
const [repo, card, out, renderer, packs, ...species] = process.argv.slice(2);
const src = join(repo, 'apps/instrument-lab/src');
const lab = await import(pathToFileURL(join(src, 'native-experiment.mjs')));
let files = {attachments:[]};
function attach(path) {
  const file = join(packs, path);
  const stat = statSync(file);
  if (!stat.isFile() || stat.size > lab.MAX_ATTACHMENT_FILE_BYTES) throw new Error('Invalid gas pack ' + path);
  files.attachments.push({path, bytes:readFileSync(file)});
  return path;
}
const components = [];
if (packs) {
  for (const sp of species) components.push({speciesPath:attach(sp + '.species.pack'),
    nasa9Path:attach(sp + '.nasa9.pack'), transportPath:attach(sp + '.transport.pack')});
} else if (species.length) {
  const {NATIVE_GAS_LIBRARY, loadNativeGasSource, mergeNativeGasSource} =
    await import(pathToFileURL(join(src, 'native-gas-library.mjs')));
  for (const sp of species) {
    const entry = NATIVE_GAS_LIBRARY.find(e => e.species === sp);
    if (!entry) throw new Error('Missing Instrument Lab gas source for ' + sp);
    const added = await loadNativeGasSource(entry.id, path => readFileSync(join(repo, path), 'utf8'));
    files = mergeNativeGasSource(files.attachments, files.materialManifests, added);
    components.push(added.component);
  }
}
const gasSources = components.length ? {components, waterSpecies:'H2O', phase:'frozen'} : undefined;
const packet = lab.serializeNativeExperiment(readFileSync(card, 'utf8'), files.attachments,
  {renderer, gasSources, materialManifests:files.materialManifests});
lab.validateInput(Buffer.from(packet), true);
writeFileSync(out, packet, {flag:'wx'});
console.log(out);
if (files.materialManifests) console.error('Gas sources included. Rendering requires the native material compiler.');
JS
    return
  fi
  local gas=()
  for sp in "$@"; do
    : "${PACKS:?set PACKS to the directory of species, nasa9 and transport packs for DVTD voice}"
    gas+=(--gas-component "$PACKS/$sp.species.pack" "$PACKS/$sp.nasa9.pack" "$PACKS/$sp.transport.pack")
  done
  set --
  if (( single )) && ! grep -q '^glottal_orifice ' "$card"; then
    set -- --glottal-trace "$OUT/$cfg.f32"
  fi
  if (( ${#gas[@]} )); then
    set -- "$@" "${gas[@]}" --gas-water H2O --gas-phase frozen
  fi
  "$BIN" voice "$card" "$OUT/$cfg.wav" "$@"
}

mkdir -p "$OUT" "$OUT/_lowered"
shift 2
single=0
if (( $# )); then
  single=1
  configs=("$1")
  shift
elif [ -n "${CONFIGS:-}" ]; then
  read -r -a configs <<< "$CONFIGS"
else
  defaults=$(python3 "$desc_tool" "$desc" --default-configs)
  read -r -a configs <<< "${defaults//$'\n'/ }"
fi
for cfg in "${configs[@]}"; do
  # Only lower selected cards. A later batch must never overwrite a phrase's inputs.
  [[ $cfg =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Expected a voice configuration name" >&2; exit 2; }
  card=$(python3 "$desc_tool" "$desc" "$@" --config "$cfg")
  grep -qx 'frankensim-voice-performance-v1' <<< "$card" || { printf '%s\n' "$card"; exit 2; }
  path="$OUT/_lowered/$cfg.performance"
  if [[ ! -e $path ]]; then
    (set -C; printf '%s\n' "$card" > "$path")
  else
    printf '%s\n' "$card" | cmp - "$path" || { echo "Use a fresh output directory" >&2; exit 2; }
  fi
  render_voice "$cfg"
done
