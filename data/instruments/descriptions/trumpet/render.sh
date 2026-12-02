#!/usr/bin/env bash
# Native lip-valve renders of the Bb trumpet description (open series + 2nd-valve A5; pexfp.254, lane P5).
# Run on ts1. The binary must contain `music_render lip` (the brass_loop::performance owner):
#   SHA12=<sha12 whose snapshot holds these files> BIN_SHA12=<sha12 of a music_render with `lip`> \
#     data/instruments/descriptions/trumpet/render.sh
#
# Composition: trumpet-open.head (open harmonics: Bb3, F4, Bb4, D5) and trumpet-v2-a5.head (2nd-valve
# depressed +84.36 mm loop for 8th-partial A5 via compose_v2_a5) plus canonical gesture schedules written
# below: the player's mouth pressure and lip pre-stress. There is no pitch, note or frequency anywhere in
# an input: the note is the lock the loop finds between the lip and the bore.
#
#  * sweep-pNNN: lip pre-stress ramps 0.7 -> 3.5 at a held mouth pressure (default 14 kPa). A diagnostic, not a note: it records
#    which regime the bore + lip speaks as the lip tightens.
#  * pramp-tNNN: mouth pressure ramps 0 -> 25 kPa -> 0 at a fixed lip pre-stress. A diagnostic: the pressures
#    where a note starts and stops on a ramp include the time a small signal takes to grow and a note takes
#    to decay, so they don't measure a threshold or a band (see the note on held notes below).
#  * hold-tNNN-pNNN: the same lip held at a fixed pre-stress and mouth pressure for 3 s. The embouchure
#    setting is the free player input; which setting yields which note is READ FROM THE RENDER afterwards.
#
# Mouth pressure is a CITED player input. Fletcher and Tarnopolsky (1999, JASA 105:874) measured the threshold
# blowing pressure of trumpet players as p0 = K f (their Eq. 1 and Fig 4, p.877: K = 7 Pa/Hz for the professional
# GC, 8 and 4 for two amateurs) and plotted the spectra of C4, C5 and C6 at three blowing pressures each (their Fig 6:
# C4 2.0 / 3.9 / 6.6 kPa, C5 3.3 / 6.3 / 13.0, C6 6.7 / 11.0 / 24.0 kPa): the highest is 3.3 to 3.9 times threshold and
# the paper labels no dynamic. The held notes use 3.5 x 7 Pa/Hz x f: Bb3 (233.08 Hz)
# 5.71 kPa, F4 (349.23 Hz) 8.56, Bb4 (466.16 Hz) 11.42, D5 (587.33 Hz) 14.39 kPa. The 25 kPa ramp peak is the
# highest blowing pressure they measured (Fig 1, p.875).
# Earlier revisions held all four notes at 14 kPa, which gave radiated levels near the measured ones but a
# shank fundamental 11 dB too strong; at the cited pressures this model's notes are 10 to 21 dB(A) quieter
# and duller than F&T measured (the status card has both results), and that is the setting kept here. That
# 10 to 21 was read with the reflection one sample late, and at the junction's own sample the four holds
# radiate 2 to 3 dB more; it has not been read again. The
# lip is Cullen (2000) embouchure 19 (see the head for why, and for the disclosure that playability entered
# the choice): the first renders used embouchure 7, whose upper open notes started only at 19 to 27.5 kPa and
# sat on the extinction edge at 21 kPa (the D5 hold fell silent).
#
# Needs a music_render with the DC-bin fix of the mouth-flow line (bin da31fbd67ee9 or later): without it the
# default mouth-flow ladder cannot converge on this bore (see the head).
#
# Clock: 48 kHz mechanics = output (RATE below). The fs-duct flanged radiation load is admitted to ka = 28 since
# 2b07ecc28 (FLANGED_MAX_KA was 24 before it, and this comment said 20), and the 0.061 m bell reaches ka = 26.8 at
# the 24 kHz Nyquist of a 48 kHz clip, so 48 kHz is admitted. The V1 modal-bell pages G3, Bb3 and E4 are posted at
# 48 kHz. The V2 gas-bore pages F4, Bb4 and D5 are not rendered by this script (their cards carry a `bore nonlinear`
# row) and are posted at 32 kHz; RATE=32000 reproduces a 32 kHz V1 hold. The radiation receiver's resolved band is
# 6.9 kHz (see the microphone record): the added rate is time resolution, not graded band. The WAV is written at
# RATE and never resampled; grade up to 6.9 kHz.
#
# References (grading only, never an input): UIowa MIS Trumpet.novib.mf.* range files (the recording
# uses a vibrato set too), ids uiowa-bbtrumpet-trumpet-novib-mf-e3b3 / -c4b4 / -c5b5 in references.json;
# the notes of the open series sound at concert Bb3, F4, Bb4, D5.
set -euo pipefail

SHA12=${SHA12:?set SHA12 to the pushed sha12 whose snapshot holds these files}
BIN_SHA12=${BIN_SHA12:-$SHA12}
BIN=${BIN:-/data/tmp/wa-inst/bin/$BIN_SHA12/music_render}
SNAP=${SNAP:-/data/tmp/wa-inst/snap/$SHA12/frankensim}
PACKS=${PACKS:-/data/tmp/wa-inst/packs}
OUT=${OUT:-/data/tmp/wa-inst/renders/trumpet/$SHA12}

GAS=()
if [ -d "$PACKS" ]; then
  for sp in N2 O2 Ar CO2 H2O; do
    GAS+=(--gas-component "$PACKS/$sp.species.pack" "$PACKS/$sp.nasa9.pack" "$PACKS/$sp.transport.pack")
  done
  GAS+=(--gas-water H2O --gas-phase frozen)
fi
DIR=data/instruments/descriptions/trumpet
RATE=${RATE:-48000}
RAMP_TENSIONS=${RAMP_TENSIONS-"1e0 1.25e0 1.5e0 1.75e0 2e0 2.5e0"}
RAMP_PEAK=${RAMP_PEAK:-2.5e4}
# Held notes use an attack: mouth pressure rises to an ATTACK pressure in 50 ms, stays there for ATTACK_SECONDS,
# then relaxes over 0.5 s to a SUSTAIN pressure. Each hold is "pre-stress:attack-Pa:sustain-Pa". The SUSTAIN is
# the cited Fletcher and Tarnopolsky pressure above, and each sits above its hold's small-signal threshold, the
# root of this model's linearized voice on its own bore response: 1271, 3471, 5004 and 6875 Pa for Bb3, F4, Bb4
# and D5. With the reflection one sample late, a slow 0 -> 16 -> 0 kPa ramp at the earlier pre-stresses started
# the four notes at 5.7, 11.7, 9.7 and 13.0 kPa and stopped them at 2.3, 3.0, 3.7 and 7.0 kPa (a diagnostic).
# Those starts sit far above the thresholds; on the trombone the same gap was measured to be the time a small
# signal takes to grow. Their players start a note with an attack and settle at the pressure they hold, so each
# note starts with a 14 kPa attack for ATTACK_SECONDS (a player's tongued attack, a gesture and not a measured
# value) and relaxes over 0.5 s to its sustain; D5's sustain is already the attack. The pre-stress of each hold
# was set from the emergent pitch of a first
# render against equal temperament (a player tuning an embouchure; pitch is never an input): first guesses
# 0.9, 1.38, 1.86, 2.38 gave Bb3 33 cents flat, F4 26, Bb4 21, D5 21 cents flat; 0.95, 1.42, 1.9, 2.42 gave
# Bb3 +20, F4 +5, Bb4 +2, D5 -1 cents; Bb3 at 0.92 gave -16 and at 0.93 -5 cents (steady-state, 2 to 4 s).
# Those readings had the reflection one sample late. With it at the junction's own sample, 0.93, 1.42, 1.9 and
# 2.42 gave -0.4, +13.2, +22.2 and +27.7 cents (1.8 to 3.9 s), and only pre-stress moved: F4 1.403 and 1.401
# gave +1.1 and -0.2; Bb4 1.861, 1.846 and 1.843 gave +6.2, +1.1 and +0.1; D5 2.365, 2.344 and 2.341 gave +7.7,
# +1.1 and +0.2 cents. Bb3 stayed at 0.93.
# The emergent pitches are the bore's: its passive impedance peaks (music_render lip --impedance) lie 41 to
# 62 cents flat of the equal-tempered open series for partials 3 to 6, which the lip pulls toward the note.
ATTACK_SECONDS=${ATTACK_SECONDS:-8e-1}
HOLD_SECONDS=${HOLD_SECONDS:-4}
HOLDS=${HOLDS-"9.3e-1:1.4e4:5.71e3 1.401e0:1.4e4:8.56e3 1.843e0:1.4e4:1.142e4 2.341e0:1.439e4:1.439e4"}
SWEEP_PRESSURE=${SWEEP_PRESSURE:-1.4e4}

cd "$SNAP"
mkdir -p "$OUT"

# compose <file> <seconds> <mouth-pressure-pa> <initial-pre-stress> [<final-pre-stress>]
compose() {
  local file=$1 seconds=$2 pressure=$3 initial=$4 final=${5:-}
  {
    printf 'frankensim-lip-performance-v1\naudio %d %d\n' "$RATE" $((RATE * seconds))
    cat "$DIR/trumpet-open.head"
    printf 'schedule\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t700\ntracks\t2\n'
    printf 'track\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t1\n'
    printf 'event\t0e0\t5e-2\tpressure-pa\t%s\n' "$pressure"
    printf 'track\tlip\tpre-stress\ninitial\tmultiplier\t%s\n' "$initial"
    if [ -n "$final" ]; then
      printf 'events\t1\nevent\t0e0\t%se0\tmultiplier\t%s\n' "$seconds" "$final"
    else
      printf 'events\t0\n'
    fi
  } > "$file"
}

# compose_pressure_ramp <file> <seconds-up> <peak-pressure-pa> <pre-stress>
compose_pressure_ramp() {
  local file=$1 up=$2 peak=$3 tension=$4
  {
    printf 'frankensim-lip-performance-v1\naudio %d %d\n' "$RATE" $((RATE * up * 2))
    cat "$DIR/trumpet-open.head"
    printf 'schedule\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t700\ntracks\t2\n'
    printf 'track\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t2\n'
    printf 'event\t0e0\t%se0\tpressure-pa\t%s\n' "$up" "$peak"
    printf 'event\t%se0\t%se0\tpressure-pa\t0e0\n' "$up" "$up"
    printf 'track\tlip\tpre-stress\ninitial\tmultiplier\t%s\nevents\t0\n' "$tension"
  } > "$file"
}

# compose_attack <file> <seconds> <pre-stress> <attack-pa> <sustain-pa>: the held-note gesture described above.
compose_attack() {
  local file=$1 seconds=$2 tension=$3 attack=$4 sustain=$5
  {
    printf 'frankensim-lip-performance-v1\naudio %d %d\n' "$RATE" $((RATE * seconds))
    cat "$DIR/trumpet-open.head"
    printf 'schedule\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t700\ntracks\t2\n'
    printf 'track\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t2\n'
    printf 'event\t0e0\t5e-2\tpressure-pa\t%s\n' "$attack"
    printf 'event\t%s\t5e-1\tpressure-pa\t%s\n' "$ATTACK_SECONDS" "$sustain"
    printf 'track\tlip\tpre-stress\ninitial\tmultiplier\t%s\nevents\t0\n' "$tension"
  } > "$file"
}

# At most MAX_JOBS renders at once (default 6, obeying RULE 1.1 <= 8 cores).
MAX_JOBS=${MAX_JOBS:-6}
render() {
  local name=$1
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n || true; done
  { "$BIN" lip "$OUT/$name.performance" "$OUT/$name.wav" ${GAS[@]+"${GAS[@]}"} > "$OUT/$name.log" 2>&1 \
      && echo "rendered $name" || echo "FAILED $name (see $OUT/$name.log)"; } &
}

compose "$OUT/sweep-p$SWEEP_PRESSURE.performance" 8 "$SWEEP_PRESSURE" 7e-1 3.5e0
render "sweep-p$SWEEP_PRESSURE"
for tension in $RAMP_TENSIONS; do
  compose_pressure_ramp "$OUT/pramp-t$tension.performance" 8 "$RAMP_PEAK" "$tension"
  render "pramp-t$tension"
done
for hold in $HOLDS; do
  IFS=: read -r tension attack sustain <<< "$hold"
  name="hold-t${tension}"
  compose_attack "$OUT/$name.performance" "$HOLD_SECONDS" "$tension" "$attack" "$sustain"
  render "$name"
done
# Full-stack Bach 180S37 holds (Pass 3 wins on G3, Bb3, E4, F4): uses the same full physics stack
# as trumpet-v2-a5.head (modal_baffle, breath bore_gas, observer_gas, constriction_noise, q=1.4,
# inelastic rim stop, 5.83 mm ML bore, 61.12 mm #37 bell) with open (0.49500 m), 2nd-valve
# (0.57936 m), or 1+2-valve (0.76340 m) cylinder length and a crisp 25 ms tongued brass attack.
# Format: "note:cyl-len:valve-desc:pre-stress:attack-Pa:sustain-Pa"
FULL_STACK_HOLDS=${FULL_STACK_HOLDS-"G3:7.6340000e-01:1+2-valve_+268.4mm_loop_(total_1.6871m):7.8e-1:1e4:4.802e3 Bb3:4.9500000e-01:open_valves_(total_1.4187m):9.2e-1:1.1e4:5.71e3 E4:5.7936000e-01:2nd-valve_+84.36mm_loop_(total_1.5031m):1.27e0:1.3e4:8.08e3 F4:4.9500000e-01:open_valves_(total_1.4187m):1.39e0:1.4e4:8.56e3"}
compose_full_stack() {
  local file=$1 cyl=$2 vdesc=$3 tension=$4 attack=$5 sustain=$6
  local vlabel="${vdesc//_/ }"
  {
    printf 'frankensim-lip-performance-v1\naudio %d %d\n' "$RATE" $((RATE * 7 / 2))
    sed -e "s/cylinder 5\.8300000e-03 5\.7936000e-01/cylinder 5.8300000e-03 ${cyl}/" \
        -e "s/^bore_source .*/bore_source Tournemenne and Chabassier (2019) openwind Tr_co_MP baseline + Bach 180S37 ML 5.83 mm valve bore, ${vlabel}, + 61.12 mm (#37) bell rim/" \
        "$DIR/trumpet-v2-a5.head"
    printf 'schedule\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t700\ntracks\t2\n'
    printf 'track\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t2\n'
    printf 'event\t0e0\t2.5e-2\tpressure-pa\t%s\n' "$attack"
    printf 'event\t1.5e-1\t1.5e-1\tpressure-pa\t%s\n' "$sustain"
    printf 'track\tlip\tpre-stress\ninitial\tmultiplier\t%s\nevents\t0\n' "$tension"
  } > "$file"
}
for fhold in $FULL_STACK_HOLDS; do
  IFS=: read -r fnote fcyl fvdesc ftension fattack fsustain <<< "$fhold"
  fname="hold-full-${fnote}"
  compose_full_stack "$OUT/$fname.performance" "$fcyl" "$fvdesc" "$ftension" "$fattack" "$fsustain"
  render "$fname"
done
# Second-valve A5 (8th partial, 880 Hz): uses trumpet-v2-a5.head (1.5031 m, passive p8 = 838.0 Hz)
# with pre-stress 3.58 (f_lip = 848.5 Hz, just above p8) and F&T sustain 21.56 kPa (25 kPa attack).
compose_v2_a5() {
  local file=$1 seconds=$2
  {
    printf 'frankensim-lip-performance-v1\naudio %d %d\n' "$RATE" $((RATE * seconds))
    cat "$DIR/trumpet-v2-a5.head"
    printf 'schedule\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t700\ntracks\t2\n'
    printf 'track\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t2\n'
    printf 'event\t0e0\t4e-2\tpressure-pa\t2.5e4\n'
    printf 'event\t1.8e-1\t1.5e-1\tpressure-pa\t2.156e4\n'
    printf 'track\tlip\tpre-stress\ninitial\tmultiplier\t3.58e0\nevents\t0\n'
  } > "$file"
}
compose_v2_a5 "$OUT/hold-v2-A5-t3.58e0.performance" "$HOLD_SECONDS"
render "hold-v2-A5-t3.58e0"
wait
ls -l "$OUT"/*.wav
