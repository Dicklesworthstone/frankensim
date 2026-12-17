"""Write the phrase renders for the instrument-tests site and the plan that joins them.

usage: python3 phrases.py SRC_DESCRIPTIONS_DIR OUT_DIR --recorder-cycles-only
       python3 phrases.py SRC_DESCRIPTIONS_DIR OUT_DIR [--gas-packs DIRECTORY [--flute-mics] [--flute-drive] [--flute-loss] [--flute-release] [--flute-motion] [--flute-vibrato] [--flute-offset] [--flute-octaves] [--flute-width] [--flute-height] [--flute-aim] [--flute-repeat] [--flute-coupling] [--flute-audio-rate]] [--whistle-jet] [--recorder-cycles] [--cello-motion [both|speed|station|constant|lag|all]]

Every input is derived from the committed descriptions under SRC_DESCRIPTIONS_DIR, a snapshot at one commit (the site's
cello, double-bass and voice phrases of 2026-10-30: d49a124c2); nothing is tuned to a recording.
  bowed   one card per note: the open-string card with the string shortened to 2^(-n/12) of its length
          (a rigid stop, no finger), mode count scaled so the top mode stays where the open string's was,
          its own duration and a bow lift at the end. Double stops are two cards in one `ensemble` run.
  wind    one pressure schedule per fingering run. Supply native gas packs to include the clarinet.
  voice   the vowel/pitch yielding-wall file render.sh grades, with its duration and subglottal schedule moved, and the
          sung phrases' vibrato (a fold-tension gesture, VIBRATO below) added; the graded straight tones have none.
  lip     ONE render per phrase: the head plus a gesture schedule that steps lip pre-stress and tongues
          the mouth pressure per note (the pre-stress and pressures of render.sh's held notes).
OUT_DIR/jobs.txt: `<mode> <out.wav> <args...>` per render; OUT_DIR/plan.json: how each phrase is joined.
"""
import argparse
import csv
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
from decimal import Decimal
from itertools import groupby

_LAB_TOOLS = pathlib.Path(__file__).resolve().parents[3] / "instrument-lab/tools"
if str(_LAB_TOOLS) not in sys.path:
    sys.path.insert(0, str(_LAB_TOOLS))

from flue_instrument_description import FlueInstrumentDescription
from render_material_strings import row
from string_instrument_description import CAPTURE_HZ, StringInstrumentDescription, cello_motion
from voice_instrument_description import VoiceInstrumentDescription
from wind_phrase import (flute_a4_motion, flute_a4_release, flute_a5_vibrato, flute_audio_controls, flute_momentum_pair,
                         flute_acoustic_feedback, flute_octave, flute_offset_pair, flute_played_octave, flute_pressure_pair,
                         flute_vibrato, flute_vibrato_aim,
                         flute_receiver, flute_register_return, flute_release_pair, flute_strip_loss, jet_angle, jet_reference,
                         return_ramp, wind_phrase)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("src")
parser.add_argument("out")
parser.add_argument("--gas-packs", type=pathlib.Path, help="include the clarinet and PF-661 comparisons using these native gas packs")
parser.add_argument("--flute-mics", action="store_true",
                    help="compare the overhead microphone with two off-axis positions on held PF-661 notes")
parser.add_argument("--flute-drive", action="store_true",
                    help="compare integrated and lumped jet momentum on four held PF-661 fingerings")
parser.add_argument("--flute-loss", action="store_true",
                    help="compare two mouth loss areas at fixed contraction on four PF-661 fingerings")
parser.add_argument("--flute-release", action="store_true",
                    help="compare the printed A5 release and its transfer to A4 against short ramps")
parser.add_argument("--flute-motion", action="store_true",
                    help="play A4 with the measured gestures, a height-scaled offset and a longer jet")
parser.add_argument("--flute-vibrato", action="store_true",
                    help="compare 5 Hz pulses and steady breath on D4, G4, A4, C5 and A5, plus a measured A5 pulse")
parser.add_argument("--flute-offset", action="store_true",
                    help="turn the PF-661 jet through a player's offset range at fixed breath on four notes")
parser.add_argument("--flute-octaves", action="store_true",
                    help="slur G and A across registers, including measured G lip travel, area and two G4 returns")
parser.add_argument("--flute-height", action="store_true",
                    help="compare measured and held slit height at matched opening area on the G octave")
parser.add_argument("--flute-aim", action="store_true",
                    help="compare headjoint jet offsets at the same measured G octave opening")
parser.add_argument("--flute-repeat", action="store_true",
                    help="attack the G octave after silence, a sounding octave or a trailing breath")
parser.add_argument("--flute-coupling", action="store_true",
                    help="compare jet momentum, mouth loss and a curved edge on the measured G octave")
parser.add_argument("--flute-width", action="store_true",
                    help="compare held and changing lip width at the same jet length and pressure on G and A")
parser.add_argument("--flute-audio-rate", action="store_true",
                    help="sample PF-661 gestures at 48 kHz except multi-track pairs kept at 24, 16 or 12 kHz")
parser.add_argument("--whistle-jet", action="store_true",
                    help="use the experimental spreading jet and breath noise on every whistle fingering")
parser.add_argument("--clare-holes", choices=("wall", "corrected"),
                    help="use the measured whistle wall, optionally adding closed-hole end corrections")
parser.add_argument("--recorder-cycles", action="store_true",
                    help="add four continuous recorder crescendos with a matching return ramp")
parser.add_argument("--recorder-cycles-only", action="store_true",
                    help="generate just the four recorder pressure sweeps")
BOW_CONTROLS = ("both", "speed", "station", "constant", "lag")
parser.add_argument("--cello-motion", nargs="?", const="both", choices=(*BOW_CONTROLS, "all"),
                    help="compare captured bow motion against a steady middle, constant drive or delayed bridge distance")
args = parser.parse_args()
if args.recorder_cycles_only and any(value for name, value in vars(args).items()
                                     if name not in ("src", "out", "recorder_cycles_only")):
    parser.error("--recorder-cycles-only takes no other render options. Use --recorder-cycles to add them to a gallery.")
if args.flute_mics and not args.gas_packs:
    parser.error("--flute-mics requires --gas-packs")
if args.flute_drive and not args.gas_packs:
    parser.error("--flute-drive requires --gas-packs")
if args.flute_loss and not args.gas_packs:
    parser.error("--flute-loss requires --gas-packs")
if args.flute_release and not args.gas_packs:
    parser.error("--flute-release requires --gas-packs")
if args.flute_motion and not args.gas_packs:
    parser.error("--flute-motion requires --gas-packs")
if args.flute_vibrato and not args.gas_packs:
    parser.error("--flute-vibrato requires --gas-packs")
if args.flute_offset and not args.gas_packs:
    parser.error("--flute-offset requires --gas-packs")
if args.flute_octaves and not args.gas_packs:
    parser.error("--flute-octaves requires --gas-packs")
if args.flute_height and not args.gas_packs:
    parser.error("--flute-height requires --gas-packs")
if args.flute_aim and not args.gas_packs:
    parser.error("--flute-aim requires --gas-packs")
if args.flute_repeat and not args.gas_packs:
    parser.error("--flute-repeat requires --gas-packs")
if args.flute_coupling and not args.gas_packs:
    parser.error("--flute-coupling requires --gas-packs")
if args.flute_width and not args.gas_packs:
    parser.error("--flute-width requires --gas-packs")
if args.flute_audio_rate and not args.gas_packs:
    parser.error("--flute-audio-rate requires --gas-packs")
SRC, OUT = args.src, args.out
_STRING_DESCS: dict[str, StringInstrumentDescription] = {}
_FLUE_DESCS: dict[str, FlueInstrumentDescription] = {}
_VOICE_DESC: VoiceInstrumentDescription | None = None


def _string_desc(fam: str) -> StringInstrumentDescription:
    if fam not in _STRING_DESCS:
        _STRING_DESCS[fam] = StringInstrumentDescription.load(
            pathlib.Path(SRC) / fam / "description.tsv"
        )
    return _STRING_DESCS[fam]


def _flue_desc(fam: str) -> FlueInstrumentDescription:
    if fam not in _FLUE_DESCS:
        _FLUE_DESCS[fam] = FlueInstrumentDescription.load(
            pathlib.Path(SRC) / fam / "description.tsv"
        )
    return _FLUE_DESCS[fam]


def _voice_desc() -> VoiceInstrumentDescription:
    global _VOICE_DESC
    if _VOICE_DESC is None:
        _VOICE_DESC = VoiceInstrumentDescription.load(
            pathlib.Path(SRC) / "voice" / "description.tsv"
        )
    return _VOICE_DESC
NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7,
        "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def midi(name):
    return 12 * (int(name[-1]) + 1) + NOTE[name[:-1]]


def nm(m):
    return ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"][m % 12] + str(m // 12 - 1)


def e(x):
    """A gesture number in the canonical form the schedule parser demands (Rust's shortest `{:e}`)."""
    x = round(float(x), 6)
    if x == 0:
        return "0e0"
    sign, digits, exp = Decimal(repr(x)).normalize().as_tuple()
    m = str(digits[0]) + ("." + "".join(map(str, digits[1:])) if len(digits) > 1 else "")
    return ("-" if sign else "") + f"{m}e{exp + len(digits) - 1}"


def dec(x):
    """A plain decimal without trailing zeros, as the voice files write their subglottal schedule."""
    return repr(round(float(x), 6)).rstrip("0").rstrip(".")


def read(path):
    with open(path) as f:
        return f.read().splitlines()


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


jobs, plan = [], {}


def job(line):
    if line not in jobs:
        jobs.append(line)


def write_plan():
    write(f"{OUT}/jobs.txt", jobs)
    with open(f"{OUT}/plan.json", "w") as f:
        json.dump(plan, f, indent=1)
    print(len(jobs), "renders,", len(plan), "phrases")


wind_renders = {}


def wind_job(stem, card, flags=(), *, keep_clock=False):
    if args.flute_audio_rate and flags and stem.startswith("flute/") and not keep_clock:
        card = flute_audio_controls(card)
    key = (card, tuple(flags))
    if key in wind_renders:
        return wind_renders[key]
    write(f"{OUT}/{stem}.performance", card.splitlines())
    job(shlex.join(["wind", f"{stem}.wav", f"{stem}.performance", *flags]))
    wind_renders[key] = f"{stem}.wav"
    return wind_renders[key]


def recorder_cycles():
    table = pathlib.Path(SRC) / "recorder/validation/register-thresholds.tsv"
    with table.open() as source:
        rows = csv.DictReader((line for line in source if not line.startswith("#")), delimiter="\t")
        measured = {r["fingering"]: {k: float(v) for k, v in r.items() if k != "fingering"} for r in rows}
    for fingering, label in [("f1", "F4"), ("a1", "A4"), ("bb1", "Bb4"), ("b1", "B4")]:
        stem = f"recorder/{fingering}-cycle"
        card = return_ramp(_flue_desc("recorder").lower_card(f"recorder-{fingering}-crescendo"))
        _, receiver = row(card.splitlines(), "receiver")
        attack, rise, fall, _ = [line.split("\t") for line in card.splitlines() if line.startswith("event\t")]
        # The fingering names the geometry. No pitch is prescribed during a register sweep.
        plan[stem] = dict(
            family="recorder", kind="pressure-cycle", title=f"{label} fingering, crescendo and return",
            native=wind_job(stem, card), seq=[],
            sweep=dict(fingering=label, artificial_mouth=measured[label], band_hz=float(receiver[-1]),
                       low_pa=float(attack[4]), high_pa=float(rise[4]), ramp_s=float(rise[2]),
                       rise_s=float(rise[1]), fall_s=float(fall[1])),
            how="The fingering stays fixed. Pressure rises from 3 to 600 Pa, holds for half a second, "
                "then returns at the same rate before shutoff. The air column and jet run continuously. "
                "Compare the rising and falling halves for changes of register.")


if args.recorder_cycles_only:
    recorder_cycles()
    write_plan()
    sys.exit(0)


# ---------------------------------------------------------------- bowed strings
BOWED = {
    "violin": dict(strings=["G3", "D4", "A4", "E5"], fs="0.01", key="G major",
                   scale=["G3", "A3", "B3", "C4", "D4", "E4", "F#4", "G4"],
                   ode=["B4", "B4", "C5", "D5", "D5", "C5", "B4", "A4", "G4", "G4", "A4", "B4", "B4", "A4", "A4"],
                   stops=[[(0, 0), (1, 0)], [(1, 0), (2, 2)], [(1, 4), (2, 0)], [(1, 5), (2, 2)]],
                   stop_names="G major: I (G-D), I6 (D-B), V (F#-A), I (G-B)"),
    "viola": dict(strings=["C3", "G3", "D4", "A4"], fs="0.02", key="C major",
                  scale=["C3", "D3", "E3", "F3", "G3", "A3", "B3", "C4"],
                  ode=["E4", "E4", "F4", "G4", "G4", "F4", "E4", "D4", "C4", "C4", "D4", "E4", "E4", "D4", "D4"],
                  stops=[[(0, 0), (1, 0)], [(1, 0), (2, 2)], [(1, 4), (2, 0)], [(1, 5), (2, 2)]],
                  stop_names="C major: I (C-G), I6 (G-E), V (B-D), I (C-E)"),
    "cello": dict(strings=["C2", "G2", "D3", "A3"], fs="0.04", key="C major",
                  scale=["C2", "D2", "E2", "F2", "G2", "A2", "B2", "C3"],
                  ode=["E3", "E3", "F3", "G3", "G3", "F3", "E3", "D3", "C3", "C3", "D3", "E3", "E3", "D3", "D3"],
                  stops=[[(0, 0), (1, 0)], [(1, 0), (2, 2)], [(1, 4), (2, 0)], [(1, 5), (2, 2)]],
                  stop_names="C major: I (C-G), I6 (G-E), V (B-D), I (C-E)"),
    "double-bass": dict(strings=["E1", "A1", "D2", "G2"], fs="0.1", key="G major",
                        scale=["G1", "A1", "B1", "C2", "D2", "E2", "F#2", "G2"],
                        ode=["B2", "B2", "C3", "D3", "D3", "C3", "B2", "A2", "G2", "G2", "A2", "B2", "B2", "A2", "A2"],
                        stops=[[(0, 3), (2, 0)], [(2, 0), (3, 4)], [(2, 4), (3, 2)], [(2, 5), (3, 4)]],
                        stop_names="G major: I (G-D), I6 (D-B), V (F#-A), I (G-B)"),
}
ODE_BEATS = [1] * 12 + [1.5, 0.5, 2]  # Beethoven, Symphony No. 9 (1824), public domain: first phrase
TAIL = 0.45  # seconds rendered after the bow lifts, so each note can ring into the next
RAMP = 0.08  # bow speed reaches its value in 80 ms (the committed cards use 150 ms for 3 s notes)
# The bow is set on the string with this share of the note's force, and the force grows with the speed over the ramp.
# The top of Schelleng's playable window scales with bow speed, so the full force at a near-zero speed sits above it:
# the open cello C2 then scrapes for 680 ms and settles twice as bright (centroid 1122 Hz, against 333 Hz once it
# speaks). Too little force for the acceleration falls under Guettler's lower limit instead (multiple slips). Swept on
# the renders' own lock time and steady regime, 0.02 to 1 of the force with the 80 ms ramp, one value per string
# (strings in BOWED order). The string has more than one steady regime (Helmholtz and brighter multiple-slip states)
# and the set-down picks one, not monotonically: each string takes the value that reaches its usual regime soonest.
# Cello C 0.1 (C2 in 20 ms, against 680 ms at full force), G 0.7 (G2 120, B2 20, C3 0 ms), D 0.35 (D3 0, E3 20 ms);
# bass E 0.2 (G1 480 ms, all slow), A 0.1 (A1 180 ms), D 0.5 (D2 200 ms), G 0.2 (A2 120, B2 160 ms). Real players:
# cello C2 120-280 ms, bass A1 40-120 ms. The violin and viola speak at once from full force, while a low set-down
# leaves the violin A string quiet and bright, sometimes on its second mode. 1 where no phrase bows the string.
# Those values were swept at the cards' earlier forces. Swept again at the 24866e58f forces (01c5841f4 build, the same
# measure on each string's scale notes, 0.02 to 1), with the rule fixed before the run: the least lock time summed over
# the string's notes, leaving out a share at which a note sounds its octave or settles 1.5 times brighter than its
# median. Bass A 0.2 (A1 280, B1 60, C2 40 ms at 18.16 N; 0.1 gives 440, 60, 40); bass E keeps 0.2 (G1 200 ms). The
# rule finds no share for the cello C and G strings, whose stopped D2 and C3 sound their octave (D2 at 0.1 settles
# brighter instead) at every share, so they keep 0.1 and 0.7.
# Per-string phrase set-down fractions and card-onset flags live in each bowed family's unified
# `description.tsv` (`note.<NOTE>.phrase_set_down_fraction` and `note.<NOTE>.phrase_card_onset`)
# so no instrument-specific physics or swept tuning table is hardcoded in Python (bead 3gc12.12.2).


def bow_card(fam, si, off, dur):
    f = BOWED[fam]
    note_name = f["strings"][si]
    desc = _string_desc(fam)
    base = desc.lower_note_card(note_name).splitlines()
    set_down, card_onset = desc.phrase_onset_params(note_name)
    out, ratio = [], 2 ** (-off / 12)
    n_audio = round((dur + TAIL) * 48000)
    init = next(l for l in base if l.startswith("initial"))
    _, _, _, force, beta = init.split("\t")
    ramp = next(l for l in base if l.startswith("event\t0e0\t")).split("\t")[2] if card_onset else e(RAMP)
    for l in base:
        if l.startswith("audio "):
            a = l.split()
            out.append(f"audio {a[1]} {n_audio} {a[3]}")
        elif l.startswith("string "):
            s = l.split()
            modes = max(8, math.floor(int(s[6]) * ratio))
            out.append(" ".join(["string", f"{float(s[1]) * ratio:.6f}"] + s[2:6] + [str(modes)]))
        elif l.startswith("damping "):
            d = l.split()
            # The committed cards damp every mode alike; a per-mode list would have to be resampled, not copied.
            assert len(set(d[1:])) == 1, f"{fam} {note_name}: per-mode damping"
            out.append(" ".join(["damping"] + [d[1]] * modes))
        elif l.startswith("initial"):
            out.append(l if card_onset else f"initial\tbow\t0e0\t{e(set_down * float(force))}\t{beta}")
        elif l.startswith("events"):
            out.append("events\t2")
        elif l.startswith("event\t"):
            continue
        else:
            out.append(l)
    i = out.index(next(l for l in out if l.startswith("events")))
    out[i + 1:i + 1] = [f"event\t0e0\t{ramp}\tbow\t1.5e-1\t{force}\t{beta}",
                        f"event\t{e(dur - 0.02)}\t2e-2\tbow\t1.5e-1\t0e0\t{beta}"]
    name = f"{fam}/s{si}-o{off}-d{dur:g}.performance"
    write(f"{OUT}/{name}", out)
    return name


def pick_string(fam, m):
    opens = [midi(s) for s in BOWED[fam]["strings"]]
    best = min((m - o, i) for i, o in enumerate(opens) if m - o >= 0)
    return best[1], best[0]


for fam, f in BOWED.items():
    fs = f["fs"]
    # scale up and down, 0.5 s a note, the top and the last held
    seq = f["scale"] + f["scale"][-2::-1]
    durs = [0.5] * 7 + [0.8] + [0.5] * 6 + [1.3]
    notes, t = [], 0.0
    for name, d in zip(seq, durs, strict=True):
        si, off = pick_string(fam, midi(name))
        card = bow_card(fam, si, off, d)
        wav = card.replace(".performance", ".wav")
        job(f"ensemble {wav} --bow {card} --full-scale-pa {fs} --block 4096")
        notes.append(dict(wav=wav, at=round(t, 4), dur=d, note=name, string=f["strings"][si], semitones=off))
        t += d
    plan[f"{fam}/scale"] = dict(family=fam, kind="scale", title=f"{f['key']} scale, up and down",
                                notes=notes, join="detache")
    # Ode to Joy at 100 bpm
    notes, t = [], 0.0
    for name, b in zip(f["ode"], ODE_BEATS, strict=True):
        d = round(b * 0.6, 3)
        si, off = pick_string(fam, midi(name))
        card = bow_card(fam, si, off, d)
        wav = card.replace(".performance", ".wav")
        job(f"ensemble {wav} --bow {card} --full-scale-pa {fs} --block 4096")
        notes.append(dict(wav=wav, at=round(t, 4), dur=d, note=name, string=f["strings"][si], semitones=off))
        t += d
    plan[f"{fam}/melody"] = dict(family=fam, kind="melody", title="Ode to Joy (Beethoven), first phrase",
                                 notes=notes, join="detache")
    # double stops: two cards in one ensemble run each. The two parts' pressures add, so the PCM scale is twice the
    # one-string scale (at 0.04 Pa the cello C2+G2 render clipped 23 samples, peak 0.0443 Pa).
    notes, t = [], 0.0
    for k, pair in enumerate(f["stops"]):
        d = 1.6 if k < 3 else 2.4
        cards = [bow_card(fam, si, off, d) for si, off in pair]
        wav = f"{fam}/chord{k}-d{d:g}.wav"
        job(f"ensemble {wav} " + " ".join(f"--bow {c}" for c in cards) + f" --full-scale-pa {2 * float(fs):g} --block 4096")
        names = [nm(midi(f["strings"][si]) + off) for si, off in pair]
        notes.append(dict(wav=wav, at=round(t, 4), dur=d, note="+".join(names),
                          string="+".join(f["strings"][si] for si, _ in pair)))
        t += d
    plan[f"{fam}/chords"] = dict(family=fam, kind="chords", title=f"Double stops, {f['stop_names']}",
                                 notes=notes, join="detache")

# Two histories for the same return stroke. No note placement, fade or state reset.
cello = _string_desc("cello")
change = 1.25
for history in ("reversal", "rest"):
    stem = f"cello/bow-{history}"
    card = cello.lower_note_card("A3", bow_change_s=change, rest_first=history == "rest")
    write(f"{OUT}/{stem}.performance", card.splitlines())
    job(f"ensemble {stem}.wav --bow {stem}.performance --full-scale-pa {cello.meta['full_scale_pa']} --block {cello.meta['block_frames']}")
plan["cello/bow-change"] = dict(
    family="cello", kind="bow-change", title="Open A string, returning after sound or rest",
    native="cello/bow-reversal.wav", rest="cello/bow-rest.wav", start_s=0.0,
    seq=[("A3", change), ("A3", 2.5 - change)],
    how="Each clip runs one open string and a single body resonance continuously. "
        "The bow stays in contact. It either moves forward and slows to a stop or waits in place. "
        "At 1.25 s the same return stroke begins in both runs. This is a mechanical demonstration.")

controls = BOW_CONTROLS if args.cello_motion == "all" else (args.cello_motion,) if args.cello_motion else ()
for held in controls:
    path = pathlib.Path(SRC) / "players/cello-open-strings-bow-kinematics-pamies-vila-2024.tsv"
    lag = round(float(cello.defaults["bow_attack_s"]) * CAPTURE_HZ)
    comparison, change = {
        "both": ("steady bow", "holds speed and bridge distance steady in the middle"),
        "speed": ("fixed speed", "holds speed steady in the middle"),
        "station": ("fixed point", "holds bridge distance steady in the middle"),
        "constant": ("constant drive", "starts at the mean speed and bridge distance and holds them through lift"),
        "lag": ("delayed point", f"pairs each speed with the bridge distance from {1000 * lag / CAPTURE_HZ:g} ms earlier"),
    }[held]
    detail = ("This timing test also changes the initial and average distance." if held == "lag"
              else "The two runs have the same total travel and average position.")
    # The first two long positive strokes after the approach, selected on
    # velocity zero crossings alone. Apply the same motion to each string.
    for number, (first, last) in enumerate(((1897, 2165), (2404, 2688)), 1):
        motion = cello_motion(path, first, last)
        if held == "lag":
            # One attack duration. Use actual preceding frames with no wrap or resampling.
            earlier = cello_motion(path, first - lag, last - lag)
            delayed = [(v, b) for (v, _), (_, b) in zip(motion, earlier, strict=True)]
        for note in ("A3", "D3"):
            stem = f"cello/{note}-{first}"
            bow = dict(held=held, capture_hz=CAPTURE_HZ, control_hz=1920)
            for side, hold in (("sim", "neither"), ("control", held)):
                trace, mode = (delayed, "neither") if hold == "lag" else (motion, hold)
                bow[side] = cello.bow_motion_knots(note, trace, mode)
                if side == "sim" and held != controls[0]:
                    continue  # all comparisons reuse the same captured performance
                card = cello.lower_bow_motion(note, trace, hold=mode, control_hz=bow["control_hz"])
                write(f"{OUT}/{stem}-{hold}.performance", card.splitlines())
                job(f"ensemble {stem}-{hold}.wav --bow {stem}-{hold}.performance "
                    f"--full-scale-pa {cello.meta['full_scale_pa']} --block {cello.meta['block_frames']}")
            force = float(cello.notes[note]["bow_force_N"])
            plan[f"cello/motion-{note}-{first}-{held}"] = dict(
                family="cello", kind="bow-motion", title=f"Open {note}, stroke {number} vs {comparison}",
                native=f"{stem}-neither.wav", control=f"{stem}-{held}.wav", bow_motion=bow,
                start_s=0.0, seq=[(note, (last - first) / CAPTURE_HZ)],
                how=f"Both clips simulate one {note} string and a single body resonance. We assume the string and "
                    f"a constant {force:.3f} N load until lift. The second run {change}. {detail} "
                    "Bow speed and approximate bridge distance "
                    f"come from markers at {CAPTURE_HZ} Hz, frames {first}–{last} of Pamies-Vila, Mayer, Matusiak "
                    "and Chatziioannou (2024), doi.org/10.5281/zenodo.10696680, CC BY 4.0.")

# ---------------------------------------------------------------- fixed-fingering winds


def flue_card(fam, stem):
    if fam == "tin-whistle" and (args.whistle_jet or args.clare_holes):
        if args.whistle_jet:
            stem += "-fletcher-spreading-borrowed-offset-re700"
        dims = pathlib.Path(SRC).parent / "geometry/tinwhistle-clare-d-davies2006/dimensions.tsv"
        return _flue_desc(fam).lower_card(stem, clare_dimensions=dims,
                                         correct_closed_holes=args.clare_holes == "corrected")
    desc = _flue_desc(fam)
    card = desc.lower_card(stem)
    # These two attacks also have multiple ramps before their steady hold.
    # Use the measured hold, even when a pressure break starts with silence.
    reference = {"flute-d4-forced-jet-momentum-jet-noise-re700": "flute-d4",
                 "organ-principal-forced-short-fletcher-spreading-fletcher-offset": "organ-principal-rise"}
    if stem in reference:
        card, _ = jet_reference(card, desc.lower_card(reference[stem]))
    return card


def curved_edge(card: str) -> str:
    # Onogi et al. (2021), Table 1. Incidence to the window projects
    # its rim. Leave the centre offset and the player's motion alone.
    lines = card.splitlines()
    lines.insert(row(lines, "jet_length_domain")[0], f"jet_edge ellipse {math.radians(39)}")
    return "\n".join(lines) + "\n"


def wind_run(stem, base, breaths, flags=(), *, duration_s=None):
    return wind_job(stem, wind_phrase(base, breaths, duration_s=duration_s), flags)


def pressure_pair(fam, note, base, first, second, flags=(), *, duration_s=None, long_break=False):
    # By default the onset stream pauses with the jet. During a paired
    # rest it must reach the same draw at the shared second attack.
    matched_onset = False
    if base.startswith("frankensim-flue-performance-v1\n"):
        lines = base.splitlines()
        index, jet = row(lines, "jet")
        if float(jet[2]) > 0:
            matched_onset = True
            if len(jet) == 5:
                lines[index] += " sample-clock"
                base = "\n".join(lines) + "\n"
            elif jet[5:] != ["sample-clock"]:
                raise ValueError("unexpected onset clock for paired flue gestures")
    stem = f"{fam}/pressure" + ("-long" if long_break else "")
    pair = wind_run(stem, base, [first, second], flags, duration_s=duration_s)
    rest = wind_run(stem + "-rest", base, [second], flags, duration_s=duration_s)
    start, release = first
    entry, stop = second
    phrase = dict(
        family=fam, kind="pressure-change", title=f"{note} after a {'long ' if long_break else ''}pressure break or rest",
        native=pair, rest=rest, start_s=start, entry_s=entry,
        seq=[(note, round(release - start, 6)), (note, round(stop - entry, 6))],
        how=f"One simulation per clip with fixed geometry. Supply pressure rises at {start:g} s and starts falling at {release:g} s "
            f"in the first clip and stays at zero through the opening rest in the other. "
            f"Both repeat the same pressure rise at {entry:g} s. The sound decays freely after shutoff."
            + (" The tongue lifts only once, during the opening gesture in both clips." if fam == "clarinet" else ""))
    if matched_onset:
        phrase["how"] += " The onset disturbance uses the same random draws at the second attack, even after a rest."
    if "\njet_response forced-bickley " in base:
        phrase["how"] += (" When the air jet stops, this model freezes the jet's history while the tube keeps ringing. "
                          "Even after a quiet pause, the next attack can reflect that approximation.")
    plan[f"{fam}/pressure-change" + ("-long" if long_break else "")] = phrase
    return phrase


# Use the two opening beats of the whistle melody as a common pressure exercise.
for fam, stem, note in [
    ("tin-whistle", "tin-whistle-fs5", "F#5"),
    ("pan-pipes", "pan-pipes-d3", "D3"),
    ("organ", "organ-principal-forced-short-fletcher-spreading-fletcher-offset", "B4"),
    ("flute", "flute-d4-forced-jet-momentum-jet-noise-re700", "D4"),
]:
    if fam != "tin-whistle" or not args.whistle_jet:
        pressure_pair(fam, note, flue_card(fam, stem), (0, 0.46), (0.50, 0.96), duration_s=1.26)

def jet_pair(fam, note, breath, flags=(), *, suffix="", supply="Pressure falls at 0.96 s."):
    # Reuse the prescribed turns from flue-embouchure.performance after the attack.
    moving = jet_angle(breath, [(.4, .02, .03), (.545, .02, -.02), (.745, .01, 0)])
    key = f"{fam}/jet-angle{suffix}"
    plan[key] = dict(
        family=fam, kind="jet-angle", title=f"{note} with a moving or fixed air jet",
        native=wind_job(key, moving, flags), fixed=wind_job(key + "-fixed", breath, flags), seq=[],
        how="Both clips use the same breath and tube. The jet starts turning "
            "toward +0.03 rad at 0.40 s, toward −0.02 rad at 0.545 s and back to centre at 0.745 s. "
            "These are prescribed angles. The lip opening stays fixed. " + supply)


for fam, stem, note in [
    ("flute", "flute-d4-forced-jet-momentum-jet-noise-re700", "D4"),
    ("pan-pipes", "pan-pipes-d3-forced-jet-spreading-half-width-offset-re700-swing-limit-exact-viscothermal-closed-end", "D3"),
]:
    if fam != "flute" or not args.gas_packs:
        jet_pair(fam, note, wind_phrase(flue_card(fam, stem), [(0, .96)], duration_s=1.26))

# Move only the preceding breath. The destination and the breath-noise stream
# stay on the same sample in all three runs, including the shared rest control.
def matched_breaks(fam, stem, note):
    card = flue_card(fam, stem).splitlines()
    row(card, "jet_noise")
    jet_index, jet = row(card, "jet")
    jet[2] = "0"  # retain the breath noise, mute the separate authored onset perturbation
    card[jet_index] = " ".join(jet)
    for first, long_break in [((1.25, 1.71), False), ((0, 0.46), True)]:
        phrase = pressure_pair(fam, note, "\n".join(card) + "\n", first, (1.75, 2.21),
                               duration_s=2.5, long_break=long_break)
        phrase["how"] += (" Both clips use the same breath-noise stream at the final attack. "
                          "The separate jet disturbance is off.")


matched_breaks("recorder", "recorder-bb1-held", "Bb4")
if args.whistle_jet:
    matched_breaks("tin-whistle", "tin-whistle-fs5", "F#5")

if args.recorder_cycles:
    recorder_cycles()

plan["organ/pressure-change"]["how"] += (
    " This pipe uses the measured 360 Pa supply rise. Its jet spreading and labium offset are experimental, "
    "borrowed from Fletcher’s measurements on another pipe.")

if args.gas_packs:
    gas = []
    for species in ("N2", "O2", "Ar", "CO2", "H2O"):
        gas.append("--gas-component")
        for prop in ("species", "nasa9", "transport"):
            gas.append(str((args.gas_packs / f"{species}.{prop}.pack").resolve(strict=True)))
    gas.extend(["--gas-water", "H2O", "--gas-phase", "frozen"])
    # The printed flute cards use the five-species bore gas and their own exterior.
    flute_holds = {}
    width_starts = {"G4": ("G4",), "A5": ("A5", "A4")} if args.flute_width else {}
    for note, attack in [("D4", "the player's D4 attack"), ("G4", "a scaled D4 attack"),
                         ("A5", "a 50 ms ramp")]:
        stem = f"flute-{note.lower()}"
        bore = stem + "-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss"
        if note != "A5":
            bore += "-outlet-mutual"
        moving, held, pressure, start, stop = flute_pressure_pair(
            flue_card("flute", bore + "-opening-losses"), flue_card("flute", stem))
        breath_key = f"flute/breath-{note.lower()}"
        flute_holds[note] = held
        plan[breath_key] = dict(
            family="flute", kind="breath-motion", title=f"{note} with moving or steady breath pressure",
            native=wind_job(breath_key, moving, gas), control=wind_job(breath_key + "-held", held, gas),
            seq=[(note, stop)], start_s=0,
            how=f"Both runs use the Pearl PF-661 bore, the same fingering and {attack}. "
                f"Both jets use {pressure:g} Pa as their reference. From {start:.3f} s one breath "
                f"follows the pressure contour while the other holds at {pressure:g} Pa. "
                f"Pressure falls at {stop:g} s in both. The tube rings freely. "
                "The pressure curve uses readings from de la Cuadra (2005, Fig. 3.4) and continues "
                "with modeled fluctuations after the published trace ends.")
        # Reuse this pitch's moving-breath render as its fixed-angle control.
        jet_pair("flute", note, moving, gas, suffix="" if note == "D4" else f"-{note.lower()}",
                 supply=f"Both use the Pearl PF-661 and the same {note} breath, including its modeled continuation. "
                        f"Pressure falls at {stop:g} s.")
        for start_note in width_starts.get(note, ()):
            path = pathlib.Path(SRC) / "players/flute-controls-delacuadra-2005-fig3-4-reads.tsv"
            other, takes = flute_octave(held, start_note, path.read_text(), vary_width=True)
            key = f"flute/width-{start_note.lower()}"
            plan[key] = dict(
                family="flute", kind="jet-width", title=f"{start_note} to {other} and back · lip opening",
                native=wind_job(key, takes["moving"], gas, keep_clock=True),
                control=wind_job(key + "-fixed", takes["fixed"], gas, keep_clock=True),
                seq=[], audition_notes=[start_note, other],
                how="Both takes change pressure and lip distance together at 0.65 and 1.55 s. "
                    "Only the first also changes the width of the jet. Both sample the controls at 24 kHz. "
                    "The endpoints come from separate "
                    "notes in de la Cuadra (2005, Fig. 3.4). The timing is prescribed. Both hold the same "
                    "lip height, fingering, window and coverage throughout. "
                    f"The contraction area and estimated lip coverage stay at {start_note} settings.")
        if note == "G4" and (args.flute_octaves or args.flute_height or args.flute_aim
                             or args.flute_repeat or args.flute_coupling):
            trace = (pathlib.Path(SRC) / "players/flute-g-octave-delacuadra-2008-fig6-reads.tsv").read_text()
            pressure_reads = (pathlib.Path(SRC) / "players/flute-g-octave-delacuadra-2008-fig6-pressure.txt").read_text()
            areas = (pathlib.Path(SRC) / "players/flute-g-octave-delacuadra-2005-fig3-6-area.tsv").read_text()
            if args.flute_repeat:
                again, cold = flute_played_octave(held, trace, pressure_reads=pressure_reads,
                                                  area_reads=areas, sheet_area="measured", repeat=True)
                key = "flute/repeat-g"
                plan[key] = dict(
                    family="flute", kind="jet-width", title="G4 to G5 · attack after a sounding octave or rest",
                    native=wind_job(key, again, gas, keep_clock=True),
                    control=wind_job(key + "-rest", cold, gas, keep_clock=True),
                    seq=[], timing="repeat", audition_notes=["G4", "G5"],
                    how="Both takes use identical pressure from 2.075 s onward, the same moving lips and "
                        "the same noise draws at each step. Only the first blows during the opening octave. "
                        "The 48 ms break approximates the pressure gap in de la Cuadra (2008 Fig. 6). "
                        "This experiment repeats G on one fingering. The player came from F5. "
                        "Iowa notes are separate performances.")
                fall = (pathlib.Path(SRC) / "players/flute-g-entry-delacuadra-2008-fig6-pressure.txt").read_text()
                carried, shut = flute_played_octave(held, trace, pressure_reads=pressure_reads,
                    area_reads=areas, sheet_area="measured", repeat=True, entry_reads=fall)
                key = "flute/entry-g"
                plan[key] = dict(
                    family="flute", kind="jet-width", title="G4 to G5 · trailing breath or closed gap",
                    native=wind_job(key, carried, gas, keep_clock=True),
                    control=wind_job(key + "-shut", shut, gas, keep_clock=True),
                    seq=[], timing="entry", audition_notes=["G4", "G5"],
                    how="Both play the first octave and follow the pressure fall before G in de la Cuadra "
                        "(2008 Fig. 6). One keeps the last eleven readings near the graph floor. "
                        "The other closes for 44 ms. Listen for a change in the next attack at 2.075 s. "
                        "Both keep the G fingering, even though the player's preceding note was F5. "
                        "The Iowa notes are separate performances.")
                if args.flute_coupling:
                    original = plan[key]
                    key = "flute/entry-strip"
                    air = curved_edge(flute_strip_loss(carried))
                    gap = curved_edge(flute_strip_loss(shut))
                    plan[key] = dict(
                        original, title=original["title"] + " (curved edge, exposed strip)",
                        native=wind_job(key, air, gas, keep_clock=True),
                        control=wind_job(key + "-shut", gap, gas, keep_clock=True),
                        how="Both use the estimated elliptical rim at 39° (Onogi et al. 2021 Table 1) "
                            "and apply contraction at the exposed strip. " + original["how"])
                    for suffix, card, side, pause in (("air", air, "native", "trailing breath"),
                                                      ("gap", gap, "control", "closed gap")):
                        name = f"flute/feedback-{suffix}"
                        acoustic = flute_acoustic_feedback(card)
                        plan[name] = dict(
                            original, timing="feedback", title=f"G4 to G5 · jet feedback after a {pause}",
                            native=wind_job(name, acoustic, gas, keep_clock=True),
                            control=plan[key][side],
                            how=f"Both repeat the octave after a {pause} on the same G fingering. "
                                "Both use a curved edge and contraction at the exposed strip. One lets the full "
                                "mouth flow bend the jet. The other subtracts an estimate of steady flow based "
                                "on sound travel to the nearest open hole. The breath, lips and noise draws "
                                "match. The Iowa recordings are separate notes.")
                        profile = f"flute/rim-drive-{suffix}"
                        if acoustic.count("\nmomentum_drive 1\n") != 1:
                            raise ValueError("expected the PF-661 lumped drive as the curved rim control")
                        integrated = acoustic.replace("\nmomentum_drive 1\n", "\nmomentum_drive bickley-profile\n")
                        plan[profile] = dict(
                            original, timing="rim-drive", title=f"G4 to G5 · curved rim momentum after a {pause}",
                            native=wind_job(profile, integrated, gas, keep_clock=True),
                            control=plan[name]["native"],
                            how=f"Both play the octave twice with a {pause}. The rim cuts the jet at different "
                                "depths across its width. Profile integrates the momentum of each strip using "
                                "its local speed. Lumped uses one speed for the whole flow. Both feed back "
                                "the acoustic velocity and use the same player. Iowa notes are separate recordings.")
            if args.flute_aim:
                # Onogi, Yokoyama & Iida (2021), Table 1 and discussion of Fig. 18.
                for name, ratio, source in (("line", 0.24, "player reference line"),
                                            ("outside", 0.34, "39° rig estimate"),
                                            ("inside", -0.26, "50° rig estimate")):
                    aimed, fixed = flute_played_octave(held, trace, pressure_reads=pressure_reads,
                                                       area_reads=areas, sheet_area="measured", aim_ratio=ratio)
                    key = f"flute/aim-{name}"
                    plan[key] = dict(
                        family="flute", kind="jet-width", title=f"G4 to G5 · jet aim, {source}",
                        native=wind_job(key, aimed, gas, keep_clock=True),
                        control=wind_job("flute/aim-card", fixed, gas, keep_clock=True),
                        seq=[], timing="aim", audition_notes=["G4", "G5"],
                        how=f"The jet passes the edge at {ratio:+.2f} slit heights (positive outside). "
                            "Compare a fixed 0.29 mm outside offset. Both follow the same breath, travel, "
                            "height and opening at 16 kHz from de la Cuadra (2005 Fig. 3.6 and 2008 Fig. 6). "
                            "The offset comes from a separate headjoint study (Onogi et al. 2021). "
                            "The 50° rig setting tests inward deflection. Iowa notes are separate performances.")
            if args.flute_height:
                for mode, opening in (("measured", "the measured area"), ("fixed", "a constant 4.54 mm² area")):
                    moving, fixed = flute_played_octave(held, trace, pressure_reads=pressure_reads,
                                                       area_reads=areas, sheet_area=mode)
                    key = f"flute/sheet-{mode}"
                    plan[key] = dict(
                        family="flute", kind="jet-width", title=f"G4 to G5 · slit height at {opening}",
                        native=wind_job(key, moving, gas, keep_clock=True),
                        control=wind_job(key + "-held", fixed, gas, keep_clock=True),
                        seq=[], timing="sheet", audition_notes=["G4", "G5"],
                        how=f"Both follow the same breath and lip distance at {opening}. One follows the height "
                            "trace and the other holds 0.778 mm. Width follows area divided by height. "
                            "The jet travels and spreads at the new scale with the reference Reynolds number "
                            "held fixed. Readings from de la Cuadra (2005 Fig. 3.6 and 2008 Fig. 6). "
                            "Iowa notes are separate performances.")
            if args.flute_coupling:
                profile, lumped, *_ = flute_momentum_pair(held)
                runs = {}
                for drive, base in (("lumped", lumped), ("profile", profile)):
                    moving, _ = flute_played_octave(base, trace, pressure_reads=pressure_reads,
                                                     area_reads=areas, sheet_area="measured")
                    if drive == "lumped":
                        arc = curved_edge(moving)
                    for loss, card in (("jet", moving), ("strip", flute_strip_loss(moving))):
                        stem = "sheet-measured" if (drive, loss) == ("lumped", "jet") else f"{drive}-{loss}"
                        runs[drive, loss] = wind_job(f"flute/{stem}", card, gas, keep_clock=True)
                for key, loss, area, card in (("flute/edge-g", "jet", "jet opening", arc),
                                              ("flute/edge-strip", "strip", "exposed strip", flute_strip_loss(arc))):
                    plan[key] = dict(
                        family="flute", kind="jet-width", title=f"G4 to G5 · curved or straight edge ({area})",
                        native=wind_job(key, card, gas, keep_clock=True), control=runs["lumped", loss],
                        seq=[], timing="edge", audition_notes=["G4", "G5"],
                        how=f"Both use the {area} for contraction and the same breath, lips and centre offset. "
                            "One splits the jet across an ellipse inside the 10 × 12 mm mouth rectangle, "
                            "using the 39° incidence from Onogi et al. (2021 Table 1). The other splits it "
                            "across a straight line. The ellipse is an estimate. All parts of the jet still "
                            "share one travel time. Iowa notes are separate performances.")
                for variable, held_law, a, b in (
                        ("drive", "jet opening", ("profile", "jet"), ("lumped", "jet")),
                        ("drive", "exposed strip", ("profile", "strip"), ("lumped", "strip")),
                        ("loss", "lumped momentum", ("lumped", "strip"), ("lumped", "jet")),
                        ("loss", "integrated momentum", ("profile", "strip"), ("profile", "jet"))):
                    what = "momentum at fixed loss area" if variable == "drive" else "loss area at fixed drive"
                    key = f"flute/{variable}-octave-{a[1] if variable == 'drive' else a[0]}"
                    plan[key] = dict(
                        family="flute", kind="jet-width", title=f"G4 to G5 · {what} ({held_law})",
                        native=runs[a], control=runs[b], seq=[], timing=variable, audition_notes=["G4", "G5"],
                        how="The same moving slit, breath and lip distance drive both takes at 24 kHz. "
                            "Profile integrates momentum across the jet. Lumped uses one speed. "
                            "The loss area is either the initial jet opening or the exposed window strip. "
                            "Both use the same contraction coefficient borrowed from a recorder. "
                            "Iowa notes are separate performances.")
        if args.flute_octaves and note in ("G4", "A5"):
            if note == "G4":
                common = ("Pressure and lip distance come from approximate readings of de la Cuadra et al. "
                          "(2008, Fig. 6). The PF-661 fingering, slit width and lip coverage stay fixed. "
                          "The breath ends at 2.027 s. The Iowa notes are separate performances.")
                for stem, height in (("played", "0.98"), ("height", "0.78")):
                    played, fixed = flute_played_octave(held, trace, measured_height=stem == "height")
                    key = f"flute/{stem}-g4"
                    plan[key] = dict(
                        family="flute", kind="jet-length", title=f"G4 to G5 · lip travel at {height} mm height",
                        native=wind_job(key, played, gas), control=wind_job(key + "-fixed", fixed, gas),
                        seq=[], timing="played", audition_notes=["G4", "G5"],
                        how=f"Both take the same breath at a constant slit height of {height} mm. "
                            "One follows the player's lip distance. The other holds it at 7.10 mm. " + common)
                    detailed, _ = flute_played_octave(held, trace, measured_height=stem == "height",
                                                       pressure_reads=pressure_reads)
                    detail = f"flute/breath-{stem}"
                    plan[detail] = dict(
                        family="flute", kind="jet-length", title=f"G4 to G5 · breath detail at {height} mm height",
                        native=wind_job(detail, detailed, gas), control=plan[key]["native"],
                        seq=[], timing="pressure", audition_notes=["G4", "G5"],
                        how=f"Both use the same lip travel and a {height} mm opening. Compare pressure readings "
                            "every 4 ms with pressure averaged over each video frame. " + common)
                    moving, constant = flute_played_octave(held, trace, measured_height=stem == "height",
                                                           pressure_reads=pressure_reads, area_reads=areas)
                    area = f"flute/area-{stem}"
                    plan[area] = dict(
                        family="flute", kind="jet-width", title=f"G4 to G5 · lip area at {height} mm height",
                        native=wind_job(area, moving, gas, keep_clock=True),
                        control=wind_job(area + "-fixed", constant, gas, keep_clock=True),
                        seq=[], timing="area", audition_notes=["G4", "G5"],
                        how="Both follow the same measured pressure and lip travel (de la Cuadra et al., 2008, Fig. 6). "
                            "One follows the lip area in de la Cuadra (2005, Fig. 3.6). The other holds the low G "
                            f"median of 4.54 mm². Dividing by a fixed {height} mm height gives the jet width. "
                            "The tube and lip coverage stay fixed. Iowa notes are separate performances.")
                plan["flute/shape-g4"] = dict(
                    family="flute", kind="jet-width", title="G4 to G5 · same area, different slit shapes",
                    native=plan["flute/area-height"]["native"], control=plan["flute/area-played"]["native"],
                    seq=[], timing="shape", audition_notes=["G4", "G5"],
                    how="Both takes follow the same lip area (de la Cuadra, 2005, Fig. 3.6), pressure and jet length "
                        "(2008, Fig. 6). At 0.78 mm height the sheet is wider than at 0.98 mm. The bore, window and "
                        "offset stay fixed. Both heights are constant. Iowa notes are separate performances.")
                plan["flute/slit-g4"] = dict(
                    family="flute", kind="jet-length", title="G4 to G5 · two lip openings",
                    native=plan["flute/height-g4"]["native"], control=plan["flute/played-g4"]["native"],
                    seq=[], timing="height", audition_notes=["G4", "G5"],
                    how="Both follow the same pressure and lip travel. The slit height stays at either "
                        "the 0.78 mm median of the player's low G or the card's 0.98 mm. " + common)
            path = pathlib.Path(SRC) / "players/flute-controls-delacuadra-2005-fig3-4-reads.tsv"
            readings = path.read_text()
            other, takes = flute_octave(held, note, readings)
            stem = f"flute/octave-{note.lower()}"
            together = wind_job(stem, takes["together"], gas)
            for timing in ("early", "late"):
                key = f"{stem}-{timing}"
                plan[key] = dict(
                    family="flute", kind="jet-length", title=f"{note} to {other} and back · lips {timing}",
                    native=together, control=wind_job(key, takes[timing], gas), seq=[], timing=timing,
                    audition_notes=[note, other],
                    how=f"The {note} fingering stays fixed. Breath pressure changes at 0.65 s and 1.55 s. "
                        f"The lip-to-edge distance changes with the breath or 200 ms {timing}. "
                        "The pressure and distance endpoints come from de la Cuadra (2005, Fig. 3.4). "
                        "The timing is prescribed. Lip opening and coverage stay fixed. Listen for whether "
                        "the jet reaches the other register and comes back.")
            low = "A4" if note == "A5" else note
            high, down = flute_register_return(held, low, readings)
            key = f"flute/return-{low.lower()}"
            plan[key] = dict(
                family="flute", kind="jet-length", title=f"Returning to {low} from {high}",
                native=wind_job(key, down["reach"], gas, keep_clock=True),
                control=wind_job(key + "-direct", down["press"], gas, keep_clock=True),
                seq=[], timing="return", audition_notes=[low, high],
                how=f"Both rise from {low} at 0.65 s. Both ease to 332 Pa at 1.65 s and restore "
                    f"the original {low} controls by 1.95 s. One extends the jet to 7.50 mm during "
                    "the dip. The other goes straight to the starting distance. Pressure and width "
                    "are identical. These are prescribed movements between separate readings in "
                    "de la Cuadra (2005, Fig. 3.4). The dip borrows D4 pressure and distance. "
                    "Fingering, jet height, coverage and contraction geometry stay fixed.")
            if low == "G4":
                # Fletcher (1975), Eq. 1, median blowing pressure in mbar
                # at D4. Keep the previous D4 distance and both ramps.
                dip = round(100 * 0.008 * 293.66, 1)
                _, softer = flute_register_return(held, low, readings, dip_pa=dip)
                soft = key + "-soft"
                plan[soft] = dict(
                    plan[key], title="G5 back to G4 on a softer breath",
                    native=wind_job(soft, softer["reach"], gas, keep_clock=True),
                    control=wind_job(soft + "-direct", softer["press"], gas, keep_clock=True),
                    how=f"From 1.55 s both ease to {dip:g} Pa, the median D4 pressure from Fletcher "
                        "(1975, Eq. 1). One stretches the jet to 7.50 mm. The other goes directly to "
                        "6.25 mm. At 1.95 s both are back at 438 Pa and 6.25 mm. Listen for which "
                        "register persists. The lip positions come from de la Cuadra (2005, Fig. 3.4). "
                        "This slur combines different players' data with prescribed timing.")
        if (args.flute_release or args.flute_motion or args.flute_vibrato) and note == "A5":
            path = pathlib.Path(SRC) / "players/flute-a5-release-delacuadra-2005-fig3-4-reads.tsv"
            printed, quick, at = flute_release_pair(moving, path.read_text())
            points = (pathlib.Path(SRC) / "players/flute-controls-delacuadra-2005-fig3-4-reads.tsv").read_text()
            if args.flute_release or args.flute_motion:
                shaped, short, release_at = flute_a4_release(held, flute_holds["D4"], points, printed)
            if args.flute_vibrato:
                long_a4, _, _ = flute_a4_release(held, flute_holds["D4"], points, printed, long_jet=True)
        if args.flute_release and note == "A5":
            plan["flute/release-a5"] = dict(
                family="flute", kind="breath-release", title="A5 as the player stops blowing",
                native=wind_job("flute/release-a5", printed, gas),
                control=wind_job("flute/release-a5-quick", quick, gas),
                seq=[(note, at)], start_s=0,
                how=f"Both use the same 50 ms attack and player pressure until {at:.3f} s. "
                    "One continues through the last four columns of de la Cuadra (2005, Fig. 3.4), "
                    "about 23 ms per column. The other drops to zero in 10.5 ms. "
                    "Only pressure changes. Both sample it at 48 kHz and let the tube ring freely.")
            plan["flute/release-a4"] = dict(
                family="flute", kind="breath-release", title="A4 with two endings to the same breath",
                native=wind_job("flute/release-a4", shaped, gas),
                control=wind_job("flute/release-a4-quick", short, gas),
                seq=[("A4", release_at)], start_s=0,
                how=f"Both takes start with the D4 pressure rise scaled to A4, then hold until {release_at:.3f} s. "
                    "The longer ending scales the last four A5 readings to that hold. The short ramp "
                    "lasts 10.5 ms. The mouth stays fixed at the estimated A4 opening. "
                    "The controls come from separate notes in de la Cuadra (2005, Fig. 3.4). "
                    "This is an experiment in transferring a player's gestures between notes.")
        if args.flute_motion and note == "A5":
            path = pathlib.Path(SRC) / "players/flute-a4-delacuadra-2005-fig3-4-reads.tsv"
            readings = path.read_text()
            for setup, suffix, geometry in (
                ("card", "", " The jet offset stays at the card's 0.29 mm."),
                ("scaled", " · height-scaled offset", " The jet offset is 24% of the 0.98 mm slit height, "
                 "using the ratio from Onogi et al. (2021, Table 1). Listen through the final pressure rise."),
                ("distance", " · longer jet", " The median distance from the lips to the edge is 6.57 mm "
                 "from Fletcher (1975, Eq. 2). The lip movements keep their original size around that "
                 "distance. The offset stays at 0.29 mm.")):
                takes, stop_motion = flute_a4_motion(shaped, readings, geometry=setup)
                stem = "flute/motion-a4-" + ("" if setup == "card" else setup + "-")
                motion_audio = {k: wind_job(stem + k, card, gas) for k, card in takes.items()
                                if k != "level" or setup != "distance"}
                for change, first, second, title, detail in (
                    ("pressure", "breath", "level", "A4 with the player's breath", "Only pressure varies during the hold."),
                    ("lips", "both", "breath", "A4 with the player's lip motion",
                     "Both use the same pressure. Only the first varies jet length and width.")):
                    if second not in motion_audio:
                        continue
                    plan[stem + change] = dict(
                        family="flute", kind="breath-motion", player_motion=change,
                        title=title + suffix, native=motion_audio[first], control=motion_audio[second],
                        seq=[("A4", stop_motion)], start_s=0,
                        how=detail + geometry + " From 0.279 s the changing controls follow 18 A4 readings at 43 Hz "
                            "from de la Cuadra (2005, Fig. 3.4). Changes in lip geometry span just one "
                            "pixel in each plot. Lip height and window coverage stay fixed. The D4 rise "
                            "and A5 ending are scaled to the A4 hold. The Iowa recording is a separate performance.")
        if args.flute_mics:
            radius = float(row(held.splitlines(), "receiver")[1][3])
            for direction, degrees in (("head", -30), ("foot", 30)):
                mic = f"flute/mic-{note.lower()}-{direction}"
                plan[mic] = dict(
                    family="flute", kind="microphone", title=f"{note} from overhead or toward the {direction} joint",
                    native=wind_job(mic, flute_receiver(held, degrees), gas),
                    control=plan[breath_key]["control"], seq=[(note, stop)], start_s=0,
                    how=f"The same {pressure:g} Pa hold reaches two microphones {radius:g} m from the mouth. "
                        f"One sits overhead and the other 30° toward the {direction} joint. "
                        "The openings radiate into the model's infinite baffle. There are no room reflections.")
    if args.flute_drive or args.flute_loss or args.flute_offset or args.flute_vibrato:
        c5 = flue_card("flute",
            "flute-c5-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-opening-losses")
        for note, held in (flute_holds | {"C5": c5}).items():
            profile, lumped, pressure, stop = flute_momentum_pair(held)
            # Keep the card's own drive. C5 needs the same station cut and
            # explicit reference as in the jet momentum comparison.
            integrated = row(held.splitlines(), "momentum_drive")[1][1] == "bickley-profile"
            base = profile if integrated else lumped
            if note == "C5":
                flute_holds[note] = base
            if args.flute_offset:
                moving, fixed = flute_offset_pair(base)
                key = f"flute/offset-{note.lower()}"
                plan[key] = dict(
                    family="flute", kind="jet-angle", title=f"{note} across the blowing edge",
                    native=wind_job(key, moving, gas), fixed=wind_job(key + "-fixed", fixed, gas),
                    # As for the other jet turns, this is a fingering. One
                    # whole-note pitch anchor folds register jumps back down.
                    seq=[], jet_offset=True,
                    how=f"Both takes hold {pressure:g} Pa after the attack. From 0.40 s the jet turns "
                        "outward, then crosses the edge and returns by 1.70 s. Listen to the change "
                        "of tone at steady breath and check which register remains after the turn. "
                        "The endpoints use the range reported by Onogi et al. "
                        "(2021, Table 1) relative to lip height. The timing is a prescribed gesture.")
            if args.flute_loss:
                key = f"flute/loss-{note.lower()}"
                control = f"flute/drive-{note.lower()}" + ("" if integrated else "-lumped")
                plan[key] = dict(
                    family="flute", kind="mouth-loss", title=f"{note} with two areas for air separation",
                    native=wind_job(key, flute_strip_loss(base), gas), control=wind_job(control, base, gas),
                    seq=[(note, stop)], start_s=0,
                    how=f"Both runs hold {pressure:g} Pa until {stop:g} s. The first computes the loss from "
                        "flow through the exposed strip of the embouchure. The second uses the jet width "
                        "times the distance to the edge. Both use the same estimated recorder contraction "
                        "coefficient. The flow can change as the jet and tube respond.")
            if not args.flute_drive:
                continue
            key = f"flute/drive-{note.lower()}"
            plan[key] = dict(
                family="flute", kind="jet-drive", title=f"{note} with two models of jet momentum",
                native=wind_job(key, profile, gas), control=wind_job(key + "-lumped", lumped, gas),
                seq=[(note, stop)], start_s=0,
                how=f"Both runs hold {pressure:g} Pa until {stop:g} s. One integrates momentum across "
                    "the Bickley velocity profile. The other uses a single speed for the captured flow "
                    "with unit weight. Both use the jet width at the edge and the Fletcher swing limit. "
                    "The fingering, pressure gesture, noise seed and overhead microphone stay fixed.")
    if args.flute_vibrato:
        # Reuse the existing 48 kHz steady renders when requested by other pairs.
        for note, base in (flute_holds | {"A4": long_a4}).items():
            wave, level, release, cycles = flute_vibrato(base)
            key = f"flute/vibrato-{note.lower()}"
            geometry = (" A4 uses Fletcher’s 6.57 mm lip distance, the scaled D4 attack and the scaled A5 ending."
                        if note == "A4" else "")
            plan[key] = dict(
                family="flute", kind="breath-motion", breath_vibrato=True,
                title=f"{note} with breath vibrato or steady pressure",
                native=wind_job(key, wave, gas), control=wind_job(key + "-held", level, gas),
                seq=[(note, release)], start_s=0,
                how=f"At 0.4 s the player varies blowing pressure by ±10% for {cycles} cycles at 5 Hz "
                    f"(modeled after Fletcher, 1975). Both takes use the same PF-661 fingering, fixed lips "
                    f"and release starting at {release:.3f} s.{geometry} Pitch, loudness and tone come from "
                    "the jet and bore. Any Iowa recording plays separately.")
            if note == "A5":
                recorded = "flute/leonore-a5"
                reads = (pathlib.Path(SRC) / "players/flute-a5-vauthrin-fig8-10-pressure.txt").read_text()
                plan[recorded] = dict(
                    family="flute", kind="breath-motion", breath_vibrato=True,
                    title="A5 · the breath pulse from Léonore",
                    native=wind_job(recorded, flute_a5_vibrato(base, reads), gas), control=plan[key]["control"],
                    seq=[(note, release)], start_s=0,
                    how="At 0.40–1.75 s one take adds the changing part of a flutist’s mouth pressure "
                        "(Vauthrin 2015, Fig. 8.10, player 1, 46.59–47.94 s). Both use the PF-661’s 628 Pa "
                        "hold and fixed lips. The figure gives no mean pressure here. The player’s pitch "
                        "is never an input. The Iowa recording is a different performance.")
            if args.flute_offset:
                for direction, card in flute_vibrato_aim(wave, cycles).items():
                    aim = key + "-" + direction
                    turn = "inward" if direction == "in" else "outward"
                    plan[aim] = dict(
                        family="flute", kind="breath-motion", breath_vibrato=True, jet_offset=True,
                        title=f"{note} · jet turns {turn} as breath rises",
                        native=wind_job(aim, card, gas), control=plan[key]["native"],
                        seq=[(note, release)], start_s=0,
                        how=f"Both play {cycles} cycles of ±10% pressure at 5 Hz from 0.4 s. "
                            f"One jet turns {turn} as pressure rises. The other holds its aim.{geometry} "
                            "The turn spans the largest symmetric distance around the card’s aim inside "
                            "Onogi et al.’s (2021) offset range. The timing and direction are experimental.")
    # Lower written E3 (concert D3) from the specimen and chart in the same snapshot.
    desc = pathlib.Path(SRC).resolve()
    dest = pathlib.Path(OUT).resolve() / "clarinet"
    lower = _LAB_TOOLS.parents[2] / "data/instruments/descriptions/lower_reed_performance.py"
    subprocess.run([sys.executable, "-I", "-B", lower, desc / "clarinet/description.tsv", dest, "e3"],
                   cwd=desc.parents[2], check=True, stdout=subprocess.DEVNULL)
    base = (dest / "BbClar.mf.D3.performance").read_text()
    # Budget two attacks at the card's full 48 kHz control rate for both histories.
    limits = next(row for row in base.splitlines() if row.startswith("compile_limits "))
    base = base.replace(limits, "compile_limits " + " ".join(str(2 * int(v)) for v in limits.split()[1:]))
    pressure_pair("clarinet", "D3", base, (0.115, 0.90), (1.0, 2.45), gas)
    pressure_pair("clarinet", "D3", base, (0.115, 0.90), (2.5, 3.95), gas, duration_s=4.15, long_break=True)


WHISTLE = {"D5": "d5", "E5": "e5", "F#5": "fs5", "G5": "g5", "A5": "a5", "B5": "b5", "C#6": "cs6", "D6": "d6"}
for kind, title, seq, durs in [
    ("scale", "D major scale, up and down", list(WHISTLE) + list(WHISTLE)[-2::-1], [0.4] * 7 + [0.7] + [0.4] * 6 + [1.1]),
    ("melody", "Ode to Joy (Beethoven), first phrase",
     ["F#5", "F#5", "G5", "A5", "A5", "G5", "F#5", "E5", "D5", "D5", "E5", "F#5", "F#5", "E5", "E5"],
     [round(b * 0.5, 3) for b in ODE_BEATS])]:
    notes, t = [], 0.0
    for name, group in groupby(zip(seq, durs, strict=True), key=lambda beat: beat[0]):
        stem = f"tin-whistle-{WHISTLE[name]}"
        breaths = []
        beats = []
        elapsed = 0
        for _, dur in group:
            beat = dict(at=round(t + elapsed, 4), dur=dur, note=name)
            if elapsed:
                beat["offset_s"] = elapsed
            beats.append(beat)
            end = round(elapsed + dur, 4)
            breaths.append((elapsed, round(end - 0.04, 4)))
            elapsed = end
        suffix = "-".join(f"{stop:g}" for _, stop in breaths)
        wav = wind_run(f"tin-whistle/{stem}-d{suffix}", flue_card("tin-whistle", stem),
                       breaths, duration_s=round(breaths[-1][1] + 0.3, 4))
        notes.extend(dict(beat, wav=wav) for beat in beats)
        t += elapsed
    plan[f"tin-whistle/{kind}"] = dict(family="tin-whistle", kind=kind, title=title, notes=notes, join="tongued")
    plan[f"tin-whistle/{kind}"]["how"] = (
        ("Repeated notes share one simulation. " if kind == "melody" else "") +
        "Pressure starts to fall 40 ms before each new attack. "
        "Each change of fingering joins separate simulations with a 30 ms fade.")

for phrase in plan.values():
    if phrase["family"] != "tin-whistle":
        continue
    phrase["how"] += (
        " This experimental whistle uses the Clare tube wall, jet spreading, breath noise and a labium offset borrowed from a recorder."
        if args.whistle_jet else " This whistle uses a centred jet without added breath noise.")
    if args.clare_holes:
        phrase["how"] += (
            " Closed holes include matching volume and series length corrections."
            if args.clare_holes == "corrected" else " Closed holes use the measured wall thickness alone.")

PIPES = ["D3", "G3", "D4", "G4", "B4"]
notes, t = [], 0.0
for name, d in zip(PIPES + PIPES[-2::-1], [0.6] * 4 + [0.9] + [0.6] * 3 + [1.3], strict=True):
    stem = f"pan-pipes-{name.lower()}"
    stop = round(d - 0.05, 3)
    wav = wind_run(f"pan-pipes/{stem}-d{stop:g}", flue_card("pan-pipes", stem),
                   [(0, stop)], duration_s=round(stop + 0.3, 3))
    notes.append(dict(wav=wav, at=round(t, 4), dur=d, note=name))
    t += d
plan["pan-pipes/arpeggio"] = dict(family="pan-pipes", kind="arpeggio", title="G major arpeggio across five tubes, up and down",
                                  notes=notes, join="tongued")

# ---------------------------------------------------------------- voice

# Vibrato, on these sung phrases only: the graded straight-tone cards carry none. It is a cricothyroid tension gesture on
# the fold (`tension_modulation <rate_hz> <amplitude>`: all three fold stiffnesses scaled by 1 + a sin(2 pi r t)). Rate and
# extent are the means of 50 professional singers: 5.9 Hz, and +-69.5 cents (half their mean max-min f0 of 139 cents;
# Prame's 1997 mean of 71 cents is quoted in the same paper) from Larrouy-Maestri, Magis and Morsomme 2014, J Voice,
# doi:10.1016/j.jvoice.2013.10.019. The amplitude is derived from the model's own measured exponent, not fitted: the ten
# phrase cards were rendered at 0.082 (music_render at 1b45708e0), n_i = (2^(E_i/1200) - 1)/0.082 per card, mean n = 0.344
# with no exclusions, so a = (2^(69.5/1200) - 1)/0.344 = 0.119, rendered once and not iterated. Measured at 0.119: +-71 cents
# on average, 55 to 89 by vowel, because each vowel's tract loads the fold differently.
VIBRATO_HZ = 5.9
VIBRATO = [
    "# VIBRATO (sung phrases only): tension_modulation <rate_hz> <amplitude>, a cricothyroid gesture on the fold.",
    "#   5.9 Hz and +-69.5 cents: the means of 50 professional singers, Larrouy-Maestri, Magis and Morsomme 2014, J Voice,",
    "#   doi:10.1016/j.jvoice.2013.10.019 (Prame 1997's mean extent, 71 cents, is quoted there). Amplitude a = (2^(69.5/1200) - 1)",
    "#   / 0.344 = 0.119, from the mean exponent measured on the ten phrase cards at 0.082: derived, not fitted.",
    f"tension_modulation {VIBRATO_HZ} 0.119",
]
VOICE_HOW = ("Each vowel is its own render (tract shape and fold settings are fixed within a render); consecutive "
             "vowels are joined with 80 ms crossfades, the later vowel entering after its own onset. The fold's "
             "tension is modulated at 5.9 Hz by +-11.9 %, derived from the model's own response to give the vibrato "
             "rate and extent (+-69.5 cents) of 50 professional singers (Larrouy-Maestri, Magis and Morsomme 2014). "
             "Measured on these renders, the pitch swings by +-71 cents on average (55 to 89 by vowel). "
             "The pitch shown for each note is its mean frequency over whole vibrato cycles, once the note has "
             "settled, since one reading across a swing does not find its centre. "
             "The graded straight-tone notes carry no vibrato.")


def voice_note(stem, dur):
    base = _voice_desc().lower_card(stem).splitlines()
    out, done = [], False
    pressure = max((l.split()[2] for l in base if l.startswith("subglottal ")), key=float)
    # the card's own rise: when its schedule first reaches the plateau (150 ms, Fant and Kruckenberg 2005; d5a4816a0)
    rise = next(l.split()[1] for l in base if l.startswith("subglottal ") and l.split()[2] == pressure)
    for l in base:
        if l.startswith("audio "):
            a = l.split()
            out.append(f"audio {a[1]} {round((dur + 0.25) * 48000)} {a[3]}")
        elif l.startswith("subglottal "):
            if not done:
                out += ["subglottal 0 0", f"subglottal {rise} {pressure}",
                        f"subglottal {dec(dur - 0.1)} {pressure}", f"subglottal {dec(dur)} 0"]
                done = True
        else:
            out.append(l)
    out += VIBRATO
    name = f"voice/{stem}-d{dur:g}.performance"
    write(f"{OUT}/{name}", out)
    return name


for pitch in ["C3", "C4"]:
    notes, t = [], 0.0
    for v in "aeiou":
        d = 0.9 if v != "u" else 1.4
        # The cards voice/render.sh grades: the cited yielding wall, at the 192 kHz clock except /a/ (render.sh header).
        card = voice_note(f"story2008-{v}-{pitch}-flanagan" + ("" if v == "a" else "-r4"), d + 0.15)
        wav = card.replace(".performance", ".wav")
        job(f"voice {wav} {card}")
        notes.append(dict(wav=wav, at=round(t, 4), dur=d, note=f"/{v}/ {pitch}"))
        t += d
    plan[f"voice/vowels-{pitch}"] = dict(family="voice", kind="vowels", title=f"Five vowels on {pitch}",
                                         notes=notes, join="legato", how=VOICE_HOW, vibrato_hz=VIBRATO_HZ)

# ---------------------------------------------------------------- lip valves: one render per phrase
def lip_holds(fam, notes):
    """Each held note's (pre-stress, attack Pa, sustain Pa), read from the HOLDS default of the family's render.sh: one
    `pre-stress:attack-Pa:sustain-Pa` per hold, in the order of `notes`. A copy kept here went stale once (render.sh
    retuned F4, Bb4 and D5 after the reflection moved to the junction's own sample; the phrases kept 1.42, 1.9, 2.42
    and played 30-40 cents sharp of the holds), so the phrases read the graded holds' embouchure itself."""
    found = re.findall(r'^HOLDS=\$\{HOLDS-"([^"]*)"\}$', "\n".join(read(f"{SRC}/{fam}/render.sh")), re.M)
    if len(found) != 1:
        sys.exit(f"{fam}/render.sh: expected one HOLDS default, found {len(found)}")
    holds = [h.split(":") for h in found[0].split()]
    if len(holds) != len(notes) or any(len(h) != 3 for h in holds):
        sys.exit(f"{fam}/render.sh: HOLDS {found[0]!r} is not one pre-stress:attack:sustain per note of {notes}")
    return {n: tuple(map(float, hold)) for n, hold in zip(notes, holds)}


LIP = {
    "trumpet": dict(head="trumpet-open.head", rate=32000,
                    t=lip_holds("trumpet", ["Bb3", "F4", "Bb4", "D5"])),
}


def lip_phrase(fam, name, seq, tongued, *, rest_first=False, pause_s=0):
    L = LIP[fam]
    head = read(f"{SRC}/{fam}/{L['head']}")
    pres, lip, t = [], [], 0.25
    first = L["t"][seq[0][0]][0]
    for k, (note, d) in enumerate(seq):
        tension, attack, sustain = L["t"][note]
        if k:
            lip.append(f"event\t{e(t - 0.03)}\t3e-2\tmultiplier\t{e(tension)}")
        # Keep the embouchure motion in the unblown control. Only omit the
        # first pressure pulse and its return to zero.
        if (k == 0 and not rest_first) or (k > 0 and tongued):
            pres.append(f"event\t{e(t)}\t2e-2\tpressure-pa\t{e(attack)}")
            if tongued and d > 0.4:
                pres.append(f"event\t{e(t + min(0.25, d / 3))}\t1.5e-1\tpressure-pa\t{e(sustain)}")
            if tongued and k + 1 < len(seq):
                pres.append(f"event\t{e(t + d - 0.05)}\t3e-2\tpressure-pa\t0e0")
        t += d
        if k == 0:
            t += pause_s
    pres.append(f"event\t{e(t)}\t6e-2\tpressure-pa\t0e0")
    lines = ["frankensim-lip-performance-v1", f"audio {L['rate']} {round(L['rate'] * (t + 0.8))}"] + head + [
        "schedule", "frankensim-gesture-schedule-v1", "control_rate_hz\t700", "tracks\t2",
        "track\tblow\tblowing-pressure", "initial\tpressure-pa\t0e0", f"events\t{len(pres)}"] + pres + [
        "track\tlip\tpre-stress", f"initial\tmultiplier\t{e(first)}", f"events\t{len(lip)}"] + lip
    card = f"{fam}/{name}.performance"
    write(f"{OUT}/{card}", lines)
    wav = card.replace(".performance", ".wav")
    job(f"lip {wav} {card}")
    return wav


fan = [("F4", .45), ("Bb4", .45), ("D5", .45), ("Bb4", .45), ("F4", .45), ("Bb4", .45), ("D5", 1.2),
       ("D5", .45), ("Bb4", .45), ("F4", .45), ("Bb3", 1.6)]
plan["trumpet/fanfare"] = dict(family="trumpet", kind="melody", title="Bugle fanfare on the open notes, tongued",
                               native=lip_phrase("trumpet", "fanfare", fan, True), seq=fan)
slur = [("Bb3", .8), ("F4", .8), ("Bb4", .8), ("D5", 1.2), ("Bb4", .8), ("F4", .8), ("Bb3", 1.4)]
plan["trumpet/slur"] = dict(family="trumpet", kind="slur", title="Lip slur through the open notes, one breath",
                            native=lip_phrase("trumpet", "slur", slur, False), seq=slur)

interval = [("F4", .8), ("Bb4", .8)]
for suffix, pause in [("", 0), ("-long", 1.45)]:
    entry = .25 + interval[0][1] + pause
    plan[f"trumpet/pressure-change{suffix}"] = dict(
        family="trumpet", kind="pressure-change", title="Bb4 after F4 or rest" + (" · long break" if pause else ""),
        native=lip_phrase("trumpet", "pressure" + suffix, interval, True, pause_s=pause),
        rest=lip_phrase("trumpet", "pressure" + suffix + "-rest", interval, True, rest_first=True, pause_s=pause),
        start_s=.25, entry_s=entry, seq=[("F4", .75), interval[1]],
        how="One open trumpet per clip. In the first, pressure falls from the F4 hold at 1 s. "
            f"In the other it stays at zero. Both tighten the lips from {entry - .03:g} s and attack Bb4 at {entry:g} s. "
            "The simulation carries the state of the lips and air column through the change.")

# ---------------------------------------------------------------- rows cut from the playable-today holds
# (each family's committed descriptions rendered at one origin snapshot, copied into OUT/playable/<family>/: first
# ts1 mb-scales at eaf6e6539, now trj /data/tmp/mb-phrases/playable6 at d49a124c2, the guitar by its own render.sh)
CLAR = ["D3", "Eb3", "F3", "G3", "Ab3", "Bb3", "C4", "D4", "Eb4", "F4", "Gb4", "G4", "A4", "Bb4", "C5", "D5", "Eb5",
        "F5", "G5", "A5", "Bb5"]
ROWS = {
    "clarinet": ("Every fingering it has, from D3 up to Bb5", [(f"{i:02d}-{n}.wav", n) for i, n in enumerate(CLAR, 1)], 0.7),
    "flute": ("The three fingerings it has: D4, G4, A5", [("d4.wav", "D4"), ("g4.wav", "G4"), ("a5.wav", "A5")], 1.2),
    "recorder": ("The four fingerings it has: F4, A4, Bb4, B4", [("f1.wav", "F4"), ("a1.wav", "A4"), ("bb1.wav", "Bb4"),
                                                             ("b1.wav", "B4")], 1.0),
    "voice": ("/a/ at the six pitches it can sing", [(f"a-{n}.wav", n.replace("Ds", "D#")) for n in
                                                    ["C3", "Ds3", "A3", "C4", "D4", "F4"]], 1.0),
    # data/instruments/descriptions/guitar/render.sh: its six Esteso cards, each note's render.wav copied in as
    # esteso-<note>.wav (the A and D strings have no card)
    "guitar": ("The six notes it has: open E2, G3, B3 and E4, then F#4 and F5 stopped on the B string",
               [("esteso-e2.wav", "E2"), ("esteso-g3.wav", "G3"), ("esteso-b3.wav", "B3"), ("esteso-e4.wav", "E4"),
                ("esteso-gb4.wav", "F#4"), ("esteso-f5.wav", "F5")], 1.6),
    "trombone": ("Six lip tensions in first position (the note is whatever the lip finds)",
                 [(f"hold-t{t}.wav", f"lip {v}") for t, v in [("5e-1", "0.5"), ("6e-1", "0.6"), ("7e-1", "0.7"),
                                                              ("8.5e-1", "0.85"), ("1e0", "1.0"), ("1.15e0", "1.15")]], 1.2),
}
for fam, (title, row, d) in ROWS.items():
    notes = [dict(wav=f"playable/{fam}/{w}", at=round(k * d, 3), dur=d, note=n) for k, (w, n) in enumerate(row)]
    plan[f"{fam}/row"] = dict(family=fam, kind="row", title=title, notes=notes, join="cut")

write_plan()
