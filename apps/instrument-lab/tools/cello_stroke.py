"""Render one captured cello stroke through material_strings. No audio synthesis here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import wave

from render_material_strings import bow_schedule, stage_packs
from string_instrument_description import StringInstrumentDescription, cello_motion

ROOT = Path(__file__).resolve().parents[3]
INSTRUMENTS = ROOT / "data/instruments"
SHELL = INSTRUMENTS / "geometry/cello-castelbarco-1697-shell"
TABLE = SHELL / "shell-assembly-h12.5-outline-r24-bem.tsv"
OPTIONS = SHELL / "cello-quartet.assembly"
CAPTURE = INSTRUMENTS / "descriptions/players/cello-open-strings-bow-kinematics-pamies-vila-2024.tsv"
FIRST, LAST = 1897, 2165
PACKS = ROOT / "crates/fs-couple/examples/material_strings/packs"
HAIR = "bow-hair-horse-pitteroff-woodhouse-acustica1998"
SOURCES = {
    "cello-ks510": "cello-ks510-mansour-2016-percival-2013",
    "cello-g-whole": "cello-g-strings-whole-lampis-2024",
    HAIR: HAIR,
}


def stroke():
    desc = INSTRUMENTS / "descriptions"
    instrument = StringInstrumentDescription.load(desc / "cello/description.tsv")
    trace = cello_motion(CAPTURE, FIRST, LAST)
    # The ribbon's static Green correction needs fixed stations. Preserve the
    # time average of the measured bow distance on the speaking length.
    motion = instrument.lower_bow_motion("D3", trace)
    return bow_schedule((SHELL / "open-D3.material-strings").read_text(),
                        motion, 0, None, mean_station=True)


def render(renderer, compiler, out):
    card = stroke()
    out.mkdir()
    manifests = [f"{name}.fsmatpk={ROOT}/data/matdb/seed-v1/{src}/manifest.tsv"
                 for name, src in SOURCES.items()]
    stage_packs([card, OPTIONS.read_text()], PACKS, [], out, manifests, str(compiler))
    source = out / "stroke.material-strings"
    source.write_text(card)

    # The writers are mutually exclusive. Each reads the same immutable inputs
    # and writes a separate recording. Limit parallelism across the pair.
    def observe(channel):
        with (out / f"{channel}.log").open("x") as log:
            subprocess.run([renderer, source, out / f"{channel}.wav", "--shell-table", TABLE,
                            "--assembly-options", OPTIONS, f"--{channel}", out / f"{channel}.tsv"],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3300,
                           env={**os.environ, "RAYON_NUM_THREADS": "2"})

    with ThreadPoolExecutor(max_workers=2) as pair:
        list(pair.map(observe, ("bow-trace", "bridge-force")))
    verify(out)


def verify(out):
    card = (out / "stroke.material-strings").read_text()
    if card != stroke():
        raise ValueError("gesture or instrument changed since the render")
    _, rate, count, scale, _ = card.splitlines()[1].split()
    for channel in ("bow-trace", "bridge-force"):
        receipt = f"samples={count}; rate_Hz={rate}; clips=0; full_scale_Pa={scale}"
        if receipt not in (out / f"{channel}.log").read_text().splitlines():
            raise ValueError(f"{channel} has no clean PCM receipt")
    wav = out / "bow-trace.wav"
    if wav.read_bytes() != (out / "bridge-force.wav").read_bytes():
        raise ValueError("the two observers produced different audio")
    with wave.open(str(wav)) as recording:
        if recording.getparams()[:4] != (1, 2, int(rate), int(count)):
            raise ValueError("expected mono PCM16 on the gesture clock")
        return recording.readframes(int(count))


# Each record starts with the exact audio sample and two bit masks in native
# ribbon order (centre, nut side, bridge side). Seven float32 fields follow.
FRAME = struct.Struct("<hBB7f")


def join_frames(pcm, bow, bridge):
    if next(bow) != "sample port regime slip_velocity_m_s traction_n normal_force_n".split():
        raise ValueError("unexpected bow trace")
    if next(bridge)[:5] != ["sample", *(f"connection_{i}_n" for i in range(4))]:
        raise ValueError("missing string reactions")
    frames = bytearray()
    for sample, (audio,) in enumerate(struct.iter_unpack("<h", pcm), 1):
        link = next(bridge, [])
        if not link or int(link[0]) != sample:
            raise ValueError(f"bridge clock mismatch at {sample}")
        forces = list(map(float, link[1:5]))
        rows = [next(bow, []) for _ in range(3)]
        if any(r[:2] != [str(sample), str(i)] for i, r in enumerate(rows)):
            raise ValueError(f"bow clock or ribbon port mismatch at {sample}")
        masks = [0, 0]
        for i, row in enumerate(rows):
            if row[2] != "Released":
                masks[("Sticking", "Sliding").index(row[2])] |= 1 << i
        traction = sum(float(r[4]) for r in rows)
        normal = sum(float(r[5]) for r in rows)
        values = (traction, normal, float(rows[0][3]), *forces)
        if not all(map(math.isfinite, values)) or normal < 0:
            raise ValueError(f"invalid force trace at {sample}")
        frames.extend(FRAME.pack(audio, *masks, *values))
    if next(bow, None) is not None or next(bridge, None) is not None:
        raise ValueError("mechanical traces extend past the audio")
    return frames


def pack(out, destination):
    pcm = verify(out)
    with (out / "bow-trace.tsv").open() as a, (out / "bridge-force.tsv").open() as b:
        frames = join_frames(pcm, csv.reader(a, delimiter="\t"), csv.reader(b, delimiter="\t"))
    if not any(pcm) or any(not any(row[i] for row in FRAME.iter_unpack(frames))
                           for i in (3, 6, 7, 8, 9)):
        raise ValueError("silent recording, bow or bridge port")
    # Use measured position directly. The trajectory is a player input, not
    # inferred from string velocity or fitted to the sound.
    positions = [float(r.split()[1]) for r in CAPTURE.read_text().splitlines()[2 + FIRST:3 + LAST]]
    lines = stroke().splitlines()
    _, rate, count, scale, _ = lines[1].split()
    strings = [s.split() for s in lines if s.startswith("string ")]
    initial = next(s.split() for s in lines if s.startswith("initial\t"))
    header = dict(version=1, rate=int(rate), count=int(count), scalePa=float(scale),
                  bowM=positions, captureHz=240, bowStation=float(initial[-1]),
                  spans=[[float(s[2]), float(s[3]), float(s[8])] for s in strings],
                  inputSha256=hashlib.sha256(stroke().encode() + TABLE.read_bytes() + OPTIONS.read_bytes()).hexdigest())
    encoded = json.dumps(header, separators=(",", ":")).encode()
    with destination.open("xb") as output:
        output.write(struct.pack("<4sI", b"FSVC", len(encoded)))
        output.write(encoded)
        output.write(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path, nargs="?")
    parser.add_argument("compiler", type=Path, nargs="?")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pack", type=Path, metavar="DESTINATION",
                        help="export an existing take for the instrument lab")
    args = parser.parse_args()
    if args.pack and not (args.renderer or args.compiler):
        pack(args.out, args.pack)
    elif args.renderer and args.compiler and not args.pack:
        render(args.renderer.resolve(), args.compiler.resolve(), args.out.resolve())
    else:
        parser.error("use RENDERER COMPILER OUT or OUT --pack DESTINATION")
