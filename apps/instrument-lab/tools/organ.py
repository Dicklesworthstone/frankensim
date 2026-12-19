"""Prepare and run BWV 525/I. Only key events go into the pressure schedules.

Run from this directory. See data/instruments/phrases/bwv525.md for origins.
"""
import argparse
import hashlib
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RATE = 48000
SCORE = Path(__file__).resolve().parents[3] / "data/instruments/phrases/bwv525.tsv"
TEMPO = [(0, 80), (226, 75), (227.5, 70), (228.5, 65), (229, 60), (229.5, 55), (229.75, 50)]


def frame(tick):
    beat = tick/384
    seconds = sum(60/bpm*max(0, min(beat, stop)-start)
                  for (start, bpm), (stop, _) in zip(TEMPO, TEMPO[1:]+[(300, 0)]))
    return round(seconds*RATE)


def score():
    if hashlib.sha256(SCORE.read_bytes()).hexdigest() != "414ccdda32c458fc809b1c4cbb248279107fb909650f8d85d1ba5d5dec82aa36":
        raise ValueError("Check score against BWV 525/I source")
    events = {}
    for line in SCORE.read_text().splitlines()[1:]:
        tick, division, key, ticks = map(int, line.split())
        # End ordinary strokes one release travel before the next grid
        # boundary. Retain graces and the written tie at the cadence.
        on, off = frame(tick), frame(tick+ticks)
        if ticks >= 92 and tick < 230*384:
            off = min(off, frame(tick+ticks+4)-round(.0105*RATE))
        events.setdefault(division*128+key, []).extend([on, off])
    if sum(map(len, events.values())) != 3186:
        raise ValueError("Expected 1,593 key strokes")
    # Draw the double octave on both manuals. Separate physical pipes
    # share key times only, including during re-articulation.
    events.update({i+384: e for i,e in events.items() if i < 256})
    return events


def hz(i):
    return 440*2**((i%128+(24 if i>=384 else 0)-69)/12)


def blank(i):
    # Principal scale, halving diameter every 16 semitones. Cut-up
    # scales with the oscillation period to retain convective phase.
    division = i//128%3
    high = i>=384
    scale = 2**((71-i%128-(24 if high else 0))/16)
    radius = .0135*scale*(1., 1.18, 1.30)[division]
    width = radius*21/13.5
    # Trial B retains the bore scale but narrows the pedal windway
    # and window to one third of their original frontage.
    if i//128 == 2:
        width /= 3
    # A taller mouth on the pedal moves the lowest pipes away from
    # a register boundary during trimming (see the C2 bench).
    reach = (.0125 if i//128 == 2 else .010)*hz(71)/hz(i)
    # Limit free flight to twelve slit heights (eight on 2′). Slender jets
    # can latch to one side of the labium on a reattack.
    slit = max(.00025, reach/(8 if high else 12))
    offset = .00025 if high else (.00066568, .00038, .0004)[division]*scale
    channel, wall = .002*scale, .0005*scale
    area = width*reach
    length = 343.23/(2*hz(i))-.6133*radius-(wall+.85*math.sqrt(area))*math.pi*radius**2/area
    sub = 2 if length > .205 else 4 if length > .103 else 8
    pressure = 360. if high else 240.
    return [length, radius, width, slit, reach, offset, channel, wall, pressure, 293.15, 1., 16 if high else 48, sub]


def run(binary, folder, i, card, count, events):
    folder.mkdir()
    row = [i, *card, count, *events]
    (folder/"ducts.txt").write_text(" ".join(map(str, row))+"\n")
    subprocess.run([binary, folder], check=True, timeout=180)
    return folder/f"{i}.ports"


def peak(flow, fs):
    """Dominant periodicity in the aperture flux, without a pitch-class prior."""
    p = abs(np.fft.rfft(flow*np.hanning(len(flow)), n=fs))
    k = int(np.argmax(p))
    if k == 0 or k == fs//2 or p[k] < 1e-6:
        raise ValueError("Silent or unresolved mode")
    a, b, c = np.log(p[k-1:k+2])
    return k + .5*(a-c)/(a-2*b+c)


def tune(binary, root, i):
    card = blank(i)
    fs = RATE*card[-1]
    # A builder trims the resonator, never the audio. Hold at the
    # service pressure, check mode using volume flow, then freeze.
    duration = 2 if hz(i)<110 else 1
    for j in range(10):
        ports = run(binary, root/f"{i}-{j}", i, card, RATE*duration, [0, RATE*duration-1])
        found = peak(np.fromfile(ports, "<f4").reshape(-1, 3)[-fs//2:, 0], fs)
        ratio = found/hz(i)
        if abs(1200*math.log2(ratio)) < 1:
            return card, found
        if not .90 < ratio < 1.10:
            break
        card[0] += 343.23/(2*hz(i))*(1-1/ratio)
    raise ValueError(f"Unplayable pipe {i}, {found:.2f} Hz for {hz(i):.2f} Hz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tuned", type=Path, help="frozen bank.json to perform")
    parser.add_argument("--kelvin", type=float, choices=[273.15, 293.15], default=293.15)
    parser.add_argument("--seconds", type=int, help="short diagnostics only")
    args = parser.parse_args()
    root = args.output
    root.mkdir()
    binary = args.binary.resolve(strict=True)
    events = score()
    ids = sorted(events)
    if args.tuned is None:
        with ThreadPoolExecutor(5) as pool:
            results = list(pool.map(lambda i: tune(binary, root, i), ids))
        (root/"bank.json").write_text(json.dumps(dict(zip(ids, results)), indent=1))
        print(len(ids), "voiced, max error (cents)",
              max(abs(1200*math.log2(f/hz(i))) for i, (_, f) in zip(ids, results)))
        return
    bank = json.loads(args.tuned.read_text())
    if set(bank) != set(map(str, ids)):
        raise ValueError("The key schedule and the pipe bank differ")
    for i in ids:
        card, f = bank[str(i)]
        if card[1:] != blank(i)[1:] or abs(1200*math.log2(f/hz(i))) >= 1:
            raise ValueError(f"Unverified pipe card {i}")
    count = RATE*(args.seconds or math.ceil(max(e[-1] for e in events.values())/RATE)+4)
    def play(i):
        card = bank[str(i)][0]
        card[9] = args.kelvin
        run(binary, root/str(i), i, card, count, events[i])
        print("finished", i, flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(play, ids))
    (root/"run.json").write_text(json.dumps(dict(count=count, events=events, bank=bank,
        rate=RATE, kelvin=args.kelvin, complete=args.seconds is None)))


if __name__ == "__main__":
    main()
