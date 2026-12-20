#!/usr/bin/env python3
"""Chopin Op. 58, I. Compile two staves and a reading into SI player inputs.

Only score tables enter here. No audio input, synthesis, samples or tuning.
See data/instruments/phrases/op58.md for sources and authored decisions.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import pairwise
import json
import math
from pathlib import Path
from statistics import median

PHRASES = Path(__file__).resolve().parents[3] / "data/instruments/phrases"
RATE = 48_000
SECONDS = 579.45
FINAL_LIFT_MS = 577_016
PPQ = 384


def table(name):
    with (PHRASES / f"op58-{name}.tsv").open(encoding="utf8") as file:
        yield from csv.DictReader(file, delimiter="\t")


def frames(ms):
    return round(ms * RATE / 1000)


@dataclass(frozen=True)
class Note:
    bar: int
    tick: int
    hand: str
    key: int
    length: int


@dataclass
class Stroke:
    source: str
    bar: int
    hand: str
    key: int
    arrival: int  # intended felt contact, ms
    velocity: float  # m/s
    up: float  # ms
    voice: str

    @property
    def launch(self):
        # Free flight after let-off. Rehearse this estimate against the
        # first non-zero force in LivePiano (2 mm launch clearance).
        return self.arrival - 2 / self.velocity

    @property
    def travel(self):
        # Illustrative key travel prior to let-off. Shortened on repetition
        # by the previous release in the view. Not another action solver.
        return min(91, 65 / self.velocity)


class Reading:
    def __init__(self):
        self.starts = {}
        self.beats = []
        for row in table("pulse"):
            self.starts[int(row["bar"])] = len(self.beats)
            self.beats.extend(int(row[k]) for k in ("down", "two", "three", "four")
                              if row[k] != "-")
        self.beats.append(FINAL_LIFT_MS)
        if list(self.starts) != [*range(90), *range(92, 205)] or any(
                b <= a for a, b in pairwise(self.beats)):
            raise ValueError("invalid second-ending clock")
        self.notes = {
            row["id"]: Note(int(row["bar"]), int(row["tick"]), row["hand"],
                            int(row["key"]), int(row["length"]))
            for row in table("score")
        }
        self.touch = list(table("touch"))
        self.knots = [self.starts[int(r["bar"])] + float(r["q"]) for r in self.touch]
        self.reading = list(table("reading"))
        self.chords = defaultdict(list)
        self.gestures = defaultdict(list)
        self.attacks = defaultdict(list)
        for row in self.reading:
            event = row["id"]
            parent = event.split(".")[0]
            n = self.notes[parent]
            at = int(row["ms"])
            self.attacks[n.hand, n.bar, n.tick].append(at)
            self.chords[n.hand, n.bar, n.tick].append(int(row["key"]))
            if row["basis"] == "turn":
                self.gestures[parent].append(at)
        self.strokes = self._play()

    def time(self, beat):
        i = min(math.floor(beat), len(self.beats) - 2)
        return self.beats[i] + (beat - i) * (self.beats[i + 1] - self.beats[i])

    def shape(self, beat):
        i = min(len(self.knots) - 2, bisect_right(self.knots, beat) - 1)
        t = min(1., (beat - self.knots[i]) / (self.knots[i + 1] - self.knots[i]))
        return tuple((1 - t) * float(self.touch[i][field]) + t * float(self.touch[i+1][field])
                     for field in ("lead", "bass", "inner", "touch"))

    def _strike(self, row):
        event, key, at = row["id"], int(row["key"]), int(row["ms"])
        parent = event.split(".")[0]
        n = self.notes[parent]
        q = self.starts[n.bar] + n.tick / PPQ
        beat = bisect_right(self.beats, at) - 1
        moment = beat + (at - self.beats[beat]) / (self.beats[beat+1] - self.beats[beat])
        lead, bass, inner, touch = self.shape(max(0, moment))
        pitches = self.chords[n.hand, n.bar, n.tick]
        if row["basis"] == "turn":
            times = self.gestures[parent]
            j = times.index(at)
            gap = times[j+1] - at if j+1 < len(times) else 126
            # The lower auxiliary of the turn gives way to its destination.
            strength = (1., .77)[j] if j < 2 else (.87, .75)[j % 2]
            v = (lead if n.hand == "R" else bass) * strength
            if j+1 == len(times):
                v = .91 * (lead if n.hand == "R" else bass)
            return Stroke(event, n.bar, n.hand, key, at, v, at + .92 * gap, "turn")

        # A connected line, two levels of accompaniment, articulated octave
        # doubles. An exposed bass note can lead even above another voice.
        group = n.tick / PPQ % 1
        if n.hand == "R" and key == max(pitches):
            v, voice = lead, "song"
        elif n.hand == "L" and key == min(pitches) and (group == 0 or len(pitches) > 1 or key <= 45):
            v, voice = bass, "bass"
        elif max(pitches) - min(pitches) >= 12 and abs(key - (min(pitches) if n.hand == "L" else max(pitches))) == 12:
            v, voice = (.79 * (bass if n.hand == "L" else lead)), "octave"
        elif n.hand == "L" and n.bar in (13, 14, 21, 35, 68, 98, 110, 111, 112, 123, 131, 142, 178):
            v, voice = .94 * bass, "reply"
        else:
            v, voice = inner, "inner"

        # Inflection within the groups. Long soprano notes keep the phrase
        # through the replies even where an inner voice is on an offbeat.
        if n.length < PPQ and group:
            v *= .94 if group <= .5 else .88
        if n.bar in (35, 36, 37, 146, 147) and n.hand == "R":
            v *= 1 - .24 * ((n.tick / PPQ) % 2) / 2
        if 198 <= n.bar <= 201 and n.hand == "R":
            v *= (1.04, .94, .98, .87)[n.tick // 96 % 4]
        if n.bar in (63, 64, 173, 174):
            v *= 1.04 if n.tick % 384 == 0 else .91
        if n.bar in (61, 62, 171, 172) and n.length <= 48:
            v *= .75

        # Individual intentions at the two openings, the bass return,
        # exposed ornaments and very last chords, in post-escapement m/s.
        v = INDIVIDUAL.get(event, v)
        # Voice the weight of a chord into its singing line. The bass
        # replies marked as a separate solo keep their full weight. The
        # two hands share this balance when the written staves cross.
        # The very short repeated figures need their full attack. Leave
        # enough time to set the jack and get the finger off the key.
        weight = min(1., max(0., (n.length-PPQ/4)/(PPQ/4)))
        if voice == "bass":
            v *= 1 - .35*weight
        elif voice == "inner":
            v *= 1 - (.23 if key < 60 else .11)*weight
        elif voice == "octave":
            v *= 1 - (.28 if key < 60 else .18)*weight
        elif voice == "song" and key >= 70:
            v = min(4.98, 1.09*v)
        held = (self.time(q + n.length / PPQ) - self.time(q)) * touch
        if n.length <= 48:
            held = 63
        elif n.length <= PPQ and n.hand == "L" and n.bar in CANTABILE:
            held *= .88
        if n.length % 96 == 0 and event.isdigit():
            next_group = self.attacks.get((n.hand, n.bar, n.tick + n.length))
            if next_group:
                held = (median(next_group) - at) * touch
        # Several flourishes are written as tiny grace periods but are
        # beautifully spread in the reading. Preserve their true dwell.
        if event in RELEASE:
            held = RELEASE[event] - at
        up = FINAL_LIFT_MS if n.bar == 204 else at + max(45., held)
        return Stroke(event, n.bar, n.hand, key, at, v, up, voice)

    def _play(self):
        by_key = {}
        out = []
        for s in sorted(map(self._strike, self.reading), key=lambda s: (s.arrival, s.key)):
            last = by_key.get(s.key)
            if last:
                if last.arrival == s.arrival:
                    last.up = max(last.up, s.up)
                    last.velocity = max(last.velocity, s.velocity)
                    continue
                if s.arrival - last.arrival < 70:
                    raise ValueError(f"unfinished repetition {last}, {s}")
                last.up = min(last.up, s.launch - min(66, 22 + .5 * s.travel))
            by_key[s.key] = s
            out.append(s)
        return out


CANTABILE = {*range(41, 61), *range(76, 84), *range(151, 171), *range(186, 194)}
INDIVIDUAL = {
    # Let the hand fall through the fourth finger onto the long F sharp.
    "0": 4.36, "1": 3.51, "2": 3.42, "3": 3.23, "4": 4.27,
    "5": 1.83, "6": 2.08, "7": 3.16,
    "8": 2.22, "9": 2.43, "11": 2.30, "12": 3.72,
    "17": 1.21, "18": 3.81, "25": 4.18,
    "56": 2.26, "59": 3.30, "62": 2.91, "63": 4.50,
    "64": 1.98, "67": 2.87, "68": 2.98, "71": 4.22,
    "72": 1.50, "77": 1.91, "79": 3.63, "80": 1.78,
    "84": 2.43, "85": 2.65, "86": 4.11,
    "87": 2.52, "88": 3.71, "89": 3.12, "90": 3.05, "91": 2.89, "92": 3.36,
    "1225": 3.15, "1303": 2.34, "1304": 2.09, "1305": 1.98,
    # Carry the chromatic ascent of the left hand into the long C sharp.
    # A decisive attack lets the index land after the middle finger lifts.
    "614": 2.36,
    "1995": 1.52, "1996": 1.35, "1997": 1.29, "1998": 1.56, "1999": 1.95,
    "4621": 1.73, "4622": 1.52, "4623": 1.45, "4624": 1.61, "4625": 1.97,
    # Without the right hand, the left becomes the singer. The repeated
    # rocking figure changes colour when the upper note turns to A sharp.
    "2778": 1.44, "2779": 1.68, "2780": 1.43, "2781": 1.32,
    "2782": 1.19, "2783": 1.59, "2784": 1.42, "2785": 1.31,
    "2786": 1.24, "2787": 1.84, "2788": 1.51, "2789": 1.40,
    "2790": 1.35, "2791": 1.68, "2792": 1.58, "2793": 1.47,
    "2794": 1.32, "2795": 1.87,
}
RELEASE = {
    # Release one side of a spread chord to the pedal before changing
    # position (25, 84 and 194), and the octave before the leap (113).
    "566": 54727, "568": 55042, "579": 55964, "2060": 238759, "2221": 263780,
    "2663": 301878, "2664": 301905, "2669": 302238, "4043": 470058, "4044": 470060,
    "4685": 552318,
    "1303": 141581, "1304": 141813, "1305": 141960, "1994": 227581, "1995": 227842,
    "1996": 228015, "1997": 228205, "1998": 228637, "1999": 229072, "2000": 229459,
    "2037": 235570, "4620": 541021, "4621": 541297, "4622": 541497, "4623": 541690,
    "4624": 542129, "4625": 542553, "4626": 542941,
}


# In addition to the printed pedal. Tuples hold bar, start in quarters,
# duration in quarters and pedal height. The dry gaps are intentional.
FOOT = [
    (0, 0, .93, .91), (1, 0, 2, .86), (1, 2, 1, .93), (1, 3, 1, .93),
    (2, 0, 1.13, 1), (2, 1.5, .49, .75), (2, 2.5, 1.5, .84),
    (3, 0, 2, 1), (3, 2, 1.43, .95), (3, 3.5, .5, .81),
    (4, 0, 2.19, 1), (4, 3, .92, .89),
    (5, 0, 2, .83), (5, 2, 1, .88), (5, 3, 1, .9), (6, 0, 1.13, 1),
    (6, 2, .69, .84), (6, 3, .77, .87), (7, 0, 1.82, 1), (7, 2, 1.31, .95),
    (8, 0, 1.64, .91), (8, 2, .62, 1), (8, 3, 1.76, .81), (10, 0, 1.09, .88),
    (11, 0, 1.71, .95), (11, 2, 1.33, .84), (12, 0, 1.71, .86),
    (17, 0, 1.57, .9), (17, 2, 1.62, .91), (18, 0, 1.56, .87), (18, 2, 1.68, .93),
    (19, 0, 1.02, 1), (19, 2, 1.42, .82), (20, 0, 1.48, .82), (21, 3, .89, .88),
    (22, 3, .88, .95), (23, 0, 1.65, .97), (25, 0, 1.72, 1), (25, 2, 1.47, .84),
    (27, 0, 1.82, .96), (27, 2, 1.38, .88), (28, 0, 1.49, .87), (29, 0, 1.35, .99),
    (38, 0, 3.67, .84), (39, 0, 1.83, .89), (39, 2, 1.8, .85), (40, 0, 2.51, .93),
    (65, 1, 1.95, .87), (69, 3, .97, 1), (73, 2, 1.99, .93), (75, 0, 1.81, .88),
    (87, 2, 1.79, .9), (89, 0, 1.75, .96), (92, 0, 1.67, 1), (93, 0, 1.88, .91),
    (95, 0, .92, .92), (113, 2, 1.67, .91),
    (98, 3, 1.46, .8), (100, 0, 2.13, .86), (101, 0, .92, .91), (102, 0, .85, .93),
    (104, 0, 1.83, .89), (106, 0, 1.46, .91), (108, 0, 1.86, .96), (110, 0, .93, .94),
    (115, 0, 1.56, .9), (116, 0, 1.42, .91), (116, 2, 1.61, .91),
    (126, 0, 1.83, .92), (126, 2, 1.87, .97), (127, 0, 1.85, .88),
    (134, 0, 1.62, .84), (135, 0, 1.67, .87), (137, 0, 1.59, .92), (138, 0, 1.51, .87),
    (142, 0, 1.62, .91), (143, 0, 1.59, .89), (144, 0, 1.42, .87),
    (179, 2.75, 1.21, .98), (183, 2, 1.94, .96), (185, 0, 1.93, .9),
    (196, 0, 1.6, .91), (198, 0, .76, .97), (198, 1, 2.94, .92),
    (199, 0, 3.78, 1), (200, 0, 3.75, .98), (201, 0, 3.83, 1),
    (202, 0, .94, 1), (202, 2, .86, .91), (202, 3, .85, .95),
    (203, 0, .96, 1), (203, 2, 1.8, 1), (204, 0, 4, 1),
]


def pedal_arcs(reading):
    pedal = [(int(r["bar"]), int(r["tick"]) / PPQ, int(r["length"]) / PPQ, 1.)
             for r in table("pedal")]
    for first, last, depth in ((31, 34, .81), (57, 60, .83), (119, 120, .8),
                               (167, 170, .84), (184, 184, .89)):
        pedal.extend((bar, q, 1.73, depth) for bar in range(first, last + 1) for q in (0, 2))
    intervals = []
    for bar, offset, length, depth in sorted(pedal + FOOT):
        start = reading.starts[bar] + offset
        if intervals and start < intervals[-1][1] - 1e-8:
            raise ValueError(f"overlapping pedal gestures at bar {bar}")
        intervals.append((start, start + length, depth))
    # Delayed changes carry across the next bass attack. Short gaps in
    # the notation here ask for a change of harmony. Longer gaps, and
    # the breaks at the ends of phrases, are genuine lifts.
    for i in range(len(intervals)-1):
        start,end,depth = intervals[i]
        following = intervals[i+1][0]
        if 0 < following-end <= .25 or (start < reading.starts[5] and following-end <= .51):
            intervals[i] = start,following,depth
    for i, (start, end, depth) in enumerate(intervals):
        # Change while the new harmony is held with the fingers. The
        # dampers reach the strings between lifts, even on a quick change.
        onset = reading.time(start)
        # In the maestoso, clear the old chord just *after* the fingers
        # have struck the new one. Time includes the return of the lever.
        follow = i+1 < len(intervals) and intervals[i+1][0] == end
        change = i and intervals[i-1][1] == start
        down = onset + (76 if change else -22)
        stop = reading.time(end) + (62 if follow else 0)
        yield down, stop, depth


def pedal_moves(reading):
    for down, stop, depth in pedal_arcs(reading):
        for j in range(1, 13):
            yield down + 5*j, depth * (.5 - .5 * math.cos(math.pi * j/12))
        for j in range(1, 11):
            yield stop - 50 + 5*j, depth * (.5 + .5 * math.cos(math.pi * j/10))


def compile_score(out, dry=False):
    reading = Reading()
    pedal = [] if dry else list(pedal_moves(reading))
    if any(a[0] >= b[0] for a, b in pairwise(pedal)):
        raise ValueError("unordered pedal")
    events = [(frames(t), "sustain", 0, round(v, 7)) for t, v in pedal]
    for s in reading.strokes:
        if not (.1 <= s.velocity <= 5. and 0 < s.launch < s.up <= FINAL_LIFT_MS):
            raise ValueError(f"invalid stroke {s}")
        events.extend([(frames(s.launch), "note_on", s.key, round(s.velocity, 6)),
                       (frames(s.up), "note_off", s.key, 0)])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "performance.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("sample", "event", "key", "value"))
        writer.writerows(sorted(events))
    with (out / "reading.json").open("x") as f:
        json.dump({
            "rate": RATE, "frames": frames(1000 * SECONDS),
            "bars": [[bar, frames(reading.time(b))] for bar, b in reading.starts.items()],
            "strokes": [[frames(s.launch), frames(s.up), s.key, round(s.velocity, 6),
                         s.hand, s.bar, s.source, s.voice] for s in reading.strokes],
            "pedal": [[frames(t), round(v, 7)] for t, v in pedal],
        }, f, separators=(",", ":"))
    print(f"{len(reading.notes)} entries, {len(reading.strokes)} strikes, "
          f"{len(pedal)} pedal samples, {SECONDS} s at {RATE} Hz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--dry", action="store_true", help="repeat the same reading without sustain pedal")
    args = cli.parse_args()
    compile_score(args.out, args.dry)
