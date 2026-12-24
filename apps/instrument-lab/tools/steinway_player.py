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
    velocity: float  # m/s, as computer-monitored grands report it
    up: float  # ms
    voice: str

    @property
    def launch(self):
        # Free flight after let-off. Rehearse this estimate against the
        # first non-zero force in LivePiano (2 mm launch clearance).
        return self.arrival - 2 / at_string(self.velocity)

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
            # A trill occupies one rhythmic slot. Only its first blow
            # belongs to the attack that ends the preceding voice.
            if row["basis"] != "turn" or not self.gestures[parent]:
                self.attacks[n.hand, n.bar, n.tick].append(at)
                self.chords[n.hand, n.bar, n.tick].append(int(row["key"]))
            if row["basis"] == "turn":
                self.gestures[parent].append(at)
        self.tied = self._ties()
        self.strokes = self._play()

    def _ties(self):
        """Ticks from each struck note to the end of the notes tied to it.

        A written note without a blow of its own continues the one before
        it on the same key. The finger stays down.
        """
        struck = {row["id"].split(".")[0] for row in self.reading}
        place = {i: self.starts[n.bar]*PPQ + n.tick for i, n in self.notes.items()
                 if n.bar in self.starts}
        blows = {(self.notes[i].key, place[i]) for i in struck}
        ends, tied = {}, {}
        for i in sorted(place, key=place.get):
            n = self.notes[i]
            if i in struck:
                if n.length >= PPQ/4:
                    ends[n.key] = [i, place[i] + n.length]
            elif n.key in ends and (n.key, place[i]) not in blows:
                # The table shortens an unslurred note by one part in eight.
                first, end = ends[n.key]
                if abs(place[i] - end) <= PPQ/8:
                    ends[n.key][1] = place[i] + n.length
                    tied[first] = ends[n.key][1] - place[first]
        return tied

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
            # Each flourish has its own accents, including the lower
            # auxiliaries. Do not alternate two identical blows for a bar.
            accents, length = TURNS[parent]
            if len(accents) != len(times):
                raise ValueError(f"missing ornamental touch in {parent}")
            v = (lead if n.hand == "R" else bass) * accents[j]
            return Stroke(event, n.bar, n.hand, key, at, v, at + length * gap, "turn")

        # A connected line, two levels of accompaniment, articulated octave
        # doubles. An exposed bass note can lead even above another voice.
        group = n.tick / PPQ % 1
        if n.hand == "R" and key == max(pitches):
            v, voice = lead, "song"
        elif n.hand == "L" and key == min(pitches) and (group == 0 or len(pitches) > 1 or key <= 45):
            v, voice = bass, "bass"
        elif max(pitches) - min(pitches) >= 12 and abs(key - (min(pitches) if n.hand == "L" else max(pitches))) == 12:
            v, voice = (.79 * (bass if n.hand == "L" else lead)), "octave"
        elif n.hand == "L" and n.bar in (13, 14, 21, 35, 60, 68, 98, 110, 111, 112, 123, 131, 142, 170, 178):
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
        # Give a loud chord the weight of the whole hand. The earlier
        # voicing attenuated the lower notes just as much in fortissimo
        # as in piano. Keep the faster passing notes and individual
        # accents independent of this transfer of weight.
        if event in INDIVIDUAL:
            # Weight of one finger on the authored scale, 0 to 4.98 m/s.
            # In particular, the LH thumb can sing above an RH finger.
            # _balance may still raise an accompanying note.
            v = INDIVIDUAL[event]
        else:
            forte = min(1., max(0., (lead-2.5)/1.4))
            if voice=="song":
                v = min(4.98, v*(1+.1*forte))
            elif voice in ("bass","octave","inner") and (not group or len(pitches)>1):
                share = .77 if voice=="octave" else .67 if voice=="inner" else .55
                v += forte*max(0., lead*share-v)
        # Match the actual next group on this staff when it gives us a
        # release. Else use the written span, detaching the left hand
        # at the ends of the rocking groups.
        next_group = (self.attacks.get((n.hand, n.bar, n.tick + n.length))
                      if n.length % 96 == 0 and event.isdigit() else None)
        if n.length <= 48:
            held = 63
        elif event in self.tied:
            held = self.time(q + self.tied[event] / PPQ) - at
        elif next_group:
            held = (median(next_group) - at) * touch
        else:
            held = (self.time(q + n.length / PPQ) - self.time(q)) * touch
            if n.length <= PPQ and n.hand == "L" and n.bar in CANTABILE:
                held *= .88
        # Overlap the fingertip changes of the singing line. Repetitions,
        # hand shifts and the player's actual finger reuse constrain this
        # wish again in _play and in the disposition of the hand.
        if voice == "song" and n.bar in CANTABILE and n.length >= PPQ/2 and touch >= .97:
            held += min(48., .12*held)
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
            by_key[s.key] = s
            out.append(s)
        self._balance(out)
        by_key.clear()
        for s in out:
            last = by_key.get(s.key)
            if last:
                last.up = min(last.up, s.launch - min(66, 22 + .5 * s.travel))
            by_key[s.key] = s
        return out

    def _balance(self, strokes):
        """Raise a voice that falls below the measured share of the melody.

        Bar by bar for each hand and voice. The shape inside the voice
        stays. No accompanying note is lowered, and none is lifted past
        nine tenths of the melody.
        """
        bars = defaultdict(list)
        for s in strokes:
            bars[s.bar].append(s)
        for bar in bars.values():
            melody = [s.velocity for s in bar if s.voice in ("song", "turn")]
            if len(melody) < 2:
                continue
            lead = median(melody)
            loud = min(1., max(0., (lead-1.05)/(1.73-1.05)))
            parts = defaultdict(list)
            for s in bar:
                if s.voice not in ("song", "turn"):
                    parts[s.hand, s.voice].append(s)
            for (hand, _), part in parts.items():
                low, high = ACCOMPANY[hand]
                share = low + (high-low)*loud
                lift = max(1., share*lead/median(s.velocity for s in part))
                for s in part:
                    s.velocity = min(s.velocity*lift, max(s.velocity, .9*lead))
        for s in strokes:
            s.velocity = reach(s.velocity)


# Hammer speeds of 22 pianists on one measured concert grand, read from
# figure 6 of W. Goebl, J. Acoust. Soc. Am. 110, 563 (2001): the other
# voices as a share of the melody, where the melody arrives at 1.05 and
# at 1.73 m/s. By the same paper performers stay below about 4.26 m/s.
ACCOMPANY = {"R": (.66, .68), "L": (.55, .61)}
REACH = 4.26


def reach(speed):
    """Bring the loud end of the authored scale into the measured range."""
    return speed if speed < 2 else 2 + (speed-2) * (REACH-2) / (4.98-2)


def at_string(speed):
    """Hammer speed at the strings for a speed on the reported scale, m/s.

    Computer-monitored grands print v = 2^((n-52)/25), a map from MIDI
    velocity n that W. Goebl & R. Bresin chose for their data (J. Acoust.
    Soc. Am. 114, 2273 (2003), note 11). Their figure 7a has the peak
    levels a Boesendorfer and a Yamaha grand really made at each n. The
    fundamental of a struck string follows the momentum of the hammer
    within 1 dB for four measured felts, so the levels at C4 and C5 give
    the speed. G2, left out, agrees within 1.5 dB. Their quietest note
    lies near .35 m/s. Below it keep the last ratio.
    """
    return 1.10*(speed-.24) if speed > .35 else speed*1.10*(.35-.24)/.35


CANTABILE = {*range(41, 61), *range(76, 84), *range(151, 171), *range(186, 194)}
# Pressure of the hand through each ornament relative to the moving phrase,
# and the share of the gap to hold before lifting. At 52 the B returns with
# less weight each time. At 55 let the auxiliary take the lead in the middle,
# then lean through the last E sharp. The return at 165 stretches in two waves.
TURNS = {
    "1183": ((1.08, .83, .97, .80, .93, .76, .89, .79, .86, .73, .98), .83),
    "1258": ((1.03, .90, .99, .80, .91, .78, .84, .76, .82, .79, .75, .87, .81,
              .91, .85, .95, .88, .83, .94, .80, .90, .78, .85, .82, .89, 1.03), .78),
    "1305": ((.86,), .96),
    # One emerges from silence. The other yields to the right-hand octaves.
    "2163": ((.81, .74, .85, .78, .94, .83, .99, .89, 1.06, .91, .96, .81, .93), .84),
    "2346": ((1.02, .93, .95, .82, .90, .74, .84, .69, .77, .73, .85, .75,
              .93, .79, .88, .72, .81), .76),
    "3380": ((.94, .79, 1.03), .93),
    "3828": ((.93, .76, .87, .85, .99, .88, .96, .81, .91, .78, 1.07), .87),
    "3897": ((1.04, .94, .99, .81, .91, .80, .86, .75, .82, .72, .91,
              .86, .97, .81, .92, .88, .79, .96, 1.08), .82),
    # Before the coda, carry the bottom note over each gathering group.
    "4750": ((1.09, .78, .86, .75, .91, .73, .84, .79, .97, .82, .93, .77,
              .89, .85, 1.02, .87, .95, .75, .86), .74),
}

INDIVIDUAL = {
    # Carry the weight of the fifth into the fourth finger at the
    # semitone, gather on the thumb, then sink into the long F sharp.
    "0": 4.74, "1": 4.52, "2": 3.55, "3": 4.76, "4": 4.98,
    # New bass voice. Bring out the upper B under the held F sharp.
    # Pass the line to the top of the broadening right-hand chords.
    "5": 1.62, "6": 3.82, "7": 2.82,
    "8": 1.41, "9": 1.69, "10": 2.46, "11": 3.14, "12": 4.53,
    # The slur leans on the C sharp and ends on the dominant. Set that
    # chord down and lift for the rest.
    "13": 1.49, "14": 1.63, "15": 3.30, "16": 3.36, "17": 2.20, "18": 4.98,
    "19": 1.30, "20": 1.40, "21": 1.10, "22": 2.50, "23": 2.60, "24": 3.30, "25": 3.42,
    # Restart from the surface of the keys, where the hairpin opens,
    # gathering momentum across the offbeats into the first full chord.
    "26": .90, "27": .96, "28": .94, "29": 1.18, "30": 1.25, "31": 2.10,
    "32": 1.05, "33": 1.11, "34": 1.50, "35": 2.16, "36": 2.95,
    "37": 1.19, "38": 1.42, "39": 2.05, "40": 2.34, "41": 3.46,
    "42": 1.40, "43": 1.60, "44": 2.46, "45": 2.78, "46": 3.13, "47": 4.10,
    "48": 1.55, "49": 1.51, "50": 1.64, "51": 2.64, "52": 3.38,
    "53": 2.38, "54": 3.45, "55": 4.70,
    "56": 1.65, "57": 1.52, "58": 1.57, "59": 3.60, "60": 4.76,
    "61": 3.71, "62": 3.39, "63": 4.98,
    # Carry the top across both hands, then yield before the next pickup.
    "64": 1.56, "65": 1.49, "66": 1.45, "67": 3.29, "68": 3.54,
    "69": 3.71, "70": 3.41, "71": 4.84,
    "72": 1.32, "73": 1.26, "74": 1.29, "75": 2.15, "76": 2.59,
    # The slur over bar 3 closes on the chord that begins at 80.
    "77": 2.61, "78": 2.25, "79": 4.17, "80": 1.00, "81": 1.05,
    "82": 2.00, "83": 3.70, "84": 2.85, "85": 2.15, "86": 3.80,
    "87": 2.41, "88": 4.05, "89": 3.48, "90": 3.14, "91": 3.25, "92": 3.69,
    # The solitary octave releases the tension before the quiet echo.
    "168": 2.33, "169": 3.29,
    # Two gestures a semitone apart. The first C gives way to the
    # quiet interjection. Save the fall of the forearm for C sharp.
    "260": 1.61, "261": 2.96, "262": 1.12, "263": .89, "264": 1.65,
    "265": 1.01, "266": .84, "267": 1.31,
    "268": 1.58, "269": 2.29, "270": 1.86, "271": 2.81,
    "272": 2.25, "273": 3.28, "274": 2.58, "275": 3.71,
    "276": 2.91, "277": 4.16, "278": 2.99, "279": 4.95,
    "1225": 3.43, "1303": 2.34, "1304": 2.09, "1305": 1.98,
    # Carry the chromatic ascent of the left hand into the long C sharp.
    # A decisive attack lets the index land after the middle finger lifts.
    "614": 2.36,
    "1995": 1.66, "1996": 1.47, "1997": 1.41, "1998": 1.70, "1999": 2.13,
    # The run has landed. The left thumb opens the answer alone, on the
    # note the melody will repeat.
    "2407": 1.60,
    "4621": 1.89, "4622": 1.66, "4623": 1.45, "4624": 1.75, "4625": 2.15,
    # Without the right hand, the left becomes the singer. The repeated
    # rocking figure changes colour when the upper note turns to A sharp.
    "2774": 2.38, "2775": 1.90, "2776": 2.09, "2777": 4.11,
    "2778": 1.36, "2779": 1.98, "2780": 1.47, "2781": 1.25,
    "2782": 1.12, "2783": 1.84, "2784": 1.38, "2785": 1.20,
    "2786": 1.16, "2787": 2.26, "2788": 1.49, "2789": 1.27,
    "2790": 1.21, "2791": 1.93, "2792": 1.48, "2793": 1.30,
    "2794": 1.23, "2795": 2.44, "2796": 1.55, "2797": 1.38,
    "2798": 1.24, "2799": 2.06, "2800": 1.59, "2801": 1.36,
    "2802": 1.21, "2803": 2.18, "2804": 1.39, "2805": 2.59,
}
RELEASE = {
    # Change the pedal under Eb3. Free the fifth finger as the new
    # pedal catches it so the thumb can cross the nineteenth semitone
    # to Bb4 without extending its bones to reach the black key.
    "699": 65128,
    # Release one side of a spread chord to the pedal before changing
    # position (25, 84 and 194), and the octave before the leap (113).
    "566": 54727, "568": 55042, "579": 55964, "2060": 238759, "2221": 263780,
    # Leave D5 and A5 to the pedal after rolling the ninth in bar 27.
    # Turn the wrist in time to put the thumb on the lower F sharp.
    "619": 59216, "620": 59205,
    # Lift the outer fingers of the last F octave in bar 115 to turn
    # onto the G. Keep the melody a shade longer than its inner C.
    "2727": 305532, "2728": 305541,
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
    (8, 0, 1.64, .91), (8, 2, .62, 1), (8, 3, 1, .81),
    (9, 0, 2, .81), (9, 2, 1, .72), (9, 3, .91, .84), (10, 0, 1.09, .88),
    (11, 0, 1.71, .95), (11, 2, 1.33, .84), (12, 0, 1.71, .86),
    # The C and C sharp octaves ring under the second beat. The hands
    # leave them together to play a tenth lower. Clear before the answers.
    (13, 0, 2.38, .87), (14, 0, 2.39, .86),
    (17, 0, 1.57, .9), (17, 2, 1.62, .91), (18, 0, 1.56, .87), (18, 2, 1.68, .93),
    (19, 0, 1.02, 1), (19, 2, 1.42, .82), (20, 0, 1.48, .82), (21, 3, .89, .88),
    (22, 3, .88, .95),
    # Leave the chromatic runs light. Support the long right-hand
    # notes in separate breaths. Keep F4 until the G bass arrives.
    (23, 0, 1.82, .86), (23, 2, .96, .67), (23, 3, .96, .67),
    (24, 0, 1.89, .66), (24, 2, 1.29, .67), (24, 3.37, .63, .71),
    (25, 0, 1.86, .89), (25, 2, 1.89, .92), (26, 0, 1.87, .79), (26, 2, 1.93, .89),
    (27, 0, 1.94, .96), (27, 2, 1.92, .96),
    (28, 0, 1.98, .91), (28, 2, .95, .84), (28, 3, .92, .82), (29, 0, 1, .99),
    # Both low E flats have to outlive the little finger. Renew under
    # the next pair of thirds and under the E flat an octave higher.
    (29, 1, 2, .84), (30, 0, 1, .72), (30, 1, 1, .87),
    # Catch the second low A across the bar line while the left hand
    # moves up to G sharp and A. Renew under the rocking figure.
    (34, 0, 1.8, .81), (34, 2, 3.78, .91), (35, 2, 1.88, .79),
    (36, 0, 1.9, .73), (36, 2, 1.84, .76), (37, 0, 1.87, .83), (37, 2, 2, .86),
    # The left hand climbs from A1 to G5. Carry its E-A-C sharp chord
    # under the treble flourish. Clear as the right hand turns back.
    (38, 0, 5.45, .84), (39, 1.45, .55, .86), (39, 2, 1.8, .85), (40, 0, 2.51, .93),
    (65, 0, 1, .91), (65, 1, 1.95, .87), (69, 3, .97, 1),
    # The closing theme, here and from bar 181. Ten competition pianists on a
    # recording piano (MAESTRO v3.0.0, controller 64) hold the pedal through
    # it and change with the harmony. Their agreement decides where the foot
    # stays down. The depths are ours.
    (72, 0, 2, .86), (72, 2, 2, .86), (73, 0, 1, .86), (73, 1, 1, .86), (73, 2, 2, .93),
    (74, 0, 6, .88), (75, 2, .93, .84), (75, 3, .89, .75),
    (87, 2, 2, .9), (88, 0, 3, .86), (88, 3, 1, .86), (89, 0, 3, .96), (89, 3, 1, .86),
    (92, 0, 1.98, 1), (93, 0, 1.88, .91),
    (94, 0, 1.85, .83), (94, 2, 1.91, .88),
    (95, 0, 1, .92), (95, 1, 2.43, .81), (96, 0, 1.92, .86), (96, 2, 1.61, .77),
    (97, 0, 1.46, .72), (97, 2, 1.8, .78), (98, 0, 1.56, .73), (98, 2, .76, .71),
    (98, 3, 1.46, .8), (99, 1.5, .78, .75), (99, 2.5, 1.22, .78),
    (100, 0, 2, .86), (100, 2, .95, .83), (100, 3, .89, .83),
    (101, 0, .92, .91), (101, 1, 1.29, .8), (101, 2.5, 1.34, .66),
    (102, 0, .85, .93), (102, 1, 1.47, .7), (102, 2.5, 1.36, .73),
    # Keep the two entries of the inner voice. Take the final low C on
    # the last sixteenth of 104 and hold through 105, with the E and B flat.
    (103, 1, 2.58, .82), (104, 0, 1.83, .89), (104, 3.75, 4.25, .91),
    # The two great sweeps start on C and B flat. Change with each
    # moving bass octave and let the upper chord ring over the descent.
    (106, 0, 2.8, .96), (106, 3, .92, .81),
    (107, 0, 2, .86), (107, 2, 1.86, .79),
    (108, 0, 2, .94), (108, 2, 1.81, .8),
    (109, 0, 2, .86), (109, 2, 1.86, .79),
    (110, 0, .93, .94), (110, 1, 1.17, .75), (110, 2.5, 1.33, .8),
    (111, 0, .89, .85), (111, 1, .91, .81), (111, 2, 1.47, .73),
    (112, 0, 1.47, .82), (112, 1.5, 1.17, .76), (112, 3, .88, .76),
    (113, 0, 1.68, .83), (113, 2, 1.67, .91),
    (114, 0, 1.41, .81), (114, 1.5, .95, .74), (114, 2.5, 1.32, .76),
    (115, 0, 1.56, .9), (115, 2, 1.83, .82), (116, 0, 1.42, .91), (116, 2, 1.61, .91),
    (118, 0, 1.73, .85), (118, 2, 1.83, .8),
    (123, 1/3, .62, .75), (123, 1, .83, .74), (124, 1, .67, .71),
    (125, 2, 1.78, .78), (126, 0, 1.83, .92), (126, 2, 1.87, .97),
    (127, 0, 1.85, .88), (127, 2, 1.61, .77), (128, 0, 1.68, .72),
    (128, 2, .91, .75), (130, 1, .85, .77), (130, 2, 1.62, .81),
    (131, 1/3, .64, .78), (131, 1, .92, .77), (132, 1, .62, .74),
    (133, 1.5, 1.36, .72), (133, 3, .91, .71),
    (134, 0, 1.62, .84), (134, 2, 1.56, .75), (135, 0, 1.67, .87), (135, 2, 1.82, .79),
    (136, 1/3, 1, .76), (136, 4/3, 1, .81), (136, 7/3, 1, .78), (136, 10/3, 2/3, .86),
    (137, 0, 1.59, .92), (137, 2, 1, .84), (137, 3, .9, .8),
    (138, 0, 1.51, .87), (138, 2, 1, .86), (138, 3, .92, .79),
    (140, 1, 1.66, .78), (140, 3, .94, .79), (141, 0, 1, .76), (141, 1, 1.76, .77),
    (142, 0, 1.62, .91), (142, 2, 1.48, .84), (143, 0, 1.59, .89), (143, 2, .96, .83),
    (143, 3, .97, .88), (144, 0, 1.92, .87), (144, 2, 1.96, .91),
    (145, 0, 1.9, .88), (145, 2, 2, .9), (146, 0, 1.98, .82), (146, 2, 1.86, .79),
    (147, 0, 1.97, .82), (147, 2, 1.84, .86),
    (178, 1.5, 1.51, .85), (179, 0, .93, .79), (179, 1, .95, .87),
    (179, 2, .75, .82), (179, 2.75, 1.21, .98),
    # In the run catch each bass note, then clear before the next group.
    (182, 0, 1.5, .86), (182, 2, .72, .86), (182, 3, .72, .86), (183, 0, 1, .86),
    (183, 1, 1, .92), (183, 2, 2, .96), (184, 0, 6, .89), (185, 2, 1, .86), (185, 3, 1, .86),
    (195, 3, .94, .86), (196, 0, 1.88, .91), (196, 2, 1.94, .85),
    (197, 1, .95, .82), (198, 0, .76, .97), (198, 1, 2.94, .92),
    (199, 0, 3.78, 1), (200, 0, 3.75, .98), (201, 0, 3.83, 1),
    (202, 0, .94, 1), (202, 2, .86, .91), (202, 3, .85, .95),
    (203, 0, .96, 1), (203, 2, 1.8, 1), (204, 0, 4, 1),
]


# The left foot, as (bar, quarter) down and up. The engraving has no mark for
# it. Eight of the ten pianists of FOOT's note use the soft pedal, and in
# these stretches six or more of the ten hold it. Set to the nearest half beat.
SHIFT = [
    ((8, 3), (13, 1)), ((23, .5), (24, 1.5)), ((51, 0), (51, 2.5)),
    ((56, 2.5), (59, 3.5)), ((70, 0), (70, 3.5)), ((76, 0), (77, 3)),
    ((79, 3.5), (82, .5)), ((89, 3.5), (92, 1)), ((120, 3.5), (134, 3.5)),
    ((166, 2), (170, 1)), ((180, 0), (181, 3.5)), ((186, 1), (186, 3.5)),
    ((190, 0), (190, 2.5)),
]


# From rest the foot passes half the pedal's throw this many ms after it
# starts, and coming up this many before the arc ends (concert_action, .93).
SHIFTING = 38., 28.


def shift_arcs(reading):
    """Arcs of the left foot in ms. The action passes half its way between strokes."""
    launches = sorted(s.launch for s in reading.strokes)

    def between(bar, quarter):
        beat = reading.time(reading.starts[bar] + quarter)
        near = [(b - a, b) for a, b in pairwise(launches) if beat - 90 <= b <= beat + 60]
        if not near:
            return beat
        gap, following = max(near)
        if gap < 20:
            raise ValueError(f"no room to move the action at bar {bar}")
        return following - min(gap/2, 60)

    last = 0.
    for down, up in SHIFT:
        a, b = between(*down) - SHIFTING[0], between(*up) + SHIFTING[1]
        if a < last or b < a + 300:
            raise ValueError(f"soft pedal out of order at bar {down[0]}")
        last = b
        yield a, b


def pedal_arcs(reading):
    # Clear the fortissimo before the left hand starts singing alone.
    # For the trills take only part of the damper weight, then catch the
    # answering notes with a deeper foot. Entries replace printed spans.
    changes = {
        (55, 768): [(2, 1, .305), (3, .75, .84)],
        (117, 0): [(0, .5, .91), (.5, 1.5, .65), (2, 1, .68), (3, 1, .83)],
        (162, 768): [(2, 1, .32), (3, .75, .77)],
        (165, 768): [(2, 1, .33), (3, .75, .31)],
        # The printed stars leave half a beat and more empty in the closing
        # theme. The ten pianists of FOOT's note carry the bass across.
        (87, 0): [(0, 2, 1)],
        (181, 0): [(0, 2, 1)],
        (181, 768): [(2, 2, 1)],
    }
    pedal = [(int(r["bar"]), int(r["tick"]) / PPQ, int(r["length"]) / PPQ, 1.)
             for r in table("pedal") if (int(r["bar"]), int(r["tick"])) not in changes]
    for (bar, _), steps in changes.items():
        pedal.extend((bar, q, span, depth) for q, span, depth in steps)
    for first, last, depth in ((31, 33, .81), (57, 60, .83), (119, 121, .8),
                               (167, 170, .84)):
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
        # At the two octave calls the printed stars leave a half beat
        # empty. Let the broken bass carry across the high answers,
        # then clear on each new bass instead of damping in the rests.
        # The chord on the second downbeat is a quarter with a rest after
        # it. Lift there. The room holds it until the climb begins.
        carry = (start < reading.starts[5] and start != reading.starts[2]
                 or reading.starts[61] <= start < reading.starts[65]
                 or reading.starts[171] <= start < reading.starts[175])
        if 0 < following-end <= (.51 if carry else .25):
            intervals[i] = start,following,depth
    # Turn the foot at the thumb's B, while the finger still carries it.
    # This lets G, F sharp and D clear without damping the B at the
    # downbeat. Keep the same 14 ms between ankle gestures as below.
    pickup = next(s.arrival for s in reading.strokes if s.source == "3")
    # At the leap in bar 30 the little finger has to leave almost
    # immediately. Clear *into* the Eb, so the returning key passes
    # the damper to the foot before the thumb takes the high Bb.
    leap = reading.starts[30] + 1
    bass = next(s.arrival for s in reading.strokes if s.source == "699")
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
        if start == reading.starts[0]:
            stop = pickup + 2
        elif start == reading.starts[1]:
            down = pickup + 16
        if end == leap:
            stop = bass
        if start == leap:
            down = bass + 14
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
    events += [(frames(t), "una_corda", 0, v) for arc in shift_arcs(reading)
               for t, v in zip(arc, (1, 0))]
    for s in reading.strokes:
        if not (.1 <= s.velocity <= 5. and 0 < s.launch < s.up <= FINAL_LIFT_MS):
            raise ValueError(f"invalid stroke {s}")
        events.extend([(frames(s.launch), "note_on", s.key, round(at_string(s.velocity), 6)),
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
