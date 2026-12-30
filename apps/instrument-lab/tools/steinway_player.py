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

import numpy as np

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
    chance: float = 0.  # unevenness of this one blow, dB. See EVEN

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
        chance = np.random.default_rng(284)
        self._phrase()
        self._scatter(chance)
        self._single()
        self._swell()
        self._accent()
        self._spread(chance)
        self._return()
        self._catch()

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
        elif n.hand == "L" and n.bar in (12, 13, 14, 21, 35, 60, 68, 98, 110, 111, 112, 123, 131, 142, 170, 178):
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
            s.velocity = TOUCH*reach(s.velocity)

    def _phrase(self):
        """Level of the stretches and of each hand. See op58.md, Levels."""
        level = {r["id"]: float(r["level"]) for r in table("level")}
        for s in self.strokes:
            s.velocity = min(REACH, s.velocity*10**(level[s.source]/20))

    def _single(self):
        """Voicing, bass arrivals and single blows, dB at the string."""
        own = {r["id"]: float(r["own"]) for r in table("level")}
        for s in self.strokes:
            met = max(.08, at_string(s.velocity))*10**(own[s.source]/20)
            s.velocity = min(REACH, reported(met))

    def _swell(self):
        """Widen the rise and fall of each hand inside a phrase. See SWELL."""
        for hand in "LR":
            part = [s for s in self.strokes if s.hand == hand]
            at = np.array([s.arrival/1000 for s in part])
            level = np.array([20*math.log10(at_string(s.velocity)) for s in part])
            wave = smooth(at, level, .3) - smooth(at, level, 2)
            for s, more in zip(part, (SWELL-1)*wave):
                met = max(.08, at_string(s.velocity))*10**(more/20)
                s.velocity = min(REACH, reported(met))

    def _accent(self):
        """Widen the accents inside the accompaniment. See ACCENT."""
        part = [s for s in self.strokes if s.voice not in ("song", "turn")]
        at = np.array([s.arrival/1000 for s in part])
        level = np.array([20*math.log10(max(.08, at_string(s.velocity))) - s.chance for s in part])
        for s, t, own in zip(part, at, level):
            near = level[np.abs(at-t) < .75]
            if len(near) >= 4:
                met = max(.08, at_string(s.velocity))*10**((ACCENT-1)*(own-near.mean())/20)
                s.velocity = min(REACH, reported(met))

    def _free(self):
        """Strokes that take part in the unevenness of a hand."""
        free = [s for s in self.strokes
                if s.voice != "turn" and not AS_READ[0] <= s.arrival < AS_READ[1]]
        return sorted(free, key=lambda s: ROLLED.get(s.source, s.arrival))

    def _scatter(self, chance):
        """No two blows of a finger are quite alike. See EVEN."""
        running = set()
        for hand in "LR":
            line = sorted((s for s in self.strokes if s.hand == hand), key=lambda s: s.arrival)
            for i in range(2, len(line)-2):
                steps = [b.arrival-a.arrival for a, b in pairwise(line[i-2:i+3])]
                if min(steps) >= 50 and max(steps) <= 250:
                    running.add(id(line[i]))
        for s in self._free():
            spread = EVEN["running" if id(s) in running else "song" if s.voice == "song" else "rest"]
            level = float(np.clip(dice(s, chance).normal(), -2.5, 2.5))*spread
            s.velocity = min(REACH, s.velocity*10**(level/20))
            s.chance = level
            if s.source in VACANT:
                chance.normal()

    def _spread(self, chance):
        """The fingers of a hand go down together. A softer hammer arrives later.

        The reading cannot part strokes closer than UNREAD. Where it
        parts them, its order stands.
        """
        grips = defaultdict(list)
        for s in self._free():
            n = self.notes[s.source.split(".")[0]]
            grips[n.bar, n.tick, s.hand].append(s)
        for grip in grips.values():
            first = max(grip, key=lambda s: s.velocity)
            own = chance.normal(0, FINGER)
            for s in grip:
                if s is not first and abs(s.arrival-first.arrival) <= UNREAD:
                    stray = np.clip(dice(s, chance).normal(0, FINGER)-own, -20, 20)
                    s.arrival = int(round(first.arrival + travel_time(s.velocity)
                                          - travel_time(first.velocity) + stray))
                if s.source in VACANT:
                    chance.normal()
        self.strokes.sort(key=lambda s: s.arrival)

    def _return(self):
        """Ask no more of the lever and the hand than they can do in time."""
        floor = reported(RETURN)
        last = {}
        for s in self.strokes:
            before = last.get(s.key)
            if before and s.arrival-before.arrival < 1000:
                s.velocity = max(s.velocity, floor)
            last[s.key] = s
        for hand in "LR":
            line = [s for s in self.strokes if s.hand == hand]
            for i, s in enumerate(line):
                near = [q for q in line[max(0, i-12):i] if 60 < s.arrival-q.arrival < 700]
                grip = [q.key for q in near if q.arrival > near[-1].arrival-40]
                if grip and min(abs(key-s.key) for key in grip) >= 7:
                    s.velocity = max(s.velocity, floor)
        for s in self.strokes:
            if s.source in LEAPS:
                s.velocity = min(REACH, s.velocity/TOUCH)
            elif s.source in CROSSINGS:
                s.velocity = max(s.velocity, floor)

    def _catch(self):
        """Keep a key down until the right foot has caught its string. See CATCH."""
        free = [(down+CLEARS, up-STOPS) for down, up, _ in pedal_arcs()]
        begins = [a for a, _ in free]
        following = {}
        for s in reversed(self.strokes):
            after = following.get(s.key)
            following[s.key] = s
            i = bisect_right(begins, s.up)
            if s.source in CUT or i == len(free) or (i and s.up < free[i-1][1]):
                continue
            until = begins[i] + HOLD
            if after:  # the same rest as in _play before the key speaks again
                until = min(until, after.launch - min(66, 22 + .5*after.travel))
            if begins[i] - s.up <= CATCH and until > s.up:
                s.up = until


# In a pedal change the foot comes down after the hand, and the finger keeps its
# key until the dampers are off its string again. The solved lever frees the
# strings CLEARS ms after a press begins and stops them STOPS ms before its lift
# ends. A key that would come up at most CATCH ms too early waits HOLD ms past
# that instant. Most of the ten performances in op58.md let these notes ring. At
# the strokes in CUT most of them do not: there the finger lets go as written.
CLEARS, STOPS, CATCH, HOLD = 36, 27, 100, 12
# After each of these one stroke was taken out of the reading. Its place in the
# random sequence stays empty, so that every other stroke keeps its own draw.
VACANT = {"3229", "4403"}
# This stroke was put in later, for the same reason with a sequence of its own.
ADDED = {"1455.01"}
# The left hand's chord at the start of bar 11 was first read as struck together
# and is rolled now. In the random sequence its notes keep those first places (ms).
ROLLED = {"223": 22847, "224": 22866, "225": 22885}


def dice(stroke, chance):
    """The random sequence that a stroke draws from."""
    if stroke.source not in ADDED:
        return chance
    return np.random.default_rng([284, *map(int, stroke.source.split("."))])


CUT = set("""
471 477 539 682 755 773 772 861 1030 1155 1258.21 1335 1346 1345 1658 1779 2153
2245 2263 2269 2281 2395 2528 2533 2587 2598 2611 2634 2632 2631 2694 2704 2761
2906 2913 3087 3095 3104 3111 3118 3161 3159 3321 3344 3342 3343 3517 3562 3664
3952 3958 4198 4725""".split())

# Hammer speeds of 22 pianists on one measured concert grand, read from
# figure 6 of W. Goebl, J. Acoust. Soc. Am. 110, 563 (2001): the other
# voices as a share of the melody, where the melody arrives at 1.05 and
# at 1.73 m/s. By the same paper performers stay below about 4.26 m/s.
ACCOMPANY = {"R": (.66, .68), "L": (.55, .61)}
REACH = 4.26


def reach(speed):
    """Bring the loud end of the authored scale into the measured range."""
    return speed if speed < 2 else 2 + (speed-2) * (REACH-2) / (4.98-2)


# How firmly the whole movement is touched. The authored table and the lists
# below strike too hard. With .777 the median stroke equals the median of ten
# recorded performances (MAESTRO v3.0.0, see op58.md), on the scale that their
# recording pianos print. Phrases, voices and single strokes: the table level.
TOUCH = .777

# The level table comes from what ten performances have in common. What all of
# them share swells less inside a phrase than any one of them does: between
# Gaussian means of .3 and 2 s the hammer level of a hand moves by 1.4 dB
# (standard deviation), theirs by 1.6 to 2.1. Widened by this factor, and
# after the limits of the hand, it moves by 1.8 dB.
SWELL = 1.45

# The same table evens out the accompaniment. Ten performances share accents in
# it, each stroke taken against the others within .75 s. Any one of the ten
# follows the accents of the other nine by a factor of .77 to 1.22, mean 1.0.
# The table followed them by .71. Widened by this factor it follows by 1.0. The
# melody follows by .94 and is left alone, and so is the chance in EVEN.
ACCENT = 1.45

# Unevenness of single blows against their neighbours, dB. The robust standard
# deviation in the same ten performances. A fast line of single notes is evener.
EVEN = {"song": 1.29, "rest": 1.73, "running": 1.04}

# Each hammer takes its own time from the start of the press to the string, ms.
# Power law through the seven means of figure 4 of Goebl (2001). FINGER is the
# scatter left over in the ten performances, ms.
TRAVEL = 85.8, -.562
FINGER, UNREAD = 5.7, 12

# The crescendo in repeated chords, ms. Heard twice against the plain reading,
# the unevenness lost twice.
AS_READ = 364_700, 373_500

# m/s at the string for a key struck again within a second, and for a hand that
# has just jumped a fifth or more. concert_action refuses some softer returns
# (seven of 272, at .42 and below) because the lever has not settled.
RETURN = .47
# These end a leap at the speed of the table. A softer press takes longer than
# the arm leaves it.
LEAPS = {"290", "305", "2759", "2762"}
# A thumb that comes straight from another key (twice), a low G after a tenth.
CROSSINGS = {"1858", "2149", "4483"}


def smooth(at, x, spread):
    """Gaussian mean of x over the seconds at."""
    out = np.empty(len(x))
    for i in range(0, len(x), 400):
        near = np.exp(-.5*((at[i:i+400, None]-at[None])/spread)**2)
        out[i:i+400] = near@x/near.sum(1)
    return out


def travel_time(speed):
    """From the start of the press to the string, ms, for a reported speed."""
    return TRAVEL[0]*speed**TRAVEL[1]


# Hammer speed at the strings against the reported scale: GAIN*(speed-LOST)
# above KNEE, a constant ratio below. See at_string().
GAIN, LOST, KNEE = 1.035, .12, .24


def at_string(speed):
    """Hammer speed at the strings for a speed on the reported scale, m/s.

    Computer-monitored grands print v = 2^((n-52)/25), a map from MIDI
    velocity n that W. Goebl & R. Bresin chose for their data (J. Acoust.
    Soc. Am. 114, 2273 (2003), note 11). Their figure 7a has the peak
    levels a Boesendorfer and a Yamaha grand really made at each n: quiet
    notes are quieter than the map says, by a speed LOST.

    LOST is FITTED. It is the offset with which the partials up to 4.5
    kHz in recordings of three recitals (MAESTRO v3, concert-quality
    grands) grow with n as those of the simulation grow with hammer speed.
    Read from figure 7a at C4 and C5 it was .24, which left soft notes too
    quiet at the string. GAIN keeps the speed of a stroke of 2.17 m/s
    (n = 80) where figure 7a puts it. Below KNEE keep the last ratio.
    """
    if speed > KNEE:
        return GAIN*(speed-LOST)
    return speed*GAIN*(KNEE-LOST)/KNEE


def reported(met):
    """The speed on the reported scale that at_string() turns into met."""
    if met > GAIN*(KNEE-LOST):
        return LOST + met/GAIN
    return met*KNEE/(GAIN*(KNEE-LOST))


CANTABILE = {*range(41, 61), *range(76, 84), *range(151, 171), *range(186, 194)}
# Pressure of the hand through each ornament relative to the moving phrase,
# and the share of the gap to hold before lifting. At 52 the B returns with
# less weight each time. At 55 let the auxiliary take the lead in the middle,
# then lean through the last E sharp. The return at 165 stretches in two waves.
TURNS = {
    "1183": ((1.08, .83, .97, .80, .93, .76, .89, .79, .86, .73, .98), .83),
    "1258": ((1.03, .90, .99, .80, .91, .78, .84, .76, .82, .79, .75, .87, .81,
              .91, .85, .95, .88, .83, .94, .80, .90, .78, .85, .82, .89, 1.03), .78),
    # One emerges from silence. The other yields to the right-hand octaves.
    "2163": ((.81, .74, .85, .78, .94, .83, .99, .89, 1.06, .91, .96, .81, .93), .84),
    "2346": ((1.02, .93, .95, .82, .90, .74, .84, .69, .77, .73, .85, .75,
              .93, .79, .88, .72, .81), .76),
    "3380": ((.94, .79, 1.03), .93),
    "3828": ((.93, .76, .87, .85, .99, .88, .96, .81, .91, .78, 1.07), .87),
    "3897": ((1.04, .94, .99, .81, .91, .80, .86, .75, .82, .72, .91,
              .86, .97, .81, .92, .88, .79, .96), .82),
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
    # Let F sharp go in time for the jack to reset before the same key
    # speaks again (rehearsed on the key action).
    "4195": 483003,
}


# The left foot, as (bar, quarter) down and up. The engraving has no mark for
# it. Eight of the ten pianists in op58.md use the soft pedal, and in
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


# The right foot, ms: its way down, its way up, and how long before the
# table's "up" it begins to rise.
FOOT_DOWN, FOOT_UP, FOOT_LEAD = 180., 112., 92.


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


def pedal_arcs():
    """Down and up in ms and the depth of each press of the right foot."""
    for row in table("foot"):
        yield float(row["down"]), float(row["up"]), float(row["depth"])


def pedal_presses():
    """Start, end, depth and the time the foot takes down and up, in ms.

    A foot is not a switch. In twelve competition performances of this movement
    (MAESTRO v3.0.0, 11,775 pedal changes) the pedal is let go in 58 ms and
    pressed in 80, 10 to 90 % of the way, medians. The solved ankle keeps to
    that with FOOT_DOWN and FOOT_UP. The felts still meet the strings where the
    table puts them, so the foot starts to rise FOOT_LEAD earlier. A pedal too short
    for both is a quicker foot, never a shallower one.
    """
    for down, up, depth in pedal_arcs():
        press = min(FOOT_DOWN, max(60., up - FOOT_LEAD - down))
        end = up - FOOT_LEAD + FOOT_UP
        yield down, end, depth, press, min(FOOT_UP, end - down - press)


def pedal_moves():
    """The same presses as an intention, every 5 ms while the foot moves."""
    presses = list(pedal_presses())

    def reach(t, press):
        down, end, depth, fall, rise = press
        part = [min(1., max(0., x)) for x in ((t - down)/fall, (end - t)/rise)]
        return depth * min(.5 - .5 * math.cos(math.pi * x) for x in part)

    ticks = {}
    for i, press in enumerate(presses):
        down, end, _, fall, rise = press
        for start, length in ((down, fall), (end - rise, rise)):
            for j in range(1, int(length // 5) + 1):
                t = start + 5*j
                ticks[frames(t)] = t, max(reach(t, p) for p in presses[max(0, i-1):i+2])
        ticks[frames(end)] = end, max(reach(end, p) for p in presses[max(0, i-1):i+2])
    yield from (ticks[n] for n in sorted(ticks))


def compile_score(out, dry=False):
    reading = Reading()
    pedal = [] if dry else list(pedal_moves())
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
