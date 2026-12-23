"""G0/G3. String construction and articulation, independent of rendered audio."""
from collections import defaultdict
import csv
import math
from statistics import median
import unittest
from dataclasses import replace

from cello_alloy import yellow_gold
from steinway_alloy import axial_rigidities
from steinway_fingering import SCALE, plan
from steinway_player import (ACCOMPANY, INDIVIDUAL, REACH, SHIFT, SHIFTING, Reading, at_string,
                             pedal_arcs, reach, shift_arcs)


# Bars in which the reading has a pitch that the engraving does not.
VARIANTS = {21, 22, 26, 38, 52, 53, 80, 83, 85, 109, 114, 140, 148, 182, 183, 186, 188}


class Construction(unittest.TestCase):
    def test_the_core_carries_tension_even_in_the_wound_bass(self):
        # A solid circular core has (EA)^2 = 4 pi E (EI). The measured
        # composite line mass in the scale includes the slipping wrap.
        steel = dict(axial_rigidities())
        metal = yellow_gold()
        gold = dict(axial_rigidities(metal))
        self.assertEqual(sorted(steel), list(range(21, 109)))
        self.assertEqual(gold.keys(), steel.keys())
        with SCALE.open() as file:
            for row in csv.DictReader(line for line in file if not line.startswith("#")):
                key = int(row["midi"])
                e = 212e9 if key <= 40 else 202e9
                ei = float(row["flexural_rigidity_nm2"])
                self.assertAlmostEqual(steel[key]**2/(4*math.pi*e*ei), 1., places=12)
                self.assertAlmostEqual(gold[key]/steel[key], metal.young/e, places=12)


class LeftFoot(unittest.TestCase):
    def test_the_action_moves_only_between_strokes(self):
        reading = Reading()
        launches = sorted(s.launch for s in reading.strokes)
        arcs = list(shift_arcs(reading))
        self.assertEqual(len(arcs), len(SHIFT))
        for a, b in arcs:
            for t in (a + SHIFTING[0], b - SHIFTING[1]):
                self.assertGreater(min(abs(t - x) for x in launches), 9.)
        # Every stroke of the quiet pages, none of the climaxes.
        for bars, held in (((9, 122, 128, 133, 168), {True}),
                           ((1, 29, 63, 109, 137, 173, 204), {False})):
            for bar in bars:
                self.assertEqual({any(a < s.launch < b for a, b in arcs)
                                  for s in reading.strokes if s.bar == bar}, held, bar)


class Opening(unittest.TestCase):
    def test_written_let_off_speeds_survive_chord_voicing(self):
        strokes = {s.source: s for s in Reading().strokes}
        for source, target in INDIVIDUAL.items():
            s = strokes[source]
            if s.voice in ("song", "turn"):
                self.assertEqual(s.velocity, reach(target), source)
            else:
                self.assertGreaterEqual(s.velocity, reach(target), source)
        # Transfer from the singing left thumb to the right-hand line.
        self.assertGreater(strokes["6"].velocity, strokes["7"].velocity)
        self.assertGreater(strokes["12"].velocity, strokes["6"].velocity)
        self.assertLess(strokes["261"].velocity, strokes["279"].velocity)

    def test_accompaniment_keeps_the_share_measured_on_pianists(self):
        strokes = Reading().strokes
        self.assertLessEqual(max(s.velocity for s in strokes), REACH)
        # G3. Every voice of a full loud bar, on the authored scale.
        bar = [s for s in strokes if s.bar == 3]
        lead = median(s.velocity for s in bar if s.voice == "song")
        for hand, (_, share) in ACCOMPANY.items():
            part = [s.velocity for s in bar if s.hand == hand and s.voice != "song"]
            self.assertGreater(median(part)/lead, .93*share, hand)
            self.assertLess(max(part), lead, hand)

    def test_reported_speeds_become_the_speeds_at_the_strings(self):
        # The map keeps the order of all strokes and has no step at its
        # lower end. Only quiet strokes lose much of their speed.
        speeds = [.05 + .01*i for i in range(600)]
        met = [at_string(v) for v in speeds]
        self.assertTrue(all(b > a > 0 for a, b in zip(met, met[1:])))
        self.assertAlmostEqual(at_string(.35-1e-9), at_string(.35+1e-9), places=6)
        self.assertLess(at_string(.5)/.5, .6)
        self.assertGreater(at_string(4.)/4., 1.)
        # The strings are met when the reading says, however fast.
        for s in Reading().strokes[:200]:
            self.assertAlmostEqual(s.launch + 2/at_string(s.velocity), s.arrival, places=6)

    def test_the_opening_slurs_are_set_down(self):
        reading = Reading()
        top = defaultdict(list)
        for s in reading.strokes:
            if s.voice == "song":
                top[s.bar].append(s)
        # The printed slur leans on the last chord of the bar and ends
        # on the next downbeat. The climb then passes both.
        for bar in (2, 6, 10):
            end = top[bar][0]
            self.assertLess(end.velocity, .87*top[bar-1][-1].velocity, bar)
            self.assertLess(top[bar][1].velocity, end.velocity, bar)
            self.assertGreater(top[bar][-1].velocity, end.velocity, bar)
        # A rest follows the first of them. No finger and no pedal
        # bridges it.
        chord = [s for s in reading.strokes if s.source in map(str, range(19, 26))]
        climb = next(s for s in reading.strokes if s.source == "26")
        held, following = list(pedal_arcs(reading))[4:6]
        self.assertLess(chord[0].arrival, held[0])
        self.assertLess(held[1], climb.launch - 100.)
        self.assertGreater(following[0], held[1] + 100.)
        self.assertLess(max(s.up for s in chord), climb.launch - 100.)

    def test_finger_holds_through_the_answer_after_the_pedal_clears(self):
        reading = Reading()
        line = reading.strokes[:13]
        placed = plan(line)
        self.assertGreater(placed[0]["approach"], 0.)
        self.assertEqual([g["approach"] for g in placed[1:5]], [0.] * 4)
        long_note = line[4]
        self.assertEqual((long_note.key, placed[4]["digit"]), (66, 4))
        first, second, *_ = pedal_arcs(reading)
        self.assertLess(line[3].arrival, first[1])
        self.assertLess(first[1], second[0])
        self.assertLess(second[0], placed[3]["up"])
        self.assertLess(placed[3]["up"], long_note.arrival)
        self.assertGreater(second[1], max(s.arrival for s in line[5:8]))
        self.assertLess(max(s.arrival for s in line[5:8]), placed[4]["up"])
        self.assertLess(placed[4]["up"], line[8].launch)
        self.assertLess(placed[4]["up"], long_note.up)
        # G3. A written rest before the answer overrides that overlap.
        short = line.copy()
        short[4] = replace(long_note, up=line[5].launch - 100.)
        self.assertLess(plan(short)[4]["up"], short[4].up)

    def test_every_written_note_is_struck_or_held(self):
        # The engraving's MIDI file strikes a tied note again. The pianist
        # does not, and keeps the key down for the whole written span.
        reading = Reading()
        struck = {(r["id"].split(".")[0], int(r["key"])) for r in reading.reading}
        sounding = defaultdict(list)
        for s in reading.strokes:
            sounding[s.key].append((s.arrival, s.up))
        silent = set()
        for i, n in reading.notes.items():
            if n.bar not in reading.starts or n.length < 48 or (i, n.key) in struck:
                continue
            middle = reading.time(reading.starts[n.bar] + (n.tick+n.length/2)/384)
            if not any(a <= middle <= up for a, up in sounding[n.key]):
                silent.add(n.bar)
        # Kissin has other notes than this engraving in these bars.
        self.assertEqual(silent, VARIANTS)
        # D sharp resolves to E, and bar 107 opens on the whole chord.
        for bar, key in ((65, 64), (107, 72), (107, 76), (107, 80), (136, 80), (140, 77)):
            self.assertTrue(any(s.bar == bar and s.key == key for s in reading.strokes), (bar, key))
        held = next(s for s in reading.strokes if s.bar == 78 and s.key == 67 and s.arrival > 212000)
        self.assertGreater(held.up, reading.time(reading.starts[78]+2.9))

    def test_no_finger_is_held_through_its_next_attack(self):
        reading = Reading()
        line = reading.strokes
        grips = {}
        release = {}
        for stroke, grip in zip(line, plan(line), strict=True):
            digit = (grip["hand"], grip["digit"])
            grips[stroke.source] = (digit, grip["up"])
            for owner in (digit, stroke.key):
                self.assertLess(release.get(owner, 0.), stroke.launch, stroke.source)
                release[owner] = grip["up"]
            self.assertGreater(grip["up"], stroke.launch, stroke.source)

        self.assertEqual([grips[k][0] for k in ("2889", "2890")], [("R", 5), ("R", 4)])
        hand, up = grips["699"]
        self.assertEqual(hand, ("L", 5))
        bass = next(s for s in line if s.source == "699")
        leap = next(s for s in line if s.source == "701")
        # Time the change *during* the short finger contact. The lever
        # is still rising as the foot takes the bass from the fifth.
        self.assertTrue(any(bass.arrival < down < up < leap.arrival < end
                            for down, end, _ in pedal_arcs(reading)))


if __name__ == "__main__":
    unittest.main()
