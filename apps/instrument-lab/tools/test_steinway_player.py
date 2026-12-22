"""G0/G3. String construction and articulation, independent of rendered audio."""
import csv
import math
import unittest
from dataclasses import replace

from cello_alloy import yellow_gold
from steinway_alloy import axial_rigidities
from steinway_fingering import SCALE, plan
from steinway_player import INDIVIDUAL, Reading, pedal_arcs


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


class Opening(unittest.TestCase):
    def test_written_let_off_speeds_survive_chord_voicing(self):
        strokes = {s.source: s for s in Reading().strokes}
        for source, target in INDIVIDUAL.items():
            self.assertEqual(strokes[source].velocity, target, source)
        # Transfer from the singing left thumb to the right-hand line.
        self.assertGreater(strokes["6"].velocity, strokes["7"].velocity)
        self.assertGreater(strokes["12"].velocity, strokes["6"].velocity)
        self.assertLess(strokes["261"].velocity, strokes["279"].velocity)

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
