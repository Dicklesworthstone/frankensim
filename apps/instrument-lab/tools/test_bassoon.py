"""Checks on the two clocks, ornament reading and commands to the player."""

import unittest
from fractions import Fraction

from bassoon import CODA, END, LEAD, chart, commands, perform, pitch, reading, score


class Allegro(unittest.TestCase):
    def test_staff_and_two_expositions(self):
        written = score()
        played, notes = reading()
        self.assertEqual(len(written), 111)
        self.assertEqual(len(played), 157)
        self.assertTrue(all(sum(m.beats for m in row) == 4 for row in written.values()))
        self.assertEqual(written[22][3].at, Fraction(1))
        self.assertEqual([n.midi for n in notes[:3]], [58, 62, 58])
        self.assertEqual([n.midi for n in notes[-3:]], [63, 60, 62])
        self.assertEqual(notes[-1].stop, CODA)
        self.assertEqual(END - LEAD, 335000)
        self.assertEqual(len(notes), 1072)
        self.assertEqual(played["1b"][0], 97900)
        self.assertNotEqual(played["1b"][1] - played["1b"][0], played["1"][1] - played["1"][0])
        self.assertEqual([n.midi for n in notes if n.label == "1b"], [58, 62, 58])
        self.assertTrue(all(a.stop <= b.start for a, b in zip(notes, notes[1:])))
        self.assertTrue({n.midi for n in notes} <= chart().keys())

    def test_tied_high_g_and_two_shakes(self):
        _, notes = reading()
        tied = next(n for n in notes if n.label == "63" and n.index == 1)
        after = notes[notes.index(tied) + 1]
        self.assertEqual(tied.midi, pitch("G4"))
        self.assertGreater(tied.stop - tied.start, 2500)
        self.assertLess(tied.stop, after.start)
        self.assertFalse(after.joined)
        for bar, opening in (("105", [60, 62, 60]), ("109", [58, 60, 62])):
            turn = [n for n in notes if n.label == bar and n.index == 1]
            self.assertEqual([n.midi for n in turn[:3]], opening)
            self.assertTrue(all(n.joined for n in turn[1:]))
            self.assertGreater(len({n.stop - n.start for n in turn}), 4)

    def test_corners_and_fingers_release_between_phrases(self):
        rows = list(perform(end=LEAD + 10300))
        self.assertTrue(all(len(r) == 19 and r[0] == 48 for r in rows))
        inhale = [i for i, row in enumerate(rows) if row[7] > 0]
        self.assertTrue(inhale)
        self.assertTrue(all(rows[i][8] > 0 for i in inhale))
        self.assertTrue(any(any(rows[i][9:]) for i in inhale))
        self.assertLess(inhale[-1], 9000)
        self.assertFalse(any(rows[9100][7:]))
        self.assertGreater(rows[9100][2], 0)

    def test_vent_changes_only_one_port(self):
        plain = list(perform(end=LEAD + 3100))
        vent = list(perform(True, end=LEAD + 3100))
        self.assertTrue(any(a != b for a, b in zip(plain, vent)))
        for a, b in zip(plain, vent, strict=True):
            self.assertEqual((a[0], a[1] | 4, *a[2:]), b)
        self.assertEqual(list(commands(plain)), list(commands(perform(end=LEAD + 3100))))


if __name__ == "__main__":
    unittest.main()
