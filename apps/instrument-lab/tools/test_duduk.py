"""Player commands before the wind solve, on the 2 ms control clock."""
import unittest

import numpy as np

import duduk


class DudukPlayer(unittest.TestCase):
    def test_each_new_breath_releases_under_pressure_and_slurs_the_turn(self):
        """G0. One tip request per phrase, including the short pickup after C."""
        score = list(duduk.read())
        p = np.loadtxt(duduk.play(score, 424))
        self.assertEqual(p.shape, (212000, 11))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue((p[:, 0] == 96).all())
        self.assertTrue(((p[:, 7:] >= 0) & (p[:, 7:] <= 1)).all())
        pads = p[p[:, 6] >= 0]
        self.assertTrue((pads[:, 1].astype(int) & (1 << pads[:, 6].astype(int))).all())
        rest = 0
        for line in score:
            when, key = line['notes'][0]
            end = round(line['end'] * 500)
            stroke = p[rest:end, 4] > 0
            with self.subTest(phrase=line['title']):
                self.assertFalse(stroke[0] or stroke[-1])
                self.assertEqual(np.count_nonzero(np.diff(stroke)), 2)
                release = rest + np.flatnonzero(stroke)[-1] + 1
                self.assertLess(release, round(when * 500))
                self.assertGreater(p[release, 2], 0)
                if line['title'] in duduk.CRESTS:
                    self.assertEqual(key, 57)
                    high = next(t for t, note in line['notes'] if note == 67)
                    hand = p[round((high+.1)*500):round((high+.4)*500)]
                    self.assertTrue((hand[:, 1] == 898).all())
                    self.assertTrue((hand[:, 6] == 1).all())
                    if line['title'] in duduk.RISES:
                        lift = high + duduk.RISES[line['title']][3]
                        roll = p[round((lift-.05)*500):round((lift+.06)*500)]
                        self.assertTrue((roll[:, 1] == 898).all())
                        self.assertTrue((roll[:, 6] == 1).all())
                        self.assertTrue((np.diff(roll[:, 7]) >= 0).all())
                        self.assertGreater(np.count_nonzero(np.diff(roll[:, 7])), 35)
            rest = end

    def test_descents_leave_the_thumb_down_through_each_grace(self):
        """G0. No repeated A and no extra lift at the handoff to long D."""
        for line in duduk.read():
            crown = duduk.CROWNS.get(line['title'])
            if not crown:
                continue
            with self.subTest(phrase=line['title']):
                notes = line['notes']
                self.assertEqual([n for _, n in notes[-2:]], [69, 62])
                finger, strokes = crown[3:]
                # A brief release of the ring finger bridges the roll
                # of the thumb, then the pad returns before the turns.
                for ms, vent in ((-60, False), (-40, True), (-18, False)):
                    mask, pad, lift = duduk.transition(
                        notes, notes[-1][0]+ms/1000, len(notes)-2, crown)
                    self.assertEqual(bool(mask & 8), vent)
                    self.assertFalse(mask & 4)
                    self.assertEqual(pad, 0)
                    self.assertTrue(0 < lift < 1)
                heights = []
                for ms in range(0, 300, 2):
                    mask, pad, lift = duduk.transition(
                        notes, notes[-1][0]+ms/1000, len(notes)-1, crown)
                    self.assertEqual(mask & ~((1 << finger) | 1), duduk.CHART[62][0])
                    if ms >= 36:
                        self.assertFalse(mask & 1 and (pad != 0 or lift > 0))
                    heights.append(lift if pad == finger else float(mask >> finger & 1))
                self.assertEqual(np.count_nonzero(np.diff(np.array(heights) > 0)), 2*len(strokes))
                self.assertEqual(heights[-1], 0)

    def test_next_fingering_does_not_shorten_the_breath_attack(self):
        """G3. Change only the destination of the same sustained C sharp."""
        line = next(row for row in duduk.read() if row['title'] == 'Three steps')
        line.update(end=3.5, effort=[(1., .24), (3.5, .72)])

        def entry(dest):
            phrase = dict(line, notes=[(1., 61), (3., dest)])
            return np.loadtxt(duduk.play([phrase], 2))

        rising, falling = entry(62), entry(59)
        self.assertGreater(rising[:, 4].max(), 0)  # tongue on the reed
        np.testing.assert_array_equal(rising[:, 2:6], falling[:, 2:6])

    def test_pad_stays_over_c_sharp_through_the_lip_turns(self):
        """G0. The next pad must still be sealed at the second lip curl."""
        line = next(row for row in duduk.read() if row['title'] == 'Three steps')
        peak = duduk.TURNS[line['title']][-1][0]
        controls = np.loadtxt(duduk.play([line], int(peak) + 1))
        mask, _, _, _, _, finger, travel = controls[round(peak * 500), 1:8]
        self.assertEqual(mask, duduk.CHART[61][0])
        self.assertEqual(finger, 5)
        self.assertTrue(0 < travel < 1)
