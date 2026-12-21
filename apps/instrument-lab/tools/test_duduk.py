"""Player commands before the wind solve, on the 2 ms control clock."""
import unittest

import numpy as np

import duduk


class DudukPlayer(unittest.TestCase):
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
