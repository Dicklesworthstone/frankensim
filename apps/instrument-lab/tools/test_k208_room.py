import math
import unittest

import numpy as np

import k208_room as room


class Chamber(unittest.TestCase):
    def test_pair_in_free_space(self):
        """G1. With no reflections, recover 1/r and flight from the 1 m aperture."""
        for offset in (-.105, .105):
            distance = math.hypot(2.60, offset)
            impulse = room.trains('chamber', offset, order=0)
            expected = np.zeros(9)
            expected[1] = 1 / distance
            np.testing.assert_allclose(impulse.sum(axis=1), expected, atol=1e-8)
            delay = (distance - 1) * room.RATE / room.C
            self.assertLess(abs(np.argmax(abs(impulse[1])) - delay), 1)

    def test_direct_path_ownership(self):
        """G3. The point receivers already have their direct pressure."""
        for name, seat, expected in [('chamber', False, 1), ('chamber', True, 0), ('salon', False, 0)]:
            cells, _ = room.images(name, 0, order=2, seat=seat)
            self.assertEqual(np.all(cells == 0, axis=1).sum(), expected)
            if not expected:
                self.assertFalse(room.trains(name, 0, order=0, seat=seat).any())
