#!/usr/bin/env python3
"""Checks derive_cello_finger_loss.py on plucks whose loss is known, and the committed table."""
import unittest
from pathlib import Path

import numpy as np

import derive_cello_finger_loss as d

HERE = Path(__file__).parent


def row_of_plucks(first, count, taken):
    """Rising semitones of ten partials that die at .02 f + f0 (.15 + taken) dB/s, the first note with an open string's loss."""
    rng = np.random.default_rng(3)
    t = np.arange(int(4.4*d.RATE))/d.RATE
    notes = []
    for k in range(count):
        f0 = d.pitch_hz(first+k)
        rate = lambda n: .02*n*f0+f0*(.15+(taken if k else 0.))
        notes.append(sum(np.sin(2*np.pi*n*f0*t+n)/n*10**(-rate(n)*t/20) for n in range(1, 11))+1e-4*rng.standard_normal(len(t)))
    return np.concatenate([np.zeros(d.RATE//2), *notes])


class FingerLoss(unittest.TestCase):
    def test_reads_the_decay_it_was_given(self):
        rows = d.decays(row_of_plucks(43, 6, .2), 43)
        self.assertEqual(sorted({pitch for pitch, *_ in rows}), list(range(43, 49)))
        for pitch, n, hz, rate in rows:
            f0 = d.pitch_hz(pitch)
            given = .02*n*f0+f0*(.15+.2*(pitch > 43))
            self.assertAlmostEqual(rate, given, delta=.12*given)

    def test_finds_a_finger_that_takes_and_one_that_does_not(self):
        for taken in (0., .2):
            rows = [(first, *row) for first in (43, 50, 57) for row in d.decays(row_of_plucks(first, 8, taken), first)]
            found, low, high = d.finger_loss(rows)
            self.assertAlmostEqual(found, taken, delta=.03)
            self.assertLess(high-low, .06)

    def test_a_real_finger_takes_nothing_that_can_be_measured(self):
        rows = d.read(HERE/"cello-plucked-decay-iowa-2012.tsv")
        self.assertGreater(len(rows), 800)
        for string in (36, 43, 50, 57):
            self.assertLess(d.finger_loss([r for r in rows if r[0] == string])[2], .05, string)
        self.assertLess(d.finger_loss(rows)[2], .03)


if __name__ == "__main__":
    unittest.main()
