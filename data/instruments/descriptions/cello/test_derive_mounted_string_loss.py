#!/usr/bin/env python3
"""Checks derive_mounted_string_loss.py on strings whose loss is known, and the committed card."""
import unittest
from pathlib import Path

import numpy as np

import derive_mounted_string_loss as d

HERE = Path(__file__).parent


class MountedString(unittest.TestCase):
    def test_finds_the_loss_it_was_given(self):
        for name, given in (("C", (2e-3, .3)), ("A", (6e-4, .05))):
            string = d.STRINGS[name][1:]
            r = d.rate(given, np.arange(1., 21.), *string)
            # The source's law through two partials stands for the high ones.
            b2 = (r[19]-r[13])/(19**2-13**2)
            row = [r[13]-b2*13**2, b2, *r[:5], r[9]]
            np.testing.assert_allclose(d.own_loss([row], string)[0], given, rtol=.06)

    def test_air_is_left_out_and_small(self):
        # Stokes's drag alone: a fine wire in air at 1 kHz loses more than a heavy string.
        self.assertGreater(d.air(1000., .1e-3, 2.5e-4), 5*d.air(1000., .7e-3, .016))
        self.assertLess(d.air(65.4, *d.STRINGS["C"][4:]), .05)

    def test_the_card(self):
        card = np.loadtxt(HERE/"mounted-string-loss.tsv", skiprows=3)
        rows = d.read(HERE/"open-string-decay-percival-2013.tsv")
        self.assertEqual([len(r) for r in rows.values()], [3]*4)
        for line, (name, measured) in zip(card, rows.items(), strict=True):
            midi, *string = d.STRINGS[name]
            self.assertEqual(line[0], midi)
            np.testing.assert_allclose(line[1:3], np.exp(np.log(d.own_loss(measured, string)).mean(axis=0)), rtol=1e-3)
            # The three cellos agree among themselves better than with the bench.
            self.assertLess(line[3:].max(), 1.8)

    def test_the_violins_card(self):
        violin = HERE.parent/"violin"
        card = np.loadtxt(violin/"mounted-string-loss.tsv", skiprows=3)
        rows = d.read(violin/"open-string-decay-percival-2013.tsv")
        self.assertEqual([len(r) for r in rows.values()], [5]*4)
        for line, (name, measured) in zip(card, rows.items(), strict=True):
            midi, *string = d.VIOLIN[name]
            self.assertEqual(line[0], midi)
            np.testing.assert_allclose(line[1:3], d.shared_loss(measured, string)[0], rtol=2e-2)
            # Air and bridge alone hold the tenth partial far too long.
            tenth = np.exp(np.mean([np.log(row[-1]) for row in measured]))
            self.assertLess(d.rate((0., 0.), 10., *string), .55*tenth)
            self.assertAlmostEqual(np.log(d.rate(line[1:3], 10., *string)/tenth), 0., delta=.35)
        # The steel E's bending loss is not known; it is too stiff to matter.
        self.assertLess(card[:, 3].max(), 1.3)
        self.assertLess(card[:3, 4].max(), 1.3)
        self.assertGreater(card[3, 4], 5.)


if __name__ == "__main__":
    unittest.main()
