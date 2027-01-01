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
        heard = d.read(HERE/"open-string-decay-iowa.tsv")
        self.assertEqual([len(r) for r in rows.values()], [3]*4)
        self.assertEqual([np.shape(r) for r in heard.values()], [(2, 2)]*4)
        for line, (name, measured) in zip(card, rows.items(), strict=True):
            midi, *string = d.STRINGS[name]
            self.assertEqual(line[0], midi)
            np.testing.assert_allclose(line[1:4], d.rocking_loss(measured, string, d.CARDS[name])[:3], rtol=6e-3)
            # One number for both ends comes nearer to the nine partials than one cello does to another,
            # and the bench alone is far off.
            each = np.log([np.r_[low, b1+b2*(d.PARTIALS[6:]-1)**2] for b1, b2, *low in measured])
            miss = lambda c: np.sqrt(np.mean((np.log(d.rocking_rate(c, d.PARTIALS, string, d.CARDS[name]))-each.mean(axis=0))**2))
            self.assertLess(miss(line[3]), miss(0.))
            self.assertLess(line[4], .4)
            # The fundamental's own number lies between the two cellos before the microphone and holds more than air.
            each = [np.exp(np.mean(np.log(r))) for r in heard[name]]
            self.assertTrue(min(each) < line[5] < max(each), (name, each))
            self.assertAlmostEqual(line[5], np.prod(each)**.5, delta=1e-3)
            self.assertGreater(line[5], 2*d.air(string[0], *string[3:]))

    def test_an_end_that_rocks(self):
        tension, _, stiffness, *_ = d.CARDS["C"]
        density = d.STRINGS["C"][5]
        hz = np.geomspace(60., 7500., 30)
        np.testing.assert_allclose(d.taken(hz, tension, density, stiffness, 0.), 0., atol=1e-12)
        for c in (1e-6, 1e-4, 1e-2, 1.):
            share = d.taken(hz, tension, density, stiffness, c)
            self.assertTrue(np.all((share >= 0) & (share <= 1)))
        # Light friction on a line that hardly bends: the slope at a fixed end is twice the arriving one, so the end
        # takes c (2 k w)^2 / 2 of the arriving Z (2 pi f)^2 / 2 times w^2.
        omega, speed = 2*np.pi*200., np.sqrt(tension/density)
        light = 4*1e-7*(omega/speed)**2/np.sqrt(tension*density)
        self.assertAlmostEqual(d.taken(200., tension, density, 1e-9, 1e-13)/(light*1e-6), 1., delta=.02)

    def test_finds_the_rocking_it_was_given(self):
        for name, given in (("C", 4e-5), ("A", 9e-7)):
            string = d.STRINGS[name][1:]
            r = d.rocking_rate(given, np.arange(1., 21.), string, d.CARDS[name])
            b2 = (r[19]-r[13])/(19**2-13**2)
            found = d.rocking_loss([[r[13]-b2*13**2, b2, *r[:5], r[9]]], string, d.CARDS[name])[2]
            self.assertAlmostEqual(found/given, 1., delta=.06)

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
