"""Run with python3 -B -m unittest violin_test from instrument-lab/tools."""
import os
from pathlib import Path
import unittest

import numpy as np
from scipy.io import wavfile

from violin import BRIDGE, MESH, RATE, bow, instrument, shell
from violin_player import score, events, perform
from violin_fields import edge_states, encode


class Chaconne(unittest.TestCase):
    def test_written_voices_and_rolls(self):
        """G3. Do not lose an inner voice when resolving the two signs."""
        bars = list(score())
        self.assertEqual([b for b, _ in bars], list(range(1, 258)))
        self.assertEqual(sum(len(ns) for _, ns in bars), 3085)
        played = list(events())
        for b, notes in bars:
            emitted = [(u, ks) for bar, u, _, ks, *_ in played if bar == b]
            for t, k, n in notes:
                self.assertTrue(any(t <= u < t+n and k in ks for u, ks in emitted), (b, t, k))
        self.assertEqual([ks for b, u, _, ks, *_ in played if b == 89 and 24 <= u < 36],
                         [[65], [62], [81], [62]])

    def test_one_ribbon(self):
        """G0. All driven points fit on the same bow and straddle at most one gap."""
        wires, _, _ = instrument()
        x, hands, bars, notes = perform(wires)
        axial, _, _, offsets = bow(wires)
        self.assertEqual(len(notes), 3704)
        self.assertLessEqual(hands[:, :, 3].sum(axis=1).max(), 2.3+1e-12)
        # The opening holds F under A and then echoes A on D.
        self.assertTrue(np.all(hands[300:1600, 1:3, 3] > 0))
        self.assertEqual(notes[3][2:], (1, 7))
        # A bow reversal should not split the opening slurred run.
        run = hands[bars[84]+60:bars[84]+500, 0, 2]
        self.assertTrue(np.all(run*run[0] > 0))
        self.assertGreater(x.min()+offsets.min(), 0)
        self.assertLess(x.max()+offsets.max(), axial[-1])
        self.assertEqual(len(x), bars[-1]+1801)
        np.testing.assert_allclose(np.diff(x)*1000, hands[1:, 0, 2], atol=1e-12)
        self.assertLessEqual(abs(hands[:, :, 2]).max(), .8)
        self.assertTrue(np.all((hands[:, :, 0] > 0) & (hands[:, :, 0] <= 1)))
        for i, j in [(0, 2), (0, 3), (1, 3)]:
            self.assertFalse(np.any(hands[:, i, 3]*hands[:, j, 3]))

    def test_station_events(self):
        """G0. Carry grip, slip and lift even below the plot resolution."""
        loads = np.array([[0., 0, 0, 0], [.2, .3, .3, 0], [0, 0, 0, .7], [.5, 0, 0, 0]])
        tag = edge_states(loads, np.array([0., .3, 1, 0]),
                          np.array([0., 1e-8, 0., -1.]), np.array([0., 0., 2., -1.]))
        np.testing.assert_array_equal(tag, [0, 32+2+4, 64+1, 16+8])
        np.testing.assert_array_equal(encode(np.array([0., 1e-8, 1., -1.]), 1.), [0, 0, 127, -127])
        with self.assertRaises(ValueError):
            encode(np.array([1.2]), 1.)

    def test_cavity_and_notches(self):
        """G1. Independently integrate the air volume. Reject a doubled air charge."""
        source = MESH.table.read_bytes()
        measured = float(next(s.split()[1] for s in source.decode().splitlines()
                              if s.startswith("cavity\t")))
        _, weights = shell.cavity_points(source, MESH.step, rib_nodes=MESH.rib_nodes)
        self.assertLess(abs(weights.sum()/measured-1), .01)
        self.assertGreater(abs(2*weights.sum()/measured-1), .9)
        self.assertLess(np.linalg.norm(BRIDGE-MESH.contacts[:, 0], axis=1).max(), .0006)

    def test_material_and_twist(self):
        """G3. A one-section substitution changes wave speed and displaced air."""
        a, air, _ = instrument()
        b, other, _ = instrument(True)
        np.testing.assert_array_equal(a[:3], b[:3])
        np.testing.assert_array_equal(air[:3], other[:3])
        self.assertGreater(b[3, 1], a[3, 1])
        self.assertFalse(np.array_equal(air[3], other[3]))
        near = a[3, 6]-bow(a)[1][0]/(2*np.sqrt(3))
        samples = near*RATE/(a[3, 0]*a[3, 7])
        self.assertGreater(samples, 0)
        self.assertLess(samples, 1)
        old = (.034-bow(a)[1][0]/(2*np.sqrt(3)))*RATE/(a[3, 0]*a[3, 7])
        self.assertLess(1, old)
        self.assertLess(old, 2)

    @unittest.skipUnless(os.environ.get("VIOLIN_TAKE"), "supply the completed mechanical solve")
    def test_decoded_performance(self):
        """G3. Inspect actual contacts, open A after the roll, and free decay."""
        src = Path(os.environ["VIOLIN_TAKE"])
        hands = np.load(src/"hands.npz")
        load = np.memmap(src/"contact.bin", "<f4", "r").reshape(-1, 4)
        rate, pressure = wavfile.read(src/"room32.wav", mmap=True)
        self.assertEqual(rate, RATE)
        self.assertEqual(len(pressure), len(load)*16)
        self.assertEqual(len(pressure), (hands["bars"][-1]+1800)*96)
        self.assertEqual(len(hands["notes"]), 3704)
        gallery_rate, gallery = wavfile.read(src/"gallery.wav", mmap=True)
        self.assertEqual(gallery_rate, rate)
        self.assertEqual(gallery.shape, pressure.shape)
        for mic in (pressure, gallery):
            self.assertLess(float(mic.max()), 1)
            self.assertGreater(float(mic.min()), -1)
        self.assertFalse(np.array_equal(gallery[:rate], pressure[:rate]))
        for a, b, i, _ in hands["notes"]:
            self.assertGreater(load[a*6:b*6, i].mean(), 0)
        a = pressure[RATE:RATE*3//2]
        peaks = abs(np.fft.rfft(a*np.hanning(len(a))))
        for hz in (349, 440):
            band = slice((hz-30)//2, (hz+30)//2)
            self.assertLess(abs(2*(band.start+peaks[band].argmax())-hz), 12)
            self.assertGreater(peaks[band].max(), .025*peaks.max())
        self.assertGreater(np.linalg.norm(a), 100*np.linalg.norm(pressure[-len(a):]))


if __name__ == "__main__":
    unittest.main()
