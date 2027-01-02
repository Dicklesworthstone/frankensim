"""Score, achievable hand positions and sound-producing parts of the viola study."""
import unittest

import numpy as np

from cello_alloy import composed_gold
import viola as v
from viola_fields import score_data
from viola_player import section, stations, bow_intent
from viola_score import reading


class Sonata(unittest.TestCase):
    def test_reading(self):
        clock, gestures = reading()
        self.assertEqual([len(clock), len(gestures), sum(len(g.keys) for g in gestures)],
                         [895, 716, 727])
        self.assertEqual({h.bar for h, _ in clock}, set(range(1, 237)))
        self.assertEqual({h.staff[0] for h, _ in clock}, {1, 2, 3})
        self.assertEqual(sum(h.tie for h, _ in clock), 37)
        self.assertEqual(sum(h.ticks == 0 for h, _ in clock), 16)
        self.assertTrue(all(h.staff[2] <= h.x <= h.staff[3] for h, _ in clock))
        self.assertEqual((gestures[0].head.bar, gestures[0].keys), (5, (60,)))
        self.assertEqual(gestures[-1].keys, (72,))
        self.assertEqual([g.keys for g in gestures if g.head.bar == 125],
                         [(68,), (77,), (85,), (83,), (81,), (80,), (73,)])
        self.assertGreater(gestures[-1].end, clock[-3][1])  # tied over into 236

    def test_unloaded_wire_oracle(self):
        # Pinned beam in tension. The first overtone stretches rather than
        # staying exactly at the octave, on both sets of speaking lengths.
        metal = composed_gold()
        for material, keys in [(None, v.OPEN), (metal, v.GOLD_OPEN)]:
            wires, air, radii = v.instrument(material)
            self.assertTrue(np.all(air.real >= 0))
            self.assertTrue(np.all(radii > 0))
            for (length, tension, mass, ei, *_), key in zip(wires, keys, strict=True):
                k = np.array([1., 2.])*np.pi/length
                f = np.sqrt((tension*k**2+ei*k**4)/mass)/(2*np.pi)
                self.assertAlmostEqual(f[0], v.TUNING*2**((key-69)/12), places=7)
                self.assertGreater(f[1], 2*f[0])
        with self.assertRaises(ValueError):
            metal.tensioned_rod(length, 2*radii[-1], v.TUNING, v.STATION)

    def test_pivot_inertia(self):
        # Integrate the three polynomial terms analytically. About the
        # bottom pin, the last term contributes B(7,3) to effective mass.
        np.testing.assert_allclose(np.linalg.norm(v.saddles()-v.BRIDGE, axis=1), v.AFTERLENGTH)
        for metal in (None, composed_gold()):
            wires, _, radii = v.instrument(metal)
            self.assertTrue(np.all(v.grooves(wires, radii) > 0))
            length, volume, modes = v.termination(wires, metal)
            density = metal.density if metal else 1210.
            area = np.pi*.0037*length
            mass = density*area*(.0087/3+.013/6+.0016/252)
            self.assertLess(abs(volume/(area*(.0087+.013/4+.0016/7))-1), .0001)
            np.testing.assert_allclose(modes[:, 0]**2*mass*length, sum(wires[:, 1]), rtol=.0002)
            np.testing.assert_allclose(np.sum(modes[:, 2:]**2, axis=0)*mass, 1, rtol=.0002)

    def test_fingered_rescore_and_continuous_bow(self):
        events, origin, duration, bars = section(1, 236)
        self.assertEqual((origin, duration, len(bars)), (0, 519000, 237))
        sounding = [(g.begin, g.end, pitch) for g in events for pitch in g.keys]
        for metal, tuning in [(None, v.OPEN), (composed_gold(), v.GOLD_OPEN)]:
            wires, _, _ = v.instrument(metal)
            score, stops, notes, draws, _ = stations(events, origin, wires, tuning)
            self.assertEqual([(a, b, tuning[k]+s) for a, b, k, s in notes], sounding)
            self.assertTrue(all(0 <= p.stop < v.BOARD for p in stops))
            self.assertEqual(len(score_data(notes, bars)), 895)
            for a, b in zip(score, score[1:]):
                if a[0] == b[0]:
                    self.assertEqual(b[2]-a[2], 1)
            periods, profiles = bow_intent(draws, origin)
            for (a, b), speed in zip(periods, profiles, strict=True):
                self.assertEqual(len(speed), b-a)
                self.assertTrue(np.isfinite(speed).all() and speed.max() > 0)
            self.assertTrue(any(len(d) >= 3 for d in draws))


if __name__ == "__main__":
    unittest.main()
