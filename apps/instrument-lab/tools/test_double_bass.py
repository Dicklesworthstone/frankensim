"""Score, mechanical card and actual coupled response of the long board.

Supply BASS_BODY and BASS_ALLOY paths to the two local body.npz files to
check the large mounted bases without rebuilding them inside a test.
"""
import os
from pathlib import Path
import unittest

import numpy as np

import double_bass as bass
import double_bass_player as hand
import double_bass_recital as recital
from double_bass_fields import touches
from elastic_alloy import yellow_gold


class Recital(unittest.TestCase):
    def test_score_reaches_the_target_on_each_course(self):
        names, notes, taps = hand.plan()
        self.assertEqual(list(names), list(range(1, 44)))
        self.assertEqual([notes[0].time, notes[0].pitches], [13.21, (45,)])
        for c in notes:
            self.assertLess(c.start, c.time)
            self.assertLess(c.time, c.end)
            targets = [bass.OPEN[i]+n for i,n in c.stops]
            self.assertEqual(sorted(targets), sorted(c.pitches))
            self.assertEqual(c.string[-1]-c.string[0], len(c.stops)-1)
            self.assertIn(c.hand, hand.homes(c.stops))
        for p in taps:
            passes = list(hand.free_hand(p,notes))
            self.assertEqual(len(set(d for _,_,d,_ in passes)), len(p.pitches))
            for when,course,d,station in passes:
                self.assertIn(d, range(4))
                self.assertTrue(0 < station < bass.SCALE)
                for n in notes:
                    if n.start <= when < n.end:
                        self.assertNotIn(course, n.string)
        self.assertTrue(taps)
        self.assertTrue(any(c.mark == "t" for c in notes))
        rows = hand.commands(notes,taps)
        self.assertEqual(rows[-1], (48000*590,"end"))
        for op,mark in (("brush","*"),("strike","!")):
            passes = [(round((when-hand.ORIGIN)*hand.RATE),i)
                      for p in taps if p.mark == mark for when,i,_,_ in hand.free_hand(p,notes)]
            self.assertGreater(len(passes), 0)
            self.assertEqual([(s[0],s[2]) for s in rows if s[1] == op], passes)

    def test_force_component_crossing_zero_is_not_a_release(self):
        force = np.zeros((7,80))
        force[1:4,6] = [1.,0.,-1.]
        force[2,7] = 2.
        force[3:5,55] = -1.
        self.assertEqual(touches(force,432,1), [[433,436],[],[],[435,437]])
        self.assertEqual(touches(force,0,96), [[96,384],[],[],[288,480]])

    def test_g1_retensioned_line_and_changed_bending(self):
        wood, r = bass.instrument()
        gold, a = bass.instrument(yellow_gold())
        self.assertTrue(np.all(a < r))
        self.assertLess(wood[0, 1]/(78*4.44822), .80)
        self.assertGreater(wood[0, 1]/(78*4.44822), .79)
        for wires in wood, gold:
            length, force, mu, ei = wires[:, :4].T
            def root(k):
                return k*np.sqrt((force+ei*(k*np.pi/length)**2)/mu)/(2*length)
            np.testing.assert_allclose(root(1), [41.20344,61.73541,82.40689,110], atol=.00001)
            self.assertTrue(np.all(root(8) > 8*root(1)))
        self.assertFalse(np.allclose(gold[:, 3], wood[:, 3]))
        with self.assertRaises(ValueError):
            bass.mechanics(wood, np.zeros((3, 9)))

    @unittest.skipUnless(os.getenv("BASS_BODY") and os.getenv("BASS_ALLOY"), "assemble both bodies first")
    def test_g3_port_exchange_and_material(self):
        def check(m):
            if not np.isfinite(m).all() or not (m[:, :2] > 0).all():
                raise ValueError("Nonpassive component")
            x = m[:, 2:]
            w = 2*np.pi*80
            admittance = x.T @ ((1j*w/(m[:, 0]**2-w*w+1j*m[:, 1]*w))[:, None]*x)
            if (np.min(np.linalg.eigvalsh(admittance.real)) < -1e-13
                    or not np.all(np.max(abs(admittance-np.diag(admittance.diagonal())), axis=1) > 1e-6)):
                raise ValueError("Disconnected or active notch")
            np.testing.assert_allclose(admittance, admittance.T, atol=1e-14)
            return np.linalg.norm(admittance)
        mobility, vent = [], []
        for key in ("BASS_BODY", "BASS_ALLOY"):
            body, xyz, flux, neck, _ = recital.load_body(Path(os.environ[key]))
            self.assertEqual(flux.shape, (len(xyz),len(body)))
            vent.append(body[np.argmax(abs(neck)), 0]/(2*np.pi))
            mobility.append(check(body))
            broken = body.copy()
            broken[:, 3] = 0.
            with self.assertRaisesRegex(ValueError, "Disconnected"):
                check(broken)
        self.assertTrue(60 < vent[0] < 70 < vent[1] < 80)
        self.assertLess(mobility[1], .1*mobility[0])


if __name__ == "__main__":
    unittest.main()
