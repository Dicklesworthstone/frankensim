import unittest
from math import pi, sqrt

import numpy as np

from dense_support import answer, condense


class MachineOnAFloor(unittest.TestCase):
    """A simply supported steel floor plate under the feet of a machine."""

    @classmethod
    def setUpClass(cls):
        a, b, h, young, nu, rho = 2.9, 1.9, .006, 2.05e11, .29, 7850.
        bending, mass = young*h**3/(12*(1-nu*nu)), rho*h
        n, m = np.meshgrid(np.arange(1, 80), np.arange(1, 60), indexing="ij")
        hz = pi/2*sqrt(bending/mass)*((n/a)**2+(m/b)**2)
        order = np.argsort(hz, axis=None)
        order = order[hz.ravel()[order] < 2400]
        cls.freq, n, m = hz.ravel()[order], n.ravel()[order], m.ravel()[order]
        shape = lambda x, y: 2/sqrt(mass*a*b)*np.sin(pi*np.outer(x, n)/a)*np.sin(pi*np.outer(y, m)/b)
        rng = np.random.default_rng(7)
        cls.load = shape(rng.uniform(.5, 2.4, 12), rng.uniform(.4, 1.5, 12))
        cls.drag = np.diag(2*pi*cls.freq*.03)
        cls.at = 40*2**(np.arange(0, 5.6*12)/12)
        pick = shape(rng.uniform(.3, 2.6, 3), rng.uniform(.3, 1.6, 3))
        cls.hear = np.repeat(pick[:, None], len(cls.at), axis=1)     # accelerometers on the plate
        # An endless plate takes this from a point force (Cremer and Heckl).
        cls.endless = 1/(8*sqrt(bending*mass))
        cls.full = answer(cls.freq, cls.load, cls.drag, cls.hear, cls.at)
        cls.few = condense(cls.freq, cls.load, cls.drag, cls.hear, cls.at,
                           rank=40, exact_hz=70, per_octave=5)

    def level(self, value, wanted):
        return 10*np.log10(value/wanted)

    def reduced(self):
        freq, basis, load, drag, gain = self.few
        return answer(freq, load, drag, self.hear @ basis*gain, self.at)

    def test_mean_conductance_is_the_endless_plates(self):
        self.assertGreater(len(self.freq), 300)
        high = self.at > 300
        for conductance in (self.full[0], self.reduced()[0]):
            self.assertLess(abs(self.level(conductance[high].mean(), self.endless)), .7)

    def test_every_foot_keeps_its_share_octave_by_octave(self):
        got = self.reduced()
        for low in (150, 300, 600, 1200):
            i = (self.at >= low) & (self.at < 2*low) & (self.at < 2000)
            foot = self.level(got[0][i].mean(0), self.full[0][i].mean(0))
            self.assertLess(abs(foot).max(), 1.5, low)
            self.assertLess(abs(self.level(got[1][i].mean(), self.full[1][i].mean())), 1.5, low)

    def test_keeping_the_strongest_modes_would_fail(self):
        # The check must see the fault this reduction was written for.
        keep = np.sort(np.argsort(-((self.load**2).sum(0)/self.freq))[:40])
        got = answer(self.freq[keep], self.load[:, keep], self.drag[np.ix_(keep, keep)],
                     self.hear[:, :, keep], self.at)[0]
        i = (self.at >= 1200) & (self.at < 2000)
        self.assertLess(self.level(got[i].mean(), self.endless), -10)

    def test_low_modes_stay_and_the_rest_is_passive(self):
        freq, basis, load, drag, gain = self.few
        low = int((self.freq < 70).sum())
        self.assertGreater(low, 2)
        np.testing.assert_allclose(freq[:low], self.freq[:low], rtol=1e-12)
        np.testing.assert_allclose(load[:, :low], self.load[:, :low], rtol=1e-12)
        np.testing.assert_allclose(gain[:low], 1)
        np.testing.assert_allclose(basis.T @ basis, np.eye(len(freq)), atol=1e-10)
        self.assertGreater(np.linalg.eigvalsh(drag).min(), 0)
        self.assertTrue(np.all(np.diff(freq) >= 0))

    def test_it_refuses_a_support_with_too_few_modes(self):
        with self.assertRaises(ValueError):
            condense(self.freq[:30], self.load[:, :30], self.drag[:30, :30], self.hear[:, :, :30], self.at,
                     rank=40, exact_hz=70, per_octave=5)


if __name__ == "__main__":
    unittest.main()
