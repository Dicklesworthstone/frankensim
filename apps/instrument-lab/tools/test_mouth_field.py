"""The field outside a duct's mouth against the exact theory of a thin-walled pipe. TRUMPET_TAKES=DIR also checks a page's stored beam."""
import json
import os
import unittest
from unittest import mock

import numpy as np
from scipy.integrate import quad
from scipy.special import j1, y1

import mouth_field
from duct_answer import open_end, read
from mouth_field import ANGLES, FINE, HZ, field, lobes

PIPE = [(0, .05), (1, .05)]  # a flue or an exhaust pipe
HORN = [(0, .15), (2, .2), (3.4, .45), (4, 1)]


def reflection(ka):
    """Size of the wave an open pipe sends back: A. N. Norris and I. C. Sheng's fit (1989) to H. Levine and J. Schwinger (1948)."""
    return (1+.2*ka-.084*ka**2)/(1+.2*ka+.416*ka**2)


def gain(ka, angle):
    """Levine and Schwinger's power by direction from an open thin-walled pipe, against the same power sent evenly all round."""
    across, back = ka*np.sin(angle), reflection(ka)
    phase = lambda x: np.arctan2(j1(x), -y1(x))
    # The integral has a pole at x = across. The same integral of a constant is known, so its value there is taken out first.
    here = across*phase(across)
    smooth = lambda u: (lambda x: (x*phase(x)-here)/(x**2-across**2) if abs(x-across) > 1e-7 else 0)(ka*np.sin(u))
    whole = quad(smooth, 0, np.pi/2, points=[angle if angle < np.pi/2 else np.pi-angle], limit=200)[0]
    return 4/(np.pi*np.sin(angle)**2)*j1(across)/np.hypot(j1(across), y1(across))*back/(1-back**2)*np.exp(2*ka*np.cos(angle)/np.pi*whole)


class MouthField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ka = np.array([.25, .5, 1, 1.5, 2, 3])
        cls.far, cls.back = field(PIPE, cls.ka, ANGLES, 32)
        cls.weight = np.sin(ANGLES)*np.pi/len(ANGLES)/2

    def level(self, far):
        power = abs(far)**2
        return 10*np.log10(power/(power*self.weight[:, None]).sum(0))

    def test_the_theory_it_is_held_against_sends_out_the_power_it_is_given(self):
        for ka in self.ka:
            self.assertAlmostEqual(sum(gain(ka, a)*w for a, w in zip(ANGLES, self.weight)), 1, delta=.03)

    def test_a_pipe_sends_back_and_out_what_levine_and_schwinger_say(self):
        # Their pipe has no other end. This one is ten radii long with a lid, and behind its mouth the lid is heard too.
        # At the longest wave the absorbing edge also takes from the air that only moves to and fro at the mouth, so less comes back.
        np.testing.assert_allclose(abs(self.back[1:5]), reflection(self.ka[1:5]), atol=.02)
        expected = 10*np.log10([[gain(ka, a) for ka in self.ka] for a in ANGLES])
        ahead = ANGLES < np.radians(80)
        np.testing.assert_allclose(self.level(self.far)[ahead], expected[ahead], atol=.4)
        np.testing.assert_allclose(self.level(self.far)[~ahead], expected[~ahead], atol=2)

    def test_what_does_not_come_back_leaves_in_a_pipe_and_in_a_horn(self):
        ka = np.array([.5, 1, 2, 4, 8])
        for start, back, far in ((1, self.back[1:], self.far[:, 1:]), (round(HORN[0][1]*32)/32, *field(HORN, ka, ANGLES, 32)[::-1])):
            leaves = 4*(abs(far)**2*self.weight[:, None]).sum(0)/start**2
            np.testing.assert_allclose(leaves, 1-abs(back)**2, atol=.03)

    def test_the_edge_of_the_solved_air_is_not_heard(self):
        ka = np.array([.25, 1, 4])
        near = self.level(field(HORN, ka, ANGLES, 24)[0])
        with mock.patch.multiple(mouth_field, AIR=4, WAY=80):
            np.testing.assert_allclose(near, self.level(field(HORN, ka, ANGLES, 24)[0]), atol=.3)

    def test_a_small_mouth_is_heard_alike_all_round_and_a_large_one_ahead(self):
        # In Levine and Schwinger's theory the pressure straight ahead of a pipe is |1+z| times that of a small source of the same flow, z
        # being the load on its mouth, and the pressure ahead is that behind divided by the size of the reflection.
        gas = np.array((1.2, 141750., 1.5e-5, .71, 1.4))
        speed, ka = np.sqrt(gas[1]/gas[0]), np.array([.05, 1, 2])
        w = ka*speed/.05
        table = lobes(({"end": (gas, gas, PIPE)}, ["end"], [], gas), w/(2*np.pi), fine=32)
        load = open_end(w, .05, gas)*np.pi*.05**2/(gas[0]*speed)
        np.testing.assert_allclose(table[:, 0], 1, atol=.03)
        np.testing.assert_allclose(table[0], abs(1+load), rtol=.03)
        np.testing.assert_allclose((table[0]/table[-1])[1:], 1/reflection(ka[1:]), rtol=.08)

    @unittest.skipUnless(os.environ.get("TRUMPET_TAKES"), "needs the packed takes")
    def test_the_stored_beam_is_that_of_the_described_mouth(self):
        folder = os.environ["TRUMPET_TAKES"]
        with open(os.path.join(folder, "lobes.json")) as file:
            stored = json.load(file)
        np.testing.assert_allclose(stored["f"], HZ, atol=.051)
        np.testing.assert_allclose(stored["angle"], ANGLES, atol=5.1e-5)
        some = np.arange(0, len(HZ), 6)
        found = lobes(read(os.path.join(folder, "device.txt")), HZ[some], fine=FINE)
        np.testing.assert_allclose(np.array(stored["lobe"])[:, some], found, atol=6e-5)


if __name__ == "__main__":
    unittest.main()
