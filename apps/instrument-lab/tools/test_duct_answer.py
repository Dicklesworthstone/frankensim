"""Transfer matrices of ducts against pipes whose answer is known by itself. TRUMPET_TAKES=DIR also checks a page's stored curves."""
import json
import os
import unittest

import numpy as np

from duct_answer import FROM, STEP, TO, answers, duct, join, open_end, pipe, read

AIR = np.array((1.2, 141750., 1.5e-5, .71, 1.4))
SPEED = np.sqrt(AIR[1]/AIR[0])


def peaks(z):
    i = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]))+1
    return i[z[i] > 4]


class DuctAnswer(unittest.TestCase):
    def test_slow_flow_through_a_capillary_meets_the_resistance_of_poiseuille(self):
        radius, length = 2e-4, .05
        (a, b), _ = pipe(np.array([2*np.pi]), radius, length, AIR)
        resistance = 8*AIR[0]*AIR[2]*length/(np.pi*radius**4)
        self.assertAlmostEqual(b[0].real/resistance, 1, 3)
        self.assertAlmostEqual(a[0].real, 1, 3)

    def test_a_vent_pipe_answers_strongly_at_odd_quarter_waves_of_its_length_with_the_end_added(self):
        # Levine and Schwinger add .6133 radii to a pipe while the wave is long. Kirchhoff's law for wide pipes slows the wave at the
        # wall, by sqrt(nu/(2 w))/radius times 1 + (gamma-1)/sqrt(Pr).
        radius, length = .05, 4.
        hz = np.arange(5, 180, .01)
        w = 2*np.pi*hz
        (a, b), (c, d) = duct(w, AIR, AIR, [(0, radius), (length, radius)])
        end = open_end(w, radius, AIR)
        found = hz[peaks(abs((a*end+b)/(c*end+d))/1e3)]
        expected = SPEED*np.arange(1, 2*len(found), 2)/(4*(length+.6133*radius))
        self.assertEqual(len(found), 4)
        slower = np.sqrt(AIR[2]/(4*np.pi*found))/radius*(1+(AIR[4]-1)/np.sqrt(AIR[3]))
        np.testing.assert_allclose(found, expected*(1-slower), rtol=5e-4)

    def test_the_open_end_throws_back_what_another_fit_to_the_same_theory_says(self):
        # A. N. Norris and I. C. Sheng, J. Sound Vib. 135, 85 (1989). For long waves the end radiates like a small source, (ka)^2/4.
        radius = .1
        ka = np.linspace(.05, 2, 40)
        z = open_end(ka*SPEED/radius, radius, AIR)*np.pi*radius**2/(AIR[0]*SPEED)
        back = (z-1)/(z+1)
        np.testing.assert_allclose(abs(back), (1+.2*ka-.084*ka**2)/(1+.2*ka+.416*ka**2), atol=.007)
        added = (np.pi-np.unwrap(np.angle(back)))/(2*ka)
        np.testing.assert_allclose(added, (.6133+.027*ka**2)/(1+.19*ka**2), rtol=.025)
        self.assertAlmostEqual(z[0].real/(ka[0]**2/4), 1, 1)

    def test_a_pipe_cut_in_two_is_the_same_pipe_and_every_pipe_is_reciprocal(self):
        w = 2*np.pi*np.arange(50, 2000, 50.)
        whole, halves = pipe(w, .006, .3, AIR), join(pipe(w, .006, .1, AIR), pipe(w, .006, .2, AIR))
        np.testing.assert_allclose(halves, whole, rtol=1e-9)
        taper = duct(w, AIR, 1.02*AIR, [(0, .004), (.1, .01), (.1, .012), (.3, .02)])
        np.testing.assert_allclose(taper[0, 0]*taper[1, 1]-taper[0, 1]*taper[1, 0], 1, atol=1e-6)

    @unittest.skipUnless(os.environ.get("TRUMPET_TAKES"), "needs the packed takes")
    def test_the_stored_curves_are_those_of_the_described_ducts(self):
        folder = os.environ["TRUMPET_TAKES"]
        with open(os.path.join(folder, "slots.json")) as file:
            stored = json.load(file)
        self.assertEqual((stored["from_"], stored["step"]), (FROM, STEP))
        found = answers(read(os.path.join(folder, "device.txt")), np.arange(FROM, TO+1, STEP))
        self.assertEqual(set(stored["z"]), set(found))
        for key, z in found.items():
            np.testing.assert_allclose(stored["z"][key], abs(z)/1e6, atol=.0051)


if __name__ == "__main__":
    unittest.main()
