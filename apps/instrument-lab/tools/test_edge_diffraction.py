"""G1 and G3. A finite roadside barrier illuminated by a point source."""
import unittest

import numpy as np
from scipy.integrate import quad

from baffled_radiation import BaffledSurface, Screen
from edge_diffraction import diffracted


class FiniteBarrier(unittest.TestCase):
    def test_g1_travel_and_area(self):
        axis, normal = np.array([0., 0., 1.]), np.array([0., 1., 0.])
        line = (-.82*axis, 1.25*axis)
        src = np.array([.32, -.7, .12])
        for mic in map(np.array, ((.9, -.23, .6), (-.32, .85, .01), (.23, .29, -.04),
                                  (.21, .56, 4.1))):
            # Direct quadrature of the original four-term wedge integral
            # in edge coordinates, including a shadow and an exterior apex.
            ts, tr = [np.arctan2(-x[1], x[0]) % (2*np.pi) for x in (src, mic)]
            rs, rr = [np.linalg.norm(x[:2]) for x in (src, mic)]
            psi = .5*(np.pi+np.array([ts, -ts, ts, -ts])+np.array([tr, tr, -tr, -tr]))

            def density(z, power):
                m, l = np.linalg.norm(axis*z-src), np.linalg.norm(axis*z-mic)
                eta = np.arccosh(max(1., ((m+l)**2-rs**2-rr**2-(src[2]-mic[2])**2)/(2*rs*rr)))
                beta = np.sum(np.sin(psi)/(np.cosh(eta/2)-np.cos(psi)))
                return -beta/(8*np.pi*m*l)*(m+l)**power

            start, g = diffracted([src], mic, line, normal, .004)
            for power in (0, 1):
                value = quad(density, -.82, 1.25, args=power, epsabs=1e-12)[0]
                dist = .004*(start+np.arange(g.shape[1]))
                self.assertAlmostEqual(g[0]@(dist**power), value, delta=1.e-10)
            reverse, h = diffracted([mic], src, line, normal, .004)
            self.assertEqual(start, reverse)
            np.testing.assert_allclose(g, h, atol=1.e-11)

    def test_g3_shadow_boundary(self):
        # The two sides of the geometric shadow, including exact grazing,
        # should approach the same total low-frequency pressure.
        screen = Screen(np.array([0., -1., .6]), 0., np.array([[0., 1.], [2., 1.]]))
        plate = BaffledSurface(np.array([[.5, 0., 0., 1., 1., -1.]]),
                               2*np.pi, 344., 48000, centre=[0., 0., 0.], screen=screen)
        values = []
        for dx in (-1.e-7, 0., 1.e-7):
            receiver = np.array([1.5+dx, 0., 1.2])
            direct = plate.ray(receiver, False)
            _, edge = plate.edge_ray(receiver)
            np.testing.assert_array_equal(edge[:, 0], -edge[:, 1])
            values.append(edge[:, 0].sum() + (0. if direct is None else direct[1][:, 0].sum()))
        np.testing.assert_allclose(values, values[1], atol=1.e-6)
