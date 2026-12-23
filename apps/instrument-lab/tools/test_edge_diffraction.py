"""G1 and G3. A finite roadside barrier illuminated by a point source."""
import unittest

import numpy as np
from scipy.integrate import quad

from baffled_radiation import BaffledSurface, Screen
from edge_diffraction import diffracted
from room_boundary import air_propagation, tabulated_wall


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

    def test_g1_patched_floor_under_a_diffracted_ray(self):
        # A machine under a tilted guard on a workshop floor. A patch of the
        # floor's own material changes nothing. A soft patch acts only on
        # rays that land on it.
        rate, size = 48000, (9., 7., 5.)
        origin, mic = np.array([3., 3., 1.]), np.array([2.4, .3, .9])
        guard = Screen(np.array([-.5, 0., .4]), .5, np.array([[-.5, 1.1], [.5, 1.1]]))
        plate = BaffledSurface(np.array([[.3, 0., 0., .01, 1.]]), 1.2, 344., rate,
                               centre=[0., 0., 0.], screen=guard)
        gas = air_propagation(rate, 4096, .5)
        hard, soft = [tabulated_wall(a, rate, 4096) for a in ((.03,)*6, (.6,)*6)]
        walls = [(hard, hard)]*3
        below = {(0, 0, -1)}

        def heard(floor):
            return plate.response(mic, size, origin, 1, walls, gas, edge_cells=below, floor=floor)[0][:, 0]
        plain, same = heard(None), heard(((0., 9., 0., 7.), hard))
        n = min(len(plain), len(same))
        np.testing.assert_allclose(same[:n], plain[:n], atol=2.e-3*abs(plain).max())
        elsewhere, under = heard(((0., 1., 0., 1.), soft)), heard(((0., 9., 0., 7.), soft))
        np.testing.assert_allclose(elsewhere[:n], same[:n], atol=1.e-6*abs(plain).max())
        self.assertGreater(abs(under[:n]-same[:n]).max(), .01*abs(plain).max())
