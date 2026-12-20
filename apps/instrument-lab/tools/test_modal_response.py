"""G1 and G3 checks on independent mechanical and acoustic fixtures."""
import unittest

import numpy as np

from modal_response import MotionSampler, ReceiverPlan, kernels, outgoing_field, port_power
from radiating_surface import integrated_flows, normal_modes, patch_fluxes, radiated_power


class Motion(unittest.TestCase):
    def test_preloaded_carriage(self):
        """Integrate the displacement and momentum equations directly."""
        rate = 2400
        force = np.array([[2., -1.], [3., 1.], [0., -2.], [1., 4.]]*5)
        for damping in (0., 4.5):
            omega = 225.
            body = np.array([[omega, damping, .5, -.5]])
            h = 2*np.tan(omega/(2*rate))/omega
            q = v = previous = 0.
            exact = []
            for load in force @ body[0, 2:]:
                # Coupled trapezoid for q'=v, v'=F-cv-kq, unit modal mass.
                k = omega**2
                q, v = np.linalg.solve([[1., -h/2], [h*k/2, 1+h*damping/2]],
                                       [q+h*v/2, v+h/2*(load+previous-damping*v-k*q)])
                exact.append((q, v))
                previous = load
            x, speed = np.array(exact).T
            sampler = MotionSampler(body, rate, window=5)
            # One-sample and short tiles, then two windows on either
            # side of a tile boundary. Include the partial final interval.
            sampler.sample(force[:1], 1)
            sampler.sample(force[1:5], 2)
            displacement, velocity, square, windows = sampler.sample(force[5:], 4, [0, 2, 10])
            np.testing.assert_allclose(displacement[:, 0], x[5::4], atol=1e-18)
            np.testing.assert_allclose(velocity[:, 0], speed[5::4], atol=1e-16)
            np.testing.assert_allclose(square[:, 0], [(speed[i:i+4]**2).mean() for i in range(5, 20, 4)])
            for start, (position, trace) in zip([0, 2, 10], windows, strict=True):
                np.testing.assert_allclose(position[:, 0], x[start+5:start+10], atol=1e-18)
                np.testing.assert_allclose(trace[:, 0], speed[start:start+10], atol=1e-16)
            if not damping:
                with self.assertRaises(ValueError):
                    kernels(body, np.ones((1, 1)), rate=rate)

    def test_joined_diagonal_on_a_piston(self):
        """Two unequal facets moving in the same direction at 3 m/s."""
        points = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.], [2., 3., 0.]])
        nodes = np.column_stack((points, np.tile([0., 0., 1.], (4, 1))))
        faces = np.array([[0, 1, 2]])
        mesh = [('a', nodes[:3], faces, True), ('rib', nodes, faces, False),
                ('b', nodes[[2, 1, 3]], faces, True)]
        flux = np.array([[1.]]*3+[[3.]]*3+[[-4.], [-8.]])
        parts = list(patch_fluxes(mesh, flux))
        for repeat, count in ((True, 6), (False, 4)):
            result = normal_modes([p[1:] for p in parts], repeated=repeat)
            np.testing.assert_allclose(result, np.full((count, 1), 3.))
        flow, vents = integrated_flows([('face', p[3]) for p in parts],
                                       [(points[:2], [1., 3.])], flux, np.array([-12.]))
        np.testing.assert_array_equal(flow['face'], [12.])
        np.testing.assert_array_equal(vents[0][0], [1.5, 0., 0.])
        np.testing.assert_array_equal(vents[0][1], [-12.])

    def test_constant_acceleration_radiates_equal_pressure_in_all_directions(self):
        from enclosed_fluid import AIR
        rate = 8000
        # Compact volume source. p = rho dQ/dt /(4 pi r).
        model = (np.array([[80., 1., 1.]]), np.zeros((1, 3)), np.array([[.005]]), None)
        history = (2*np.arange(81)/rate)[None, :, None]
        rays = [[1., 0., 0.], [0., 0., -1.]]
        p = outgoing_field(model, history, rays, rate, 40)
        np.testing.assert_allclose(p, .01*AIR.density/(4*np.pi), rtol=1e-6)
        with self.assertRaises(ValueError):
            outgoing_field(model, history, rays, rate, 72)

    def test_signed_shaft_work_and_radiation_budget(self):
        torque = np.array([[2., 1.], [-2., -1.]])
        speed = torque*[3., -1.]
        np.testing.assert_allclose(port_power(torque, speed, 1, 2), [[12., -1.]])
        bank = ReceiverPlan(2, 1.)(2, [np.ones((2, 1))])
        waves, work = bank.record([(torque, speed)], 2)
        np.testing.assert_array_equal(waves[0], [3., -3.])
        self.assertEqual(work, 11.)
        square, resistance = np.array([[9., 1.]]), np.array([[0., 2.], [2., 2.]])
        watts, pattern = radiated_power(square, resistance, np.array([2., 2.]))
        np.testing.assert_array_equal(watts, [[9., 2.]])
        np.testing.assert_array_equal(pattern, [[0., 1.], [2., 1.]])
        with self.assertRaises(ValueError):
            radiated_power(square, resistance, np.array([.5, 2.]))
