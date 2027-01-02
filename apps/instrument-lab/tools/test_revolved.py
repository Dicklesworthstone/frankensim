"""Independent limits for the offline axisymmetric reduction (SI)."""
from unittest import TestCase

import numpy as np

from revolved import modes, shell

METAL = E, NU, RHO = 110.316e9, .333, 8525.4
T = .0005


class Shell(TestCase):
    def test_open_pressure_pipe(self):
        radius, pressure = .03, 1e4
        k, m, port = shell(np.linspace(0, .2, 201), np.full(201, radius), T, *METAL)
        force = port.sum(axis=0) * pressure
        u = np.linalg.solve(k[1:, 1:], force[1:])
        self.assertAlmostEqual(u[300] / (pressure * radius**2 / (E * T)), 1, delta=.005)

    def test_flanged_nozzle(self):
        k, m, port = shell(np.linspace(0, .3, 50), np.linspace(.01, .06, 50), T, *METAL, bead=.002)
        self.assertAlmostEqual(-port[:, ::3].sum(), np.pi * (.06**2 - .01**2))

    def test_axial_resonance(self):
        k, m, _ = shell(np.linspace(0, .4, 161), np.full(161, .006), T, *METAL)
        f, v = modes(k, m, 9000, held=[0])
        self.assertAlmostEqual(f[0] / (np.sqrt(E / RHO) / 1.6), 1, delta=.01)
        np.testing.assert_allclose(v.T @ m @ v, np.eye(len(f)), atol=1e-10)

    def test_round_plate(self):
        # First axisymmetric root for a clamped plate (Leissa).
        for h in (T, 2 * T):
            k, m, _ = shell(np.zeros(121), np.linspace(.0006, .06, 121), h, *METAL)
            f, _ = modes(k, m, 9000, held=[2, 360, 361, 362])
            flexural = E * h**3 / (12 * (1 - NU**2))
            ref = 10.2158 * np.sqrt(flexural / (RHO * h)) / (2 * np.pi * .06**2)
            self.assertAlmostEqual(f[0] / ref, 1, delta=.01)
