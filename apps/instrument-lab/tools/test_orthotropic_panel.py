"""G1. A cable pulls an offset lug on a rectangular hatch."""
import unittest

import numpy as np

from orthotropic_panel import Collar, Sheet, reduce_panel


class Panel(unittest.TestCase):
    def test_lug_travel_includes_signed_rotation(self):
        sheet = Sheet(2700., 70e9, 70e9, .33, 26e9)
        collar = Collar(sheet, .002, 2700., .008, .004,
                        lambda x: np.full(len(x), .08), lambda xy: np.ones(len(xy), bool))
        x, y = np.meshgrid(np.linspace(-.2, .2, 5), np.linspace(-.1, .1, 5))
        xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        lower = np.arange(x.size).reshape(x.shape)[:-1, :-1].reshape(-1, 1)
        faces = np.vstack((lower+[0, 1, 5], lower+[5, 1, 6]))
        gauge = xyz + [0., 0., .003]
        def mount(height):
            return reduce_panel(xyz, faces, gauge, sheet, collar, [], centre=(0., 0.),
                                radii=(.2, .1), degree=2, membrane=2, retained=6,
                                port_xy=xyz[[12], :2], lever_y=0., height_x=height)
        base, raised = mount(0.), mount(.02)
        # The centred difference is exact on a quadratic plate. Moving
        # the lug up leaves the condensed in-plane translation unchanged.
        expected = .02 * (base.shapes[13]-base.shapes[11])/.2
        self.assertGreater(np.linalg.norm(expected), .01)
        np.testing.assert_allclose(raised.ports[2]-base.ports[2], expected, atol=1e-12)
