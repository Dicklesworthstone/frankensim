"""Fastened parts of any built-up structure: sections, corner blocks and free recoil."""
import unittest

import numpy as np

from elastic_attachment import corner_fill, inside, recoil_projection, solid
from perforated_shell import areal_mass, mobile_sections


class Fastenings(unittest.TestCase):
    def test_points_in_a_plan(self):
        """G0. The notch of an L-shaped plan is outside, whichever way the outline runs."""
        plan = np.array([[0., 0.], [2., 0.], [2., 1.], [1., 1.], [1., 3.], [0., 3.]])
        points = [[.5, .5], [1.5, .5], [.5, 2.5], [1.5, 1.5], [-.1, .5], [1.5, 3.5]]
        for outline in (plan, plan[::-1]):
            self.assertEqual(inside(outline, points).tolist(), [True, True, True, False, False, False])

    def test_prism_sections(self):
        """G1. A turned bar has its handbook moments, and the depth direction turns with it."""
        turn = np.array([[.6, .8], [-.8, .6]])
        bar = np.array([[-.03, -.01], [.03, -.01], [.03, .01], [-.03, .01]])
        for outline in (bar, bar[::-1]):
            middle, deep, (area, small, large, _, _, _) = solid(outline @ turn+[.4, -.2])
            np.testing.assert_allclose(middle, [.4, -.2])
            self.assertAlmostEqual(abs(deep @ (np.array([0., 1.]) @ turn)), 1.)
            np.testing.assert_allclose([area, small, large], [.06*.02, .06*.02**3/12, .02*.06**3/12])
        # Saint-Venant: .1406 a^4 for a square, sqrt(3)/80 a^4 for an equilateral triangle.
        square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        self.assertLess(abs(solid(square)[2][3]/.1406-1), .07)
        triangle = np.array([[0., 0.], [1., 0.], [.5, np.sqrt(.75)]])
        self.assertLess(abs(solid(triangle)[2][3]/(np.sqrt(3)/80)-1), .13)
        with self.assertRaises(ValueError):
            solid(np.array([[0., 0.], [1., 0.], [2., 0.]]))

    def test_glue_block_of_a_crate(self):
        """G1. The block in the corner of a rectangular crate is a right isosceles prism."""
        crate = np.array([[0., 0.], [.6, 0.], [.6, .4], [0., .4]])
        for wall in (crate, crate[::-1]):
            block = corner_fill(wall, lambda u, v: (u > .3) & (v > .2), .05)
            face = np.linalg.norm(block[-1]-block[0])
            self.assertAlmostEqual(face, .05, delta=.001)
            middle, _, (area, *_) = solid(block)
            self.assertAlmostEqual(area/face**2, .25, delta=.005)
            # A third of the way up from the hypotenuse.
            np.testing.assert_allclose(np.array([.6, .4])-middle, face/np.sqrt(2)/3, atol=.0004)
        with self.assertRaises(ValueError):
            corner_fill(crate, lambda u, v: u > .3, 5.)

    def test_free_tank_recoils_from_its_load(self):
        """G1. A plate free in space and a load on a spring have the reduced mass of the two."""
        table = "\n".join([
            "shell-assembly.v1", "meta\tnodal_thickness_mm_lid\t1 2 3 2",
            "component\tlid\tsteel\t.002\t0\t4\t2\t1\t1",
            *("node\t%g\t%g\t0\t0\t0\t1" % c for c in ((0, 0), (1, 0), (1, 1), (0, 1))),
            "tri\t0\t1\t2\t0", "tri\t0\t2\t3\t0",
            "component\tskirt\ttin\t.001\t0\t3\t1\t1\t1",
            *("node\t%g\t%g\t0\t0\t0\t1" % c for c in ((0, 0), (1, 0), (0, 1))),
            "tri\t0\t1\t2\t0"]).encode()
        mass = areal_mass(table, {"steel": 7800., "tin": 7300.})
        np.testing.assert_allclose(mass["lid"], [7800*.002, 7800*.002])
        np.testing.assert_allclose(mass["skirt"], [7.3])
        nodes = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        _, inertia = mobile_sections(nodes, tri, np.empty((0, 4, 3)), mass["lid"])
        weight = 15.6
        np.testing.assert_allclose(inertia[:3, :3], weight*np.eye(3), atol=1e-12)
        # A square plate about an edge corner: m a²/3 about x and about y.
        np.testing.assert_allclose(np.diag(inertia)[3:], weight*np.array([1/3, 1/3, 2/3]))
        # The load moves along z over the middle of the plate on a spring.
        load, spring = 4., 9.e4
        reach = np.array([0., 0., 1., .5, -.5, 0.])
        total = np.zeros((7, 7))
        total[1:, 1:] = inertia+load*np.outer(reach, reach)
        total[0, 0] = load
        total[0, 1:] = total[1:, 0] = load*reach
        lift = recoil_projection(total, np.arange(1, 7))
        self.assertAlmostEqual((lift.T @ total @ lift).item(), load*weight/(load+weight))
        np.testing.assert_allclose(total[1:] @ lift, 0., atol=1e-12)
        free = np.sqrt(spring/(lift.T @ total @ lift).item())
        # Held still, the same plate would let the load swing a tenth too slowly.
        self.assertAlmostEqual(free/np.sqrt(spring/load), np.sqrt(1+load/weight))


if __name__ == "__main__":
    unittest.main()
