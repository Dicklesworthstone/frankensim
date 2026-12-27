"""Independent answers for thin open walls: a stiff disc, a gas spring, a pulsating cabinet."""
import unittest

import numpy as np
from thin_wall_radiation import ThinWalls

RHO, C = 1.2, 343.


def disc(cells, radius=.5):
    h = 2*radius/cells
    g = (np.arange(cells)+.5)*h-radius
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    keep = x**2+y**2 < radius**2
    c = np.column_stack((x[keep], y[keep], 0*x[keep]))
    return ThinWalls(c, np.tile([h/2, 0, 0], (len(c), 1)), np.tile([0, h/2, 0], (len(c), 1)))


def cabinet(n, side=.4, *, back=True, shelf=False):
    """A cube whose first n*n panels are its front (z = side). A shelf branches off three walls and the back."""
    h = side/n
    g = (np.arange(n)+.5)*h
    a, b = (q.ravel() for q in np.meshgrid(g, g))
    e = np.eye(3)
    faces = [(2, side, 0, 1)]+([(2, 0., 0, 1)] if back else [])
    faces += [(0, 0., 1, 2), (0, side, 1, 2), (1, 0., 2, 0), (1, side, 2, 0)]
    c, u, v = [], [], []
    for axis, at, i, j in faces:
        c.append(np.outer(np.full(n*n, at), e[axis])+np.outer(a, e[i])+np.outer(b, e[j]))
        u.append(np.tile(h/2*e[i], (n*n, 1)))
        v.append(np.tile(h/2*e[j], (n*n, 1)))
    if shelf:       # from the back to the middle of the cabinet, so that both rooms share the air
        keep = b < side/2
        c.append(np.column_stack((a[keep], np.full(keep.sum(), side/2), b[keep])))
        u.append(np.tile(h/2*e[2], (keep.sum(), 1)))
        v.append(np.tile(h/2*e[0], (keep.sum(), 1)))
    return ThinWalls(*(np.concatenate(q) for q in (c, u, v)))


class StiffDisc(unittest.TestCase):
    def test_a_free_disc_carries_the_classic_mass_of_air_and_radiates_as_a_dipole(self):
        # Lamb, Hydrodynamics, art. 102: 8/3 rho a^3 for motion along the axis.
        # The far field of a force F has power (k F)^2/(24 pi rho c).
        errors = []
        for cells in (12, 24):
            walls = disc(cells)
            a = (walls.area.sum()/np.pi)**.5
            k = .1/a
            force = (walls.difference(k, np.ones(len(walls.area)), RHO)*walls.area).sum()
            errors.append(force.real/(8/3*RHO*a**3)-1)
            power = .5*(1j*force/(k*C)).real
            self.assertLess(abs(power/((k*abs(force))**2/(24*np.pi*RHO*C))-1), .02)
        # A constant difference per panel misses the square-root fall at the rim,
        # so the error is of first order in the panel width: it halves, and the
        # two sizes together point at the exact mass.
        self.assertLess(abs(errors[1]/errors[0]-.5), .05)
        self.assertLess(abs(2*errors[1]-errors[0]), .01)


class Cabinet(unittest.TestCase):
    side, n = .4, 8

    def solve(self, f, **kind):
        walls = cabinet(self.n, self.side, **kind)
        k = 2*np.pi*f/C
        motion = np.zeros(len(walls.area))
        motion[:self.n**2] = 1.
        far = self.side/2+20*np.array([[1., 0, 0], [0, 0, 1.], [0, 0, -1.], [.6, 0, -.8]])
        return walls, k, walls.difference(k, motion, RHO), walls.response(k, far, motion[:self.n**2, None], RHO)[:, 0]

    def test_a_closed_cabinet_pulsates_as_a_point_source_and_its_air_is_a_spring(self):
        f, area, volume = 20., self.side**2, self.side**3
        for shelf in (False, True):
            walls, k, jump, far = self.solve(f, shelf=shelf)
            np.testing.assert_allclose(abs(far), RHO*area/(4*np.pi*20), rtol=.04)
            # Adiabatic gas: the pressure inside is -rho c^2 (area / volume) x the
            # outward displacement, which is -1/w^2 for a unit acceleration.
            spring = -RHO*C**2*area/volume/(2*np.pi*f)**2
            self.assertLess(abs(jump[:self.n**2].mean().real/spring-1), .05)

    def test_without_its_back_it_is_no_point_source(self):
        far = self.solve(20., back=False)[3]
        self.assertLess(abs(far).max(), .35*RHO*self.side**2/(4*np.pi*20))

    def test_few_points_and_many_points_give_the_same_pressure(self):
        # Fewer points than shapes are solved point by point, more of them
        # shape by shape.
        walls = cabinet(self.n, self.side, back=False)
        shapes = np.random.default_rng(2).normal(size=(self.n**2, 5))
        points = np.random.default_rng(3).normal(size=(9, 3))+[0, 0, 3.]
        for kind in (np.float64, np.float32):
            body = ThinWalls(walls.centre, walls.half_u, walls.half_v, dtype=kind)
            many = body.response(4., points, shapes, RHO)
            few = np.concatenate([body.response(4., points[i:i+3], shapes, RHO) for i in (0, 3, 6)])
            np.testing.assert_allclose(few, many, atol=(1e-12 if kind == np.float64 else 1e-4)*abs(many).max())

    def test_bad_panels_are_refused(self):
        e = np.eye(3)
        with self.assertRaises(ValueError):
            ThinWalls([[0, 0, 0]], [e[0]], [e[0]+e[1]])
        with self.assertRaises(ValueError):
            ThinWalls([[0, 0, 0]]*2, [e[0]]*2, [e[1]]*2)


if __name__ == "__main__":
    unittest.main()
