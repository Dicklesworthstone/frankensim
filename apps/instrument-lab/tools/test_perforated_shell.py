"""Independent pressure vessel, mounting and guide checks in SI."""
import unittest

import numpy as np

from elastic_attachment import section_directions, supported_patches, transverse_ports, wave_supports
from perforated_shell import fastening_loss, interior, join, openings, project


class VentedCase(unittest.TestCase):
    def test_g1_machine_on_two_soils(self):
        # Circular 0.2 m feet on sands. At 1800 kg/m³, shear speeds of
        # 100 and 200 m/s correspond to shear moduli of 18 and 72 MPa.
        # A static 9600 N on the first foot sinks it 1 mm (Boussinesq).
        xyz = np.array([[0., 0., 0.], [1., 0., 0.]])
        flux = np.pi*.1**2 * np.eye(2)
        feet = [(xyz[0], .1, 100.), (xyz[1], .1, 200.)]
        (a, k, d), (b, k2, d2) = wave_supports(xyz, flux, feet, 1800., .25)
        np.testing.assert_allclose([a, b], np.eye(2))
        self.assertAlmostEqual(9600/k, .001)
        self.assertAlmostEqual(d, 8160.)
        self.assertAlmostEqual(k2/k, 4.)
        self.assertAlmostEqual(d2/d, 2.)
        for speed in (-100., 0., np.nan, np.inf):
            with self.assertRaises(ValueError):
                next(wave_supports(xyz, flux, [(xyz[0], .1, speed)], 1800., .25))

    def test_g1_tapered_plenum_and_rectangular_ports(self):
        # Two 20 mm square openings each surrounded by a 10 mm flange.
        square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        panels = []
        for x in (-.03, .03):
            xyz = np.zeros((8, 3))
            xyz[:, [0, 2]] = np.vstack((.02*square, .01*square)) + [x, 0]
            i, j = np.arange(4), np.arange(1, 5) % 4
            tri = np.vstack((np.c_[i, j, j+4], np.c_[i, j+4, i+4]))
            panels.append((xyz, tri))
        vents = list(openings(panels, [1, 3], (.015, .025), .002))
        for (p, w, throat), x, fraction in zip(vents, (-.03, .03), (.25, .75), strict=True):
            np.testing.assert_allclose(throat, [.08, .0004, fraction], atol=1e-15)
            np.testing.assert_allclose(p.T @ w, [x*fraction, 0, 0], atol=1e-15)
            self.assertAlmostEqual(w.sum(), fraction)
        ring = .05*square
        floor = np.c_[ring[:, 0], np.zeros(4), ring[:, 1]]
        roof = floor.copy()
        roof[:, 1] = .04+.1*roof[:, 0]
        p, w = interior(ring, floor, roof, .005, [(-.01, .01, -.01, .01)])
        self.assertAlmostEqual(w.sum(), .01*.04)
        self.assertAlmostEqual(w[(abs(p[:, 0]) < .01) & (abs(p[:, 2]) < .01)].sum(), .0004*.04)
        with self.assertRaises(ValueError):
            list(openings(panels, [1], (.015, .025), .002))

    def test_g1_one_moving_wall_and_a_vent_below_first_spatial_mode(self):
        # A rigid piston of mass 1 kg closes an 8 cm plenum. Below the
        # first standing wave, just the uniform gas spring acts on the
        # piston and the slug in its neck. No auxiliary support or loss.
        a = .04
        ring = a*np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        floor = np.c_[ring[:, 0], np.zeros(4), ring[:, 1]]
        rule = interior(ring, floor, floor+[0., 2*a, 0.], .004)
        nodes = np.c_[floor, np.tile([0., -1., 0.], (4, 1))]
        wall = ("piston", nodes, np.array([[0, 1, 2], [2, 3, 0]]), True)
        vent = (np.array([[0., 2*a, 0.]]), np.ones(1), (.08, .0004, 1.))
        from enclosed_fluid import AIR
        volume = (2*a)**3
        strength = AIR.density*AIR.speed**2/volume
        area = np.array([(2*a)**2, .0004])
        stiffness = np.diag([40000., 0.])+strength*np.outer(area, area)
        eig, u = np.linalg.eigh(stiffness)
        wet = np.c_[np.sqrt(eig), np.zeros(2), area[1]*u[1], u[0]]
        def ports_at(label, sites, vectors, rotation):
            return rotation, np.zeros(3)
        w, _, ports, _, flux, neck = project(
            wet, nodes[:, 3:].ravel(), [wall], [vent], rule,
            volume=volume, depth=.01, ports_at=ports_at)
        joint = np.c_[ports, neck/area[1]]
        np.testing.assert_allclose(joint.T @ np.diag(w**2) @ joint, stiffness, rtol=1e-12)
        np.testing.assert_allclose(flux.sum(0) @ joint, area, atol=1e-15)
        # Supply the same wall through two dry directions. An inert
        # drilling direction has been discarded in the wet basis.
        reduced = np.column_stack((wet[:, :3], np.zeros(2), wet[:, 3:]))
        dry = np.stack((np.zeros_like(floor), nodes[:, 3:]))
        r, _, load, _, flow, air = project(
            reduced, dry.ravel(), [wall], [vent], rule,
            volume=volume, depth=.01, ports_at=ports_at)
        np.testing.assert_array_equal(load[:, 0], 0.)
        moved = np.c_[load[:, 1], air/area[1]]
        np.testing.assert_allclose(moved.T @ np.diag(r**2) @ moved, stiffness, rtol=1e-12)
        np.testing.assert_allclose(flow.sum(0) @ moved, area, atol=1e-15)

    def test_g1_bolted_cabinet_loses_one_share_a_second(self):
        # Three panels of a bolted switch cabinet share one cushion of air
        # with the plug in its vent. The panels sit in joints of .8, 2 and
        # 3.2 N s/m, 4 1/s for each kilogram. Compare the rate of each mode
        # with the poles of the undamped-basis-free first-order system.
        mass = np.array([.2, .5, .8, .003])
        resistance = np.array([.8, 2., 3.2, 0.])
        area = np.array([.12, .2, .16, .01])
        stiffness = np.diag([9e4, 1.1e6, 6e6, 0.])+1.4e5/.09*np.outer(area, area)
        scale = 1/np.sqrt(mass)
        eigen, u = np.linalg.eigh(stiffness*np.outer(scale, scale))
        rate = fastening_loss(4., u[-1])
        zero, one = np.zeros((4, 4)), np.eye(4)
        poles = np.linalg.eigvals(np.block([[zero, one], [-stiffness/mass[:, None], -np.diag(resistance/mass)]]))
        poles = poles[poles.imag > 0]
        poles = poles[np.argsort(poles.imag)]
        np.testing.assert_allclose(poles.imag, np.sqrt(eigen), rtol=1e-4)
        np.testing.assert_allclose(-2*poles.real, rate, rtol=2e-3)
        # The plug's own resonance keeps ringing, the panels all lose 4 1/s.
        self.assertLess(rate.min(), 1.)
        self.assertGreater(np.sort(rate)[1], 3.)
        for wrong in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                fastening_loss(wrong, u[-1])

    def test_g1_overlapping_slices_recover_one_compliance(self):
        # Independently diagonalize overlapping surveys of the same
        # vented case. A repeated coordinate must contribute only once.
        def scan(k, g):
            eig, rotation = np.linalg.eigh(np.diag([*k, 0.])+np.outer(g, g))
            wet = np.c_[np.sqrt(eig), np.zeros(len(g)), .2*rotation[-1], rotation[:-1].T]
            return wet, None
        a = scan([9, 16], [2., -1., 3.])
        b = scan([16, 49], [-1., .5, 3.])
        wet, _ = join([a, b])
        self.assertEqual(len(wet), 4)
        u = np.c_[wet[:, 3:], wet[:, 2]/.2]
        g = np.array([2., -1., .5, 3.])
        expected = np.diag([9., 16., 49., 0.])+np.outer(g, g)
        np.testing.assert_allclose(u.T @ np.diag(wet[:, 0]**2) @ u, expected, atol=1e-12)
        with self.assertRaises(ValueError):
            join([a, scan([16, 49], [-1., .5, 4.])])

    def test_g0_conveyor_guide_power_and_elastic_footing(self):
        x = np.arange(6.)*.1
        guides = np.c_[x, .75*x]
        axes = section_directions(guides, guides+.01, .4, np.full(6, 2.))
        dry = np.broadcast_to(np.eye(3)[:, None], (3, 6, 3))
        ports = transverse_ports(dry, np.arange(6), axes, np.eye(3))
        force, velocity = np.arange(12.), np.array([2., -3., 1.])
        expected = np.r_[np.full(6, -.2), np.full(6, -3.6)]
        np.testing.assert_allclose(ports.T @ velocity, expected)
        self.assertAlmostEqual(velocity @ (ports @ force), expected @ force)
        r = .015
        footprint = [([0., 0., 0.], r)]
        trace, k, d = next(supported_patches(
            np.array([[0., 0., 0.], [.1, 0., 0.]]), np.array([[np.pi*r*r], [1.]]),
            footprint, 2e6, 1100., .4))
        self.assertAlmostEqual(trace[0], 1.)
        self.assertAlmostEqual(k, 200000.)
        self.assertGreater(d, 0.)
