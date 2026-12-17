import math
import struct
import unittest

import cello_stroke as cello


class CelloStroke(unittest.TestCase):
    def test_notch_polarization(self):
        """G1. A symmetric crown produces mirrored, unit bow tangents."""
        import numpy as np
        import cello_shell as s
        y = np.array([-.106, -.112, -.112, -.106])
        x = np.array([-.024, -.008, .008, .024])
        axes = s.bow_axes(np.column_stack((x, y)), .075, np.full(4, .69))
        np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.)
        np.testing.assert_allclose(axes[::-1], axes*[1, -1])
        self.assertTrue(np.all(np.diff(axes[:, 1]) > 0))

    def test_prelude_propagation(self):
        """G1. Geometric floor echo."""
        import numpy as np
        import cello_prelude as p
        centre, gain, order = p.images(0., 1)
        self.assertEqual(len(centre), 7)
        np.testing.assert_allclose(centre[order == 0], [[0., -1., 0.]])
        floor = centre[:, 2] < 0
        np.testing.assert_allclose(centre[floor], [[0., -1., -1.76]])
        self.assertAlmostEqual(gain[floor].item(), .94)
        left, right = (p.images(t, 1)[0] for t in (-math.pi/4, math.pi/4))
        self.assertAlmostEqual(np.linalg.norm(left[floor]), np.linalg.norm(right[floor]))
        self.assertNotEqual(left[:, 0].min(), right[:, 0].min())

    def test_signed_volume_and_apertures(self):
        """G0. Winding cannot reverse motion. Both f-holes share one plug."""
        import numpy as np
        import cello_shell as s
        top = [(v, t) for name, v, t, _ in s.geometry(s.TABLE.read_bytes())
               if name.startswith("top-")]
        area = 0.
        for nodes, tri in top:
            normal = s.patches(nodes, tri)
            np.testing.assert_allclose(normal, s.patches(nodes, tri[:, ::-1]), atol=1e-16)
            area -= normal[:, 1].sum()
        self.assertAlmostEqual(area, .247497-.001471-.001405, places=5)
        (left, a), (right, b) = s.apertures(top)
        self.assertTrue(left[:, 0].max() < 0 < right[:, 0].min())
        self.assertAlmostEqual(a.sum()+b.sum(), 1.)

    def test_slices_share_one_cavity(self):
        """G1/G3. Recover the full coupled stiffness despite arbitrary mode signs."""
        import numpy as np
        import cello_shell as s
        def coupled(freq, shape):
            k = np.diag(np.square([*freq, 0.]))+np.outer(shape, shape)
            w2, v = np.linalg.eigh(k)
            v[:, ::2] *= -1
            return np.column_stack((np.sqrt(w2), np.ones(len(v)), .3*v[-1], v[:-1].T)), None
        low = coupled([100., 200.], [18., 25., 53.])
        high = coupled([200., 300.], [-25., 11., 53.])
        merged, _ = s.join([low, high])
        u = np.column_stack((merged[:, 3:], merged[:, 2]/.3))
        g = [18., 25., 11., 53.]
        expected = np.diag([100**2, 200**2, 300**2, 0])+np.outer(g, g)
        np.testing.assert_allclose((u.T*merged[:, 0]**2) @ u, expected, atol=1e-8)
        with self.assertRaises(ValueError):
            s.join([low, coupled([250., 300.], [15., 11., 53.])])

    def test_modal_radiation(self):
        """G1/G3. Spherical wave power, phase cancellation and sign invariance."""
        import numpy as np
        import cello_shell as s
        w = np.array([2*np.pi*230])
        point = np.zeros((1, 3))
        area = np.array([[.1]])
        expected = s.RHO*(w*.1)**2/(4*np.pi*s.C)
        np.testing.assert_allclose(s.radiation_loss(w, point, area), expected)
        xyz = np.array([[-.04, 0., 0.], [.04, 0., 0.]])
        flux = np.array([[.1], [-.1]])
        body = np.array([[w[0], 45., 1., .5, -.5, -1.]])
        forces = np.zeros((1200, 4))
        forces[0] = [1., 0., 0., -1.]
        def pressure(angle, sign):
            model = (body*[1, 1, sign, sign, sign, sign], xyz, sign*flux, None)
            return s.microphone(model, forces, angle)
        np.testing.assert_allclose(pressure(0, 1), 0., atol=1e-16)
        right = pressure(np.pi/4, 1)
        self.assertGreater(abs(right).max(), 0.)
        np.testing.assert_allclose(right, -pressure(-np.pi/4, 1))
        np.testing.assert_allclose(right, pressure(np.pi/4, -1))

    def test_afterlength_tuning(self):
        """G1. With pinned ends the weight gives continuous displacement
        and the jump in transverse string force sustains its acceleration."""
        import numpy as np
        import cello_prelude as p
        wires = p.strings()
        i, x, mass = p.wolf_weight(wires)
        _, tension, density = wires[i, :3]
        omega = 2*np.pi*194.
        k = omega*np.sqrt(density/tension)
        # Propagate unit initial slope from the fixed bridge, apply the
        # inertial force and continue to the other end.
        y = np.sin(k*x)/k
        slope = np.cos(k*x) - mass*omega**2*y/tension
        end = k*(p.AFTERLENGTH-x)
        self.assertAlmostEqual(y*np.cos(end) + slope*np.sin(end)/k, 0.)

    def test_bow_and_finger_motion(self):
        """G3. The opening attack seats the bow and keeps its travel on the hair."""
        import numpy as np
        import cello_prelude as p
        notes, strokes, duration = p.score()
        control, x = p.gestures(notes, strokes, duration, p.strings())
        self.assertTrue(np.all((0 < x) & (x < p.hair()[2])))
        self.assertTrue(np.allclose(2000*np.diff(x), control[:-1,0,2]+control[1:,0,2]))
        a,b,i,_,_ = notes[0]
        self.assertEqual(control[a+6,i,2], 0.)
        self.assertGreater(control[a+6,i,3], 0.)
        self.assertGreater(np.ptp(control[a:b-30,i,0]), 0.)
        # The first two treble notes switch fingers on the A string.
        # Do not drag the previous stop through the intervening pitches.
        a,_,i,_,_ = notes[2]
        self.assertEqual(len(np.unique(control[a-20:a+1,i,0])), 2)
        self.assertGreater(notes[-1][1]-notes[-1][0], 2000)
        self.assertGreater(duration-notes[-1][1], 1500)
        self.assertTrue(np.all((control[:,:,3]>0).sum(axis=1) <= 2))
        for a,b,i,_,_ in notes:
            self.assertGreater(control[a:b,i,3].max(), 0.)
        self.assertTrue(np.all(control[-1,:,3] == 0))

    def test_rocking_directivity(self):
        """G1/G3. Opposite patches cancel on axis and reverse across the centre."""
        import numpy as np
        import cello_receiver as receiver
        spread = receiver.spacing()
        self.assertAlmostEqual(spread, .070290816)
        def observe(angle, n):
            return receiver.rocking(spread, angle, n)

        self.assertLess(abs(observe(0, 32)).max(), 1e-15)
        right = observe(math.pi/4, 32)
        self.assertGreater(abs(right).max(), 0)
        np.testing.assert_allclose(right, -observe(-math.pi/4, 32), atol=1e-15)
        # The first time moment is zero since R cancels 1/R and the two
        # patches have identical areas. Linear interpolation preserves it.
        self.assertLess(abs(right @ np.arange(len(right))), 1e-13)
        fine = observe(math.pi/4, 64)
        self.assertLess(np.linalg.norm(right-fine)/np.linalg.norm(fine), .01)

    def test_measured_lengths_and_fixed_ribbon(self):
        """G0. The entire hair ribbon must lie in front of the bridge."""
        lines = cello.stroke().splitlines()
        self.assertEqual(lines[1], "audio 48000 77600 4 128")
        wires = [s.split() for s in lines if s.startswith("string ")]
        self.assertEqual(len(wires), 4)
        for row, stop in zip(wires, [.69, .70, .69, .69]):
            length, ratio = float(row[2]), float(row[8])
            self.assertAlmostEqual(length * ratio, stop)
            self.assertAlmostEqual(length * (1-ratio), .116)
        motion = [r.split() for r in lines if r.startswith(("initial\t", "event\t"))]
        self.assertEqual(len(motion), 270)
        self.assertEqual(len({r[-1] for r in motion}), 1)
        centre = float(motion[0][-1]) * float(wires[0][2])
        self.assertTrue(.005 < centre < .69 - .005)
        self.assertEqual(float(motion[-1][-2]), 0)
        self.assertGreater(max(float(r[-3]) for r in motion), .3)

    def test_distinct_physical_bridge_nodes(self):
        """G3. A misplaced bridge or repeated contact must fail this check."""
        points = []
        active = False
        for line in cello.TABLE.read_text().splitlines():
            if line.startswith("component\t"):
                active = line.split()[1] == "bridge"
            if active and line.startswith("node\t"):
                points.append(tuple(map(float, line.split()[1:3])))
        contacts = [tuple(map(float, r.split()[1:])) for r in cello.OPTIONS.read_text().splitlines()
                    if r.startswith("bridge ")]
        nodes = [min(points, key=lambda p: math.dist(x, p)) for x in contacts]
        self.assertEqual(len(set(nodes)), 4)
        self.assertLess(max(math.dist(x, p) for x, p in zip(contacts, nodes)), .0021)
        self.assertEqual(sorted(range(4), key=lambda i: nodes[i][0]), [2, 1, 0, 3])

    def test_signed_reactions_and_clock(self):
        """G0. Preserve one PCM sample, ribbon signs and mixed contact."""
        bow = ["sample port regime slip_velocity_m_s traction_n normal_force_n".split(),
               "1 0 Sticking 0 1 2".split(), "1 1 Sliding -1 -0.25 1".split(),
               "1 2 Released 0 0 0".split()]
        links = ["sample connection_0_n connection_1_n connection_2_n connection_3_n".split(),
                 "1 -2 3 4 -5".split()]
        def join(rows, reactions):
            return cello.join_frames(struct.pack("<h", -42), iter(rows), iter(reactions))
        self.assertEqual(cello.FRAME.unpack(join(bow, links)), (-42, 1, 2, .75, 3, 0, -2, 3, 4, -5))
        for rows, forces in [(bow[:-1], links), (bow, links[:-1]), (bow + bow[1:], links),
                             (bow[:2] + bow[2:][::-1], links), (bow, links + links[1:])]:
            with self.assertRaises(ValueError):
                join(rows, forces)


if __name__ == "__main__":
    unittest.main()
