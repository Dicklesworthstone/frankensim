"""G1 and G3 checks on independent mechanical and acoustic fixtures."""
import unittest

import numpy as np

import impact_response
from baffled_radiation import BaffledSurface
from elastic_alloy import moving_support_basis, moving_support_field, pinned_frequencies
from elastic_attachment import offset_ports
from elastic_section import circular_moments, rectangular_rigidity, winding_pitch
from modal_response import MotionSampler, ReceiverPlan, kernels, outgoing_field, port_power
from modal_response import RelaxingModes, lumped_modes, velocity_coordinates
from radiating_surface import integrated_flows, normal_modes, patch_fluxes, radiated_power


class SupportedStructure(unittest.TestCase):
    def test_g1_distant_pump_ring_across_recorder_blocks(self):
        # Two bearings drive a pair of independent resonant casing modes.
        # Compare the delayed pressure to convolving the full response
        # of each mode with the load at each bearing.
        body = np.array([[72., 1.7, .1, .9], [204., 33., -.7, .2]])
        paths = np.zeros((14, 2))
        paths[[2, 13]] = [[1., -.5], [.26, .12]]
        force = np.random.default_rng(193).normal(size=(6137, 2))
        full = kernels(body, paths, rate=512)
        split = kernels(body, paths, rate=512, split=19)
        np.testing.assert_allclose(split.ring_energy(), (full[:, 19:]**2).sum(axis=1),
                                   rtol=1e-11, atol=1e-15)
        plan = ReceiverPlan(127, 1.)
        bank = plan(len(force), [split, np.eye(2)])
        for start in range(0, len(force), plan.block):
            bank.observe(force[start:start+plan.block])
        p, quick = bank.finish()
        expected = sum(np.convolve(f, h[:len(f)])[:len(f)] for f, h in zip(force.T, full, strict=True))
        # The finite reference truncates each pole after its 1e-9
        # envelope. The free response continues through the last sample.
        np.testing.assert_allclose(p, expected, rtol=1.2e-7, atol=3e-8)
        np.testing.assert_array_equal(quick, (force[:, 0]+np.r_[0., force[:-1, 1]]).astype("f"))
        with self.assertRaises(ValueError):
            kernels(body, paths, rate=512, split=16)

    def test_g1_armoured_lead_pitch(self):
        # One metre of 4 mm insulation carries 2000 turns of 0.5 mm steel.
        # Unroll the armour onto a plane to get its length independently.
        turns = 2000
        length = np.hypot(1, turns*np.pi*.0045)
        mass = 950*np.pi*.002**2 + 7800*np.pi*.00025**2*length
        pitch = winding_pitch(.005, mass, 950, 7800)
        self.assertAlmostEqual(turns*pitch, 1, delta=1e-8)
        for impossible in (0., .001, 1., np.nan):
            with self.assertRaises(ValueError):
                winding_pitch(.005, impossible, 950, 7800)

    def test_g1_translating_and_rotating_machine_pad(self):
        h = .2
        grid = np.array([[-1, -1], [0, -1], [0, 0], [-1, 0]])
        x, y, arm = -.05, -.15, -.4
        port = offset_ports(grid, h, np.eye(4), [(x, y, arm)])[0]
        # A rigid translation and known slopes. Reversing a lever reverses
        # its moment while leaving the normal reaction intact.
        v = 1.2 + h*(grid @ [2., -3.])
        np.testing.assert_allclose(port @ v, [1.2 + 2*x - 3*y, 2*arm])
        force = np.array([-11., 4.5])
        self.assertAlmostEqual((port.T @ force) @ v, force @ (port @ v))
        with self.assertRaises(ValueError):
            offset_ports(grid[1:], h, np.eye(3), [(x, y, arm)])

    def test_g1_inertial_projection(self):
        # Two carts on three springs. The modes of the generalized
        # eigenproblem have distinct effective mass in physical space.
        mass = np.array([2., 5.])
        stiffness = np.array([[12., -4.], [-4., 15.]])
        eigen, shapes, _ = lumped_modes(mass, stiffness)
        np.testing.assert_allclose(10*eigen**2 - 90*eigen + 164, 0., atol=1e-12)
        velocity = np.array([[1., 2.], [-1., 3.], [0., 0.]])
        v = velocity_coordinates(mass, shapes, velocity, chunk=2)
        np.testing.assert_allclose(v @ shapes.T, velocity, atol=2e-7)
        low, trial, error = lumped_modes(mass, stiffness, 1)
        self.assertAlmostEqual(low[0], eigen[0])
        self.assertLess(error[0], 1e-12)
        self.assertLess((velocity_coordinates(mass, trial, velocity)**2).sum(), (v*v).sum())
        with self.assertRaises(ValueError):
            lumped_modes(mass, np.zeros((2, 2)))

    def test_g1_duct_end_piston(self):
        # Lumped mass on a spring with a local relaxing fluid load. Verify
        # the driving impedance in physical units and the pressure phase
        # on opposite sides using the single-cell Rayleigh integral.
        m, k, damping, h, rho, c, d = .32, 9300., .55, .12, 1.24, 341., 1.3
        shape = 1/np.sqrt(m)
        surface = BaffledSurface(np.array([[0., 0., 4., h*h, shape]]),
                                 rho, c, 48000, centre=[0., 0., 4.])
        modes = RelaxingModes(np.array([k/m]), np.array([damping/m]), *surface.cell_load(h))
        receivers = [surface.harmonic_receiver([0., 0., 4.+z]) for z in (d, -d)]
        w = np.array([20., np.sqrt(k/m), 200., 1200., 8500.])
        args = (w, np.array([[[shape]]]), np.zeros(len(w), int), receivers)
        mobility, pressure = modes.driving_points(*args, retained=0, tile=2)
        s = 1j*w
        resistance = rho*c*h*h*s/(np.sqrt(2*np.pi)*c/h+s)
        z = m*s+damping+resistance+k/s
        expected = rho*h*h*s*np.exp(-s*d/c)/(2*np.pi*d*z)
        np.testing.assert_allclose(mobility[:, 0], 1/z, rtol=1.e-12)
        np.testing.assert_allclose(pressure[:, 0], np.column_stack([expected, -expected]), rtol=1.e-12)
        full, remainder = modes.driving_points(*args, retained=1)
        np.testing.assert_array_equal(full, mobility)
        np.testing.assert_array_equal(remainder, 0.)
        omega, loss, inertia = modes.low_modes(1)
        self.assertTrue(omega[0] < np.sqrt(k/m) and loss[0] > 0 and inertia[0] > 1)
        with self.assertRaises(ValueError):
            RelaxingModes(modes.eigen, modes.loss, -modes.drag, modes.rate)

    def test_g1_pinned_strip_and_conveyor_cable(self):
        bending = rectangular_rigidity(.03, .002, 160e9)
        area, inertia = circular_moments(.02)
        self.assertAlmostEqual(inertia/area, .01**2/4)
        flex = pinned_frequencies(3., 0., bending, .25, 5)
        np.testing.assert_allclose(flex/flex[0], [1., 4., 9., 16., 25.])
        line = pinned_frequencies(3., 400., 0., .25, 5)
        np.testing.assert_allclose(line, np.arange(1, 6)*np.pi*40/3)
        x = np.array([0., .125, .5, 1.])
        basis = moving_support_basis(2., 6, x)
        a, b = np.array([.1, .2]), np.array([-.2, .05])
        n = np.arange(1, 7)
        q = 2*(a[:, None]-(-1)**n*b[:, None])/(np.pi*n)
        np.testing.assert_allclose(moving_support_field(basis, q, a, b),
                                   (1-x)*a[:, None]+x*b[:, None], atol=1e-15)


class Motion(unittest.TestCase):
    def test_g1_impact_on_a_free_mass(self):
        """Two different hammer impulses recover 1/M without using a played signal."""
        mass, rate = 4.75, 4096
        observations = []
        for pulse in ([10, 30, 12], [8, 25, 6, 1]):
            force = np.zeros(2048)
            force[500:500+len(pulse)] = pulse
            data = np.column_stack([force+.02, force/mass-.01])
            observations.append(impact_response.impact_window(
                data, baseline=200, threshold=.2, guard=2, before=100, length=1024))
            with self.assertRaises(ValueError):
                impact_response.impact_window(
                    data, baseline=501, threshold=.2, guard=2, before=100, length=1024)
        settings = dict(band_hz=(100, 600), stop_hz=800, min_coherence=.99,
                        tail=200, length=1000)
        hits = np.array(observations)
        # A half-Hann taper has quadratic error at its flat end. Double
        # the pre-response window and check convergence to the known mass.
        errors = []
        for window in (80, 160, 320):
            kernel, lead = impact_response.accelerance(hits, rate, rate//2, lead=window, **settings)
            self.assertAlmostEqual(kernel.sum(), 0.)
            phase = np.exp(-2j*np.pi*350*(np.arange(len(kernel))-lead)/(rate//2))
            errors.append(abs(phase@kernel-1/mass))
        self.assertTrue(all(3.8 < a/b < 4.2 for a, b in zip(errors, errors[1:])))
        self.assertLess(errors[-1], 1e-6)
        hits[1, 1] *= -1
        with self.assertRaises(ValueError):
            impact_response.accelerance(hits, rate, rate//2, lead=160, **settings)

    def test_g1_panel_acceleration_at_two_receivers(self):
        """A normal force pulse on a small machine cover. Keep the wave flight time."""
        area, density, sound_speed, rate, mass = .005, 1.2, 340., 8000, 5.
        point = np.array([[0., 0., 0., area, 1.]])
        radiator = BaffledSurface(point, density, sound_speed, rate, centre=np.zeros(3))
        force = np.zeros(160)
        force[3] = 2.
        for z in [1.1, -1.1]:
            kernel = np.zeros((64, 1))
            radiator.add_acceleration([0., 0., z], kernel)
            pressure = impact_response.observe(force, np.array([0., 1/mass]), 1, kernel[:, 0])
            self.assertAlmostEqual(pressure.sum(), 2/mass*density*area/(2*np.pi*z))
            self.assertAlmostEqual(pressure@np.arange(len(force))/pressure.sum(),
                                   3 + rate*abs(z)/sound_speed)
        with self.assertRaises(ValueError):
            radiator.add_acceleration([0., 0., 12.], kernel)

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

    def test_g1_flexing_float_radiates_at_every_angle(self):
        """A round float in sea water, moving in flexural patterns, against the spherical series."""
        from scipy.special import eval_legendre, spherical_jn, spherical_yn
        from radiating_surface import Exterior, delays
        R, speed, density, rate = .5, 1500., 1025., 96000
        count = 2400
        z = 1-(2*np.arange(count)+1)/count
        angle = np.pi*(3-np.sqrt(5))*np.arange(count)
        r = np.sqrt(1-z*z)
        unit = np.column_stack((r*np.cos(angle), r*np.sin(angle), z))
        area = 4*np.pi*R*R/count
        xyz, normals = R*unit, area*unit
        ray = np.array([0., np.sin(.45), np.cos(.45)])  # clear of every nodal circle
        order = np.array([0, 1, 2, 3, 4, 6])
        flux = area*eval_legendre(order, z[:, None])
        skin = Exterior.from_skin(xyz, normals, speed, .15, .15)
        plain = Exterior(xyz, normals, (R-.15)*unit[::20], speed)
        worst = {}
        for name, surface in (("oblique", skin), ("normal", plain)):
            error = []
            for ka in (1., 2., 3., 4.):
                omega = np.full(len(order), ka*speed/R)
                for distance in (.8, 40.):
                    receiver = distance*ray
                    p, = surface.pressure_per_acceleration(omega, flux, xyz, [receiver], density)
                    def hankel(x, derivative):
                        return spherical_jn(order, x, derivative)-1j*spherical_yn(order, x, derivative)
                    exact = (-density*R/ka*hankel(ka*distance/R, False)/hankel(ka, True)
                             * eval_legendre(order, np.cos(.45)))
                    error.append(20*np.log10(abs(p/exact)))
                    if name == "oblique":
                        # The retarded kernel is the same law, sampled in time.
                        offset = receiver-xyz
                        path = np.linalg.norm(offset, axis=1)
                        gain, time = 1/(4*np.pi*path), (path-distance+R)*rate/speed
                        h = surface.impulse(time, gain, offset/path[:, None], 1/path, flux, delays, rate)
                        single = delays(time, gain, flux)
                        h[:len(single)] += single
                        sampled = density*(np.exp(-1j*omega[0]*np.arange(len(h))/rate) @ h)
                        np.testing.assert_allclose(sampled*np.exp(1j*ka), p, atol=.01*abs(p).max())
            worst[name] = abs(np.array(error)).max(axis=0)
        self.assertLess(worst["oblique"].max(), 1.)
        self.assertGreater(worst["normal"][:5].max(), 2.)  # the sixth also leaks between patterns
        wide = skin.outgoing(np.geomspace(1e-3, 1e9, 200))
        self.assertTrue(np.all(wide.real > 0) and np.all(wide.imag > 0))
        with self.assertRaises(ValueError):
            Exterior.from_skin(xyz, normals, speed, 0., .15)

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
