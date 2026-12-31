"""Independent mechanical and acoustic controls for equipment enclosures."""
import unittest

import numpy as np

from baffled_radiation import BaffledSurface, Screen, observe
from duct_observation import volume_paths, receive_flows
from elastic_alloy import (axial_load, circular_rigidity, distributed_mass, drawn_radius,
                           fibre_section, point_inertia, yellow_gold)
from enclosed_fluid import Fluid, compression_form, wall_loss
from modal_response import ReceiverPlan, record_loads
from orthotropic_panel import Collar, Sheet, reduce_panel
from panel_cavity import disk_quadrature
from room_boundary import compression_paths, pressure_trains, receiver_images
from section_variation import vary_thickness


class PanelCavity(unittest.TestCase):
    def test_g1_free_payload(self):
        """A sliding payload changes the centre of mass of a two-cart isolator."""
        from elastic_attachment import recoil_projection

        # Columns are the host's unit-mass elastic mode and common translation.
        m, k = 2., 180.
        s = 1/np.sqrt(2*m)
        carts = np.array([[-s, 1.], [s, 1.]])
        for payload in (0., 3.):
            masses = np.array([m, m+payload])
            inertia = carts.T @ np.diag(masses) @ carts
            lift = recoil_projection(inertia, [1])
            motion = (carts @ lift).ravel()
            self.assertAlmostEqual(masses @ motion, 0.)
            omega2 = k*np.diff(motion)[0]**2/(masses @ motion**2)
            self.assertAlmostEqual(omega2, k*(1/m+1/(m+payload)))

    def test_g1_plate_momentum(self):
        """A 6 kg triangular sheet, v_y=x. Integrate linear and angular momentum."""
        from perforated_shell import mobile_sections

        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        velocity = np.zeros((1, 3, 3))
        velocity[0, :, 1] = points[:, 0]
        q, h = mobile_sections(points, np.array([[0, 1, 2]]), velocity, 12.)
        np.testing.assert_allclose(h[:, 0], [0., 2., 0., 0., 0., 1.])
        np.testing.assert_allclose(h[:, 1:], h[:, 1:].T)
        self.assertAlmostEqual(h[-1, -1], 2.)
        np.testing.assert_array_equal(q[-1], np.cross([0., 0., 1.], points))

    def test_g1_tapered_cover(self):
        # A right triangular access cover, vertices (0,0), (2,0), (0,1).
        # One admissible translation v=y in the grain direction. Mean
        # square displacement is 1/6, axial strain is one everywhere.
        card = dict(density=600., young_modulus_1=12e9, young_modulus_2=1e9,
                    poisson_ratio_12=.3, shear_modulus_12=.8e9,
                    plane_stress_viscosity_11=9e4, plane_stress_viscosity_22=1e4,
                    plane_stress_viscosity_66=5e3, plane_stress_viscosity_12=2e3,
                    plane_stress_viscosity_16=0., plane_stress_viscosity_26=0.,
                    constant_loss_reference_omega=1200.)
        edges = np.array([[[2., 0.], [0., 1.]]])
        q = np.zeros((1, 3, 3, 1))
        q[0, 2, 1, 0] = 1.
        basis = np.array([[4000., 36., 1.]])
        for dv in (.0003, 0., -.0003):
            mass = 1+600*dv/6
            stiffness = 4000**2+12e9*dv/(1-.3**2/12)
            omega = np.sqrt(stiffness/mass)
            loss = (4000*36+9e4*1200*dv)/(mass*omega)
            row, = vary_thickness(basis, edges, q, np.array([dv]), lambda k, _: card[k])
            np.testing.assert_allclose(row, [omega, loss, 1/np.sqrt(mass)], rtol=1e-13)
            # Turn the sheet, its motion and its fibres together: nothing
            # may change. Turn the fibres alone and the soft axis works.
            for angle in (np.pi/2, .6):
                c, s = np.cos(angle), np.sin(angle)
                turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                same, = vary_thickness(basis, edges @ turn[:2, :2].T, np.einsum("ij,tvjm->tvim", turn, q),
                                       np.array([dv]), lambda k, _: card[k], (-s, c))
                np.testing.assert_allclose(same, row, rtol=1e-12)
            soft, = vary_thickness(basis, edges, q, np.array([dv]), lambda k, _: card[k], (1., 0.))
            np.testing.assert_allclose(soft[0], np.sqrt((4000**2+1e9*dv/(1-.3**2/12))/mass), rtol=1e-13)
        with self.assertRaises(ValueError):
            vary_thickness(basis, edges, q, np.array([0.]), lambda k, _: card[k], (1., 1.))

    def test_g1_conveyor_cable_and_fibre_tow(self):
        # A symmetric cable carries a block at the midpoint. Choose kL/2
        # = pi/4, where the slope at the block equals k times its travel.
        length, tension, mu = 2., 144., .25
        k = np.pi/(2*length)
        omega = k*np.sqrt(tension/mu)
        mass = point_inertia(length, length/2, tension, mu, omega)
        self.assertAlmostEqual(mass*omega**2, 2*tension*k)
        with self.assertRaises(ValueError):
            point_inertia(length, 0., tension, mu, omega)
        # Splitting a rod into sixteen equal, free filaments keeps the
        # mass and axial stiffness but divides the bending stiffness by 16.
        r, rho, e = .001, 7800., 2.e11
        rod_mass = rho*length*np.pi*r*r
        area, second = fibre_section(rod_mass, rho, length, 16)
        self.assertAlmostEqual(area/(np.pi*r*r), 1.)
        self.assertAlmostEqual(16*e*second/circular_rigidity(r, e), 1.)
        speed = np.sqrt((tension+e*np.pi*r**4/4*(np.pi/length)**2)/(rod_mass/length))
        self.assertAlmostEqual(drawn_radius(length, rho, e, tension, speed/(2*length))/r, 1.)
        with self.assertRaises(ValueError):
            drawn_radius(length, rho, e, tension, .001)

    def test_g1_rig_force_measurement_across_partitions(self):
        # A three-axis shaker applies timed impulses. The last response
        # arrives after three block boundaries, even on the partial block.
        frames, step = 41, 8
        force = np.zeros((frames, 3))
        force[3, 0], force[5, 1], force[8, 2] = 2., -3., .5
        h = np.zeros((3, 33))
        h[0, 3], h[1, 10], h[2, 32] = .5, 1., 4.
        expected = np.zeros(frames)
        expected[[6, 15, 40]] = 1., -3., 2.
        blocks = [force[j:j+step] for j in range(0, frames, step)]
        pressure, work = record_loads(((x, x*.01) for x in blocks), frames, h, 8000, step)
        self.assertAlmostEqual(work, (4+9+.25)*.01/8000)
        np.testing.assert_allclose(pressure[:frames], expected, atol=1.e-14)
        recorder = ReceiverPlan(step, 2.)(frames, [h, -h])
        for block in blocks:
            recorder.observe(block)
        np.testing.assert_allclose(recorder.finish(), [expected/2, -expected/2], atol=1.e-12)
        with self.assertRaises(ValueError):
            recorder.observe(force[:1])

    def test_g1_shaker_in_a_baffle(self):
        # One area element on the centreline, exactly 100 samples from
        # each pressure probe. Opposite faces have opposite normal velocity.
        area, rho, c, rate = .006, 1.2, 320., 32000
        face = BaffledSurface(np.array([[0., 0., 0., area, 1.]]), rho, c, rate,
                             centre=np.zeros(3))
        upper, lower = [face.free_space([0., 0., z])[0] for z in (1., -1.)]
        self.assertAlmostEqual(upper.sum(), rho*area/(2*np.pi))
        np.testing.assert_array_equal(upper, -lower)
        self.assertEqual(np.argmax(abs(upper)), 100)
        t = np.arange(36000)/rate
        omega = 2*np.pi*500
        pressure = observe(np.sin(omega*t)[:, None], [upper, lower], rate)
        analytic = rho*area/(2*np.pi)*omega*np.cos(omega*(t-180/rate))
        np.testing.assert_allclose(pressure[300:, 0], analytic[300:], atol=2.e-4)
        np.testing.assert_array_equal(pressure[:, 0], -pressure[:, 1])

    def test_g3_screen_blocks_direct_and_returns_specular_ray(self):
        # A horizontal hatch at 1 m covers the normal ray. Reflecting a
        # receiver at .5 m in that hatch puts its image at 1.5 m.
        screen = Screen(np.array([-.5, 0., 1.]), 0., np.array([[-1., 1.], [1., 1.]]))
        face = BaffledSurface(np.array([[0., 0., 0., .01, 1.]]), 1.2, 320., 32000,
                             centre=np.zeros(3), screen=screen)
        image = np.array([0., 0., 1.5])
        self.assertIsNone(face.ray(image, False))
        offset, kernel = face.ray(image, True)
        self.assertEqual(offset+np.argmax(kernel), 150)
        self.assertAlmostEqual(kernel.sum(), 1.2*.01/(2*np.pi*1.5))

    def test_g1_compressor_discharge_and_pressure_boundary(self):
        # Same compact source, observed once from its flow and once from
        # the pressure crossing a 0.5 m sphere. No wall hits or air losses.
        cells, delta = receiver_images([6., 5., 4.], [1., 2., 1.], [3., 2., 1.], 0)
        air = np.zeros(65)
        walls = [(0., 0.)]*3
        h = volume_paths(cells, delta, walls, air, 1.2, 320., 32000, aperture_delay=.5)
        y = receive_flows([(np.ones(512)/32000, h)], 32000, 512)
        self.assertEqual(np.argmax(y), 200)
        self.assertAlmostEqual(y.sum(), 1.2/(4*np.pi*2))
        h, = pressure_trains(cells, delta, [0], 1, walls, air, 32000, 320., radius=.5)
        self.assertEqual(np.argmax(h), 150)
        self.assertAlmostEqual(h.sum(), .25)

    def test_g1_coating_at_relaxation(self):
        # A standard linear solid at omega*tau = 1 has equal parts
        # storage increment and loss modulus, each half the step.
        card=dict(e0=2.e9,einf=6.e9,alpha=1.,beta=1.,tau=.001,density=1100)
        coat=Sheet.zener(card,.25,500/np.pi,1000.)
        np.testing.assert_allclose(coat.elastic(),(1100,4.e9,4.e9,.25,1.6e9))
        np.testing.assert_allclose(coat.viscosity,2.e6/(1-.25**2)*np.array([1,1,.25,.375]))

    def test_g1_hatch_on_soft_seal(self):
        # A metre-square cover tends to a rigid piston. Its side wall moves
        # linearly from the cover to the fixed frame, adding 1/3 of its mass.
        x,y=np.mgrid[-.5:.5:5j,-.5:.5:5j]
        p=np.column_stack([x.ravel(),y.ravel(),np.zeros(25)])
        faces=np.array([tri for i in range(20) if i%5<4
                        for tri in ((i,i+5,i+6),(i,i+6,i+1))])
        wall=Sheet(900,1.e5,1.e5,.3,4.e4)
        collar=Collar(wall,.001,800,0.,0.,lambda x:np.full_like(x,.1),
                      lambda q:np.ones(len(q),bool))
        # Symmetric ballast moves with the piston without adding area.
        for load,added in [(None,0),([[.2,.17,6],[-.2,-.17,6]],12)]:
            limit=(4*wall.transverse*.001/.1)/(7800*.02+4*wall.density*.001*.1/3+added)
            errors=[]
            for modulus in (2.1e10,2.1e11):
                face=Sheet(7800,modulus,modulus,.3,modulus/2.6)
                model=reduce_panel(p,faces,np.c_[p[:,:2],np.full(25,.02)],face,collar,[],
                                   centre=(0,0),radii=(.5,.5),degree=4,membrane=3,retained=5,
                                   port_xy=np.array([[0.,0.]]),lever_y=.1,payload=load)
                errors.append(1-model.squared[0]/limit)
            self.assertTrue(0<errors[1]<errors[0]/9 and errors[1]<1.e-4,errors)

        # Move the reference plane 1 mm off centre. A bonded layer of
        # the same steel restores the mass and neutral-axis stiffness
        # of the original plate, up to the weak in-plane edge support.
        def hatch(thickness,film=None):
            return reduce_panel(p,faces,np.c_[p[:,:2],np.full(25,thickness)],face,collar,[],
                                centre=(0,0),radii=(.5,.5),degree=4,membrane=3,retained=9,
                                port_xy=np.array([[0.,0.]]),lever_y=.1,film=film)
        np.testing.assert_allclose(hatch(.018,(face,.002)).squared,hatch(.020).squared,rtol=1.e-7)

    def test_g0_pressure_returns_the_same_work(self):
        # A compression probe in a liquid-filled tank loads two face nodes.
        squared=np.array([4.,9.])
        f=np.array([[.1,.2],[-.1,.1]])
        p=np.array([[1.,-1.]])
        k,g=compression_form(squared,f,np.array([11.]),p,5.)
        q=np.array([2.,1.,-1.])
        self.assertAlmostEqual(q@k@q,4*4+9+(5*(.2*2+.1)-11)**2)
        np.testing.assert_array_equal(k,k.T)
        liquid=Fluid(1000.,1480.,0.,0.,4180.,0.)
        np.testing.assert_array_equal(wall_loss(np.ones(3),g,np.eye(1),np.eye(1),.1,liquid),0.)

    def test_g1_circular_piston_second_radial_moment(self):
        points,w=disk_quadrature(np.zeros(3),.2,3,8)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertAlmostEqual(w@np.sum(points**2,axis=1),.2**2/2)

    def test_g1_first_reflection_in_duct_test_room(self):
        # A single reflecting wall at x=0 gives one path from x=-1 to x=2.
        result=compression_paths([5.,4.,3.],[1.,2.,1.],[1.,0.,0.],
                                 [(.75,1.),(1.,1.),(1.,1.)],1,.1,320.,48000)
        (delay,gain),=[row for row in result if row[1]]
        self.assertEqual(delay,300.)
        self.assertAlmostEqual(gain,.5*.1/(4*np.pi*320**2*3),places=20)

    def test_g1_vibrating_wire_load_cell(self):
        rod=yellow_gold().tensioned_rod(.75,.0006,55.,.2)
        length,load,mu,ei=rod[:4]
        k=np.pi/length
        speed=np.sqrt((load+ei*k*k)/mu)
        self.assertAlmostEqual(speed*k,2*np.pi*55.)
        self.assertAlmostEqual(distributed_mass(length,load,ei,speed),mu)
        self.assertAlmostEqual(axial_load(length,mu,ei,speed),load)
        with self.assertRaises(ValueError):
            yellow_gold().tensioned_rod(.75,.0006,500.,.2)
