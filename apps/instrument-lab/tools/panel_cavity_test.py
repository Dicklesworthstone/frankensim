"""Independent mechanical and acoustic controls for equipment enclosures."""
import unittest

import numpy as np

from elastic_alloy import axial_load, distributed_mass, yellow_gold
from enclosed_fluid import Fluid, compression_form, wall_loss
from orthotropic_panel import Collar, Sheet, reduce_panel
from panel_cavity import disk_quadrature
from room_boundary import compression_paths


class PanelCavity(unittest.TestCase):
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
        limit=(4*wall.transverse*.001/.1)/(7800*.02+4*wall.density*.001*.1/3)
        errors=[]
        for modulus in (2.1e10,2.1e11):
            face=Sheet(7800,modulus,modulus,.3,modulus/2.6)
            model=reduce_panel(p,faces,np.c_[p[:,:2],np.full(25,.02)],face,collar,[],
                               centre=(0,0),radii=(.5,.5),degree=4,membrane=3,retained=5,
                               port_xy=np.array([[0.,0.]]),lever_y=.1)
            errors.append(1-model.squared[0]/limit)
        self.assertTrue(0<errors[1]<errors[0]/9 and errors[1]<1.e-4,errors)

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
