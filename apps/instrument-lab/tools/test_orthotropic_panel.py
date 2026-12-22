"""G1. A cable pulls an offset lug on a rectangular hatch."""
import unittest

import numpy as np

from orthotropic_panel import Collar, Sheet, SheetPatch, reduce_panel


class Panel(unittest.TestCase):
    def test_g1_access_hatch_doubler(self):
        # Recover the kinetic form for a rigid translation and rotation
        # from the complete mass-normalized quadratic basis. The extra
        # mass and moment of the aperture surround are known exactly.
        plate=Sheet(2700.,70e9,70e9,.33,26e9)
        layer=Sheet(7800.,200e9,200e9,.30,77e9,(40.,40.,12.,14.))
        rim=Collar(plate,.002,2700.,.008,.004,
                   lambda x: np.full(len(x),.08),lambda xy: np.ones(len(xy),bool))
        x,y=np.meshgrid(np.linspace(-.2,.2,5),np.linspace(-.1,.1,5))
        nodes=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
        k=np.arange(x.size).reshape(x.shape)[:-1,:-1].reshape(-1,1)
        faces=np.vstack((k+[0,1,5],k+[5,1,6]))
        a,b,h=.035,.073,.0015
        ring=SheetPatch.annulus(layer,[.03,0.],a,b,h,-1,radial=3,segments=12)
        def mount(*pieces):
            return reduce_panel(nodes,faces,nodes+[0.,0.,.003],plate,rim,[],
                                centre=(0.,0.),radii=(.2,.1),degree=2,membrane=2,retained=6,
                                port_xy=nodes[[12],:2],lever_y=0.,patches=pieces)
        bare,reinforced=mount(),mount(ring)
        def inertia(model):
            q=np.linalg.lstsq(model.shapes,np.c_[np.ones(x.size),x.ravel()],rcond=None)[0]
            return q.T@q
        mass=layer.density*h*np.pi*(b*b-a*a)
        expected=mass*np.array([[1.,.03],[.03,.03**2+(a*a+b*b)/4]])
        np.testing.assert_allclose(inertia(reinforced)-inertia(bare),expected,atol=1e-12)
        self.assertGreater(np.trace(reinforced.damping),0.)
        # A weight alone cannot provide the bending stiffness of a bond.
        def bend(model):
            q=np.linalg.lstsq(model.shapes,x.ravel()**2,rcond=None)[0]
            return model.squared@(q*q)
        # Parallel-axis stretch adds to at least the centroidal term.
        modulus=layer.longitudinal/(1-layer.poisson**2)
        centroidal=4*modulus*h**3/12*np.pi*(b*b-a*a)
        self.assertGreater(bend(reinforced)-bend(bare),centroidal)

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
