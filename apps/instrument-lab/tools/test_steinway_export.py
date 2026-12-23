"""G0. Nodal shapes recovered from samples inside a triangle mesh."""
import unittest

import numpy as np

from steinway_export import nodal_shapes


def panel(n=5):
    """A sheared square panel of 2 n^2 triangles and twelve samples in each."""
    grid = np.array([(i+.3*j, .8*j) for j in range(n+1) for i in range(n+1)], float)/n
    corner = np.array([j*(n+1)+i for j in range(n) for i in range(n)])
    cells = np.vstack((np.stack((corner,corner+1,corner+n+2),1),
                       np.stack((corner,corner+n+2,corner+n+1),1)))
    # Three points in each quarter of the triangle.
    inside = np.array(((4,1,1),(1,4,1),(1,1,4)))/6
    corners = np.eye(3)
    middle = (corners+np.roll(corners,-1,0))/2
    quarters = [(corners[0],middle[0],middle[2]),(middle[0],corners[1],middle[1]),
                (middle[2],middle[1],corners[2]),tuple(middle)]
    return grid,cells,np.vstack([inside@np.array(q) for q in quarters])


class NodalShapes(unittest.TestCase):
    def setUp(self):
        self.points,self.cells,self.weights = panel()
        self.at = self.weights@self.points[self.cells]

    def test_linear_cells_return_their_own_nodes(self):
        field = np.random.default_rng(4).standard_normal((len(self.points),3))
        points,cells,shapes = nodal_shapes(self.points,self.cells,self.weights,
                                           self.weights@field[self.cells])
        self.assertIs(points,self.points)
        self.assertIs(cells,self.cells)
        np.testing.assert_allclose(shapes,field,atol=1e-12)

    def test_curved_cells_are_drawn_in_quarters(self):
        # The bending of a uniformly loaded panel is close to this field, which
        # no straight-sided drawing of the first mesh can follow.
        def field(p):
            x,y = p[...,0],p[...,1]
            return np.stack((x*x-2*x*y+.5*y*y+y,1-y*y),-1)
        points,cells,shapes = nodal_shapes(self.points,self.cells,self.weights,field(self.at))
        self.assertEqual(len(cells),4*len(self.cells))
        np.testing.assert_array_equal(points[:len(self.points)],self.points)
        np.testing.assert_allclose(shapes,field(points),atol=1e-7)
        twice = lambda p,c: np.linalg.det(p[c][:,1:]-p[c][:,:1])
        np.testing.assert_allclose(twice(points,cells).reshape(-1,4).sum(1),
                                   twice(self.points,self.cells),atol=1e-14)
        self.assertGreater(twice(points,cells).min()*twice(self.points,self.cells).min(),0.)

    def test_a_field_finer_than_the_mesh_is_refused(self):
        with self.assertRaises(ValueError):
            nodal_shapes(self.points,self.cells,self.weights,np.sin(40*self.at[...,:1]))


if __name__ == "__main__":
    unittest.main()
