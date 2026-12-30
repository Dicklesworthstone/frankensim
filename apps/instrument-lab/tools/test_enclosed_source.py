"""A machine in a cabinet: the panel that moves, the walls around it, the room."""
import unittest

import numpy as np
from baffled_radiation import BaffledSurface
from enclosed_source import LENGTH, Enclosure, OpenBand, heard
from room_boundary import air_propagation, diffuse_wall
from test_thin_wall_radiation import cabinet
from thin_wall_radiation import ThinWalls

RHO, C, RATE = 1.2, 343., 48000
SIDE, N, AREA = .4, 8, .16


class CabinetStep(unittest.TestCase):
    """A panel shakes in one face of a closed box.

    Small against the wave it feeds the whole space, rho S a/(4 pi r). In an
    endless wall the same panel feeds half of it, rho S a/(2 pi r). Every
    loudspeaker without a wall behind it has this step of 6 dB.
    """
    @classmethod
    def setUpClass(cls):
        walls = cabinet(N, SIDE)
        cls.walls = ThinWalls(walls.centre, walls.half_u, walls.half_v, dtype=np.float32, threads=2)
        face = walls.centre[:N*N]
        # The baffle's frame has the moving face looking along +z.
        cls.axis = np.argmax(abs(walls.normal[0]))
        assert cls.axis == 2 and walls.normal[0, 2] > 0
        cls.centre = face.mean(axis=0)
        cls.surface = BaffledSurface(np.column_stack((face, walls.area[:N*N], np.ones(N*N))), RHO, C, RATE, centre=cls.centre)
        cls.motion = np.ones((N*N, 1))
        wall = diffuse_wall(.3)
        # Only the direct path counts in these tests: no wall hits.
        cls.room = Enclosure((30., 30., 30.), (15., 15., 10.), [(wall, wall)]*3, air_propagation(RATE, 1024, .5))
        cls.point = cls.centre+[0, 0, 9.]

    def levels(self, bands):
        (kernel, rays), = heard(self.surface, [self.point], self.room, order=0, bands=bands, jobs=2)
        self.assertEqual(rays, 1)
        f = np.arange(LENGTH//2+1)*RATE/LENGTH
        p = abs(np.fft.rfft(kernel[:, 0].astype(float), LENGTH))*9/(RHO*AREA)
        return lambda lo, hi: np.sqrt((p[(f >= lo) & (f < hi)]**2).mean())

    def test_under_the_crossover_the_cabinet_feeds_the_whole_space(self):
        wall = self.levels([])
        low = OpenBand(self.walls, self.motion, np.arange(20., 201, 20), (100., 180.))
        both = self.levels([low])
        self.assertAlmostEqual(wall(20, 60)*2*np.pi, 1, delta=.03)
        self.assertAlmostEqual(both(20, 60)*4*np.pi, 1, delta=.06)
        self.assertAlmostEqual(both(400, 900)/wall(400, 900), 1, delta=1e-4)

    def test_a_second_band_takes_the_place_of_what_lies_under_its_own_crossover(self):
        # Two stretches of one solve meet without a seam.
        whole = self.levels([OpenBand(self.walls, self.motion, np.arange(20., 281, 20), (200., 260.))])
        parts = self.levels([OpenBand(self.walls, self.motion, np.arange(100., 281, 20), (200., 260.)),
                             OpenBand(self.walls, self.motion, np.arange(20., 181, 20), (100., 160.))])
        for lo in range(20, 300, 40):
            self.assertAlmostEqual(parts(lo, lo+40)/whole(lo, lo+40), 1, delta=.01)

    def test_the_threads_do_not_change_the_answer(self):
        one = ThinWalls(self.walls.centre, self.walls.half_u, self.walls.half_v, dtype=np.float32)
        points = np.random.default_rng(4).normal(size=(70, 3))+[0, 0, 3.]
        np.testing.assert_array_equal(one.matrix(5.), self.walls.matrix(5.))
        np.testing.assert_array_equal(one.field(5., points), self.walls.field(5., points))


if __name__ == "__main__":
    unittest.main()
