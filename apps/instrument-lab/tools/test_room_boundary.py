"""Tabulated linings and floors of two materials, checked on a machine enclosure and a reverberation chamber."""
import unittest

import numpy as np

from room_boundary import (OCTAVES, PathTable, cavity_paths, diffuse_absorption, floor_landings,
                           patched_floor_paths, pressure_trains, receiver_images, tabulated_wall)

HZ, SIZE = 48000, 8192
F = np.fft.rfftfreq(SIZE, 1/HZ)


class TabulatedWall(unittest.TestCase):
    def test_facing_over_the_lining_of_a_machine_enclosure(self):
        # A limp sheet of m kg/m2 on a sealed gap d with resistance r is a
        # known admittance. Its absorption in six bands is the only input,
        # and the identified wall must return it.
        rho, c = 1.2, 343.

        def facing(f, m, r, d=.08):
            s = 2j*np.pi*f
            return rho*c/(r+m*s+rho*c*c/(d*s))

        def seen(f):
            return diffuse_absorption(np.interp(f, F, wall.real)+1j*np.interp(f, F, wall.imag))
        between = np.geomspace(140, 3500, 40)
        for m, r, missed in ((.1, 900., (0, .12)), (.4, 600., (.2, .3))):
            table = diffuse_absorption(facing(np.array(OCTAVES), m, r))
            wall = tabulated_wall(table, HZ, SIZE)
            self.assertLess(abs(seen(OCTAVES)-table).max(), .1)
            # The heavier sheet resonates at 297 Hz. Six numbers do not
            # contain a peak between two bands, and the wall lacks it.
            worst = abs(seen(between)-diffuse_absorption(facing(between, m, r))).max()
            self.assertGreaterEqual(worst, missed[0])
            self.assertLess(worst, missed[1])
        # A still heavier one is sharper than the elements at its own band.
        with self.assertRaises(ValueError):
            tabulated_wall(diffuse_absorption(facing(np.array(OCTAVES), 2.5, 900.)), HZ, SIZE)

    def test_a_table_gives_a_causal_wall_that_never_amplifies_or_none(self):
        with self.assertRaises(ValueError):     # no passive smooth wall does this
            tabulated_wall((.9, .01, .9, .01, .9, .01), HZ, SIZE)
        for table in ((.6, .3, .1, .1, .1, .1), (.02, .06, .15, .4, .6, .6), (.4, .6, .8, .9, .9, .9)):
            wall = tabulated_wall(table, HZ, SIZE)
            self.assertGreater(wall.real.min(), 0)
            # An octave below the table nothing but its end decides.
            low = diffuse_absorption(np.interp(62.5, F, wall.real)+1j*np.interp(62.5, F, wall.imag))[0]
            self.assertLess(abs(np.log(low/table[0])), np.log(2.5))
            for cosine in (1., .3, .02):
                ratio = (cosine-wall)/(cosine+wall)
                self.assertLessEqual(abs(ratio).max(), 1+1e-12)
                # The window's second half holds the times before the arrival.
                echo = np.fft.irfft(ratio)
                self.assertLess((echo[SIZE//2:]**2).sum(), 1e-6*(echo**2).sum())

    def test_reverberation_chamber_decays_at_the_rate_of_its_lining(self):
        # Along a direction u a ray meets c sum(|u_i|/L_i) walls a second.
        # The independent answer integrates that loss over the sphere.
        size = np.array([6.3, 5.1, 4.2])
        wall = tabulated_wall((.12,)*6, HZ, SIZE)
        cells, delta = receiver_images(size, (2.1, 1.7, 1.3), (4.4, 3.2, 2.6), 34)
        d = np.linalg.norm(delta, axis=1)
        band = (F > 710) & (F < 1420)
        level = []
        for near in (4., 70.):
            shell = np.flatnonzero((d > near) & (d < near+6.))
            shell = shell[::max(1, len(shell)//400)]
            h = np.fft.rfft(cavity_paths(cells[shell], delta[shell], [(wall, wall)]*3, np.zeros(SIZE//2+1)))
            level.append(np.log((abs(h[:, band])**2).mean()))
        u = np.random.default_rng(1).normal(size=(200000, 3))
        u = abs(u)/np.linalg.norm(u, axis=1)[:, None]
        y = np.interp(1000., F, wall.real)+1j*np.interp(1000., F, wall.imag)
        loss = (np.log(abs((u-y)/(u+y))**2)/size*u).sum(1)
        want = np.log(np.exp(73*loss).mean()/np.exp(7*loss).mean())
        self.assertLess(want, -1.5)
        self.assertLess(abs((level[1]-level[0])/want-1), .08)


class PatchedFloor(unittest.TestCase):
    size, start, seat = np.array([9., 7., 4.]), np.array([2., 3., 1.2]), np.array([6.5, 4., 1.7])

    def test_landings_mirror_the_direct_ray_and_fold_into_the_room(self):
        cells, delta = receiver_images(self.size, self.start, self.seat, 5)
        rows, points = floor_landings(self.size, self.start, delta)
        np.testing.assert_array_equal(np.bincount(rows, minlength=len(cells)), (abs(cells[:, 2])+(cells[:, 2] < 0))//2)
        self.assertTrue(np.all((points >= 0) & (points <= self.size[:2])))
        only = np.flatnonzero((cells == (0, 0, -1)).all(1))[0]
        share = self.start[2]/(self.start[2]+self.seat[2])
        np.testing.assert_allclose(points[rows == only][0], self.start[:2]+share*(self.seat-self.start)[:2])

    def test_uniform_floors_recover_the_ordinary_paths_and_a_strip_differs(self):
        cells, delta = receiver_images(self.size, self.start, self.seat, 4)
        wood = tabulated_wall((.4, .3, .2, .2, .15, .1), HZ, SIZE)
        felt = tabulated_wall((.4, .6, .8, .9, .9, .9), HZ, SIZE)
        wall = tabulated_wall((.2, .15, .1, .05, .04, .05), HZ, SIZE)
        air = np.zeros(SIZE//2+1)+1e-4
        walls = [(wall, wall), (wall, wall), (felt, wall)]

        def run(area):
            return patched_floor_paths(cells, self.start, delta, self.size, walls, air, area, wood)
        plain = cavity_paths(cells, delta, walls, air)
        np.testing.assert_allclose(run((0, 9, 0, 7)), cavity_paths(cells, delta, walls[:2]+[(wood, wall)], air), atol=1e-12)
        np.testing.assert_allclose(run((-2, -1, 0, 7)), plain, atol=1e-12)
        self.assertGreater(abs(run((0, 4, 0, 7))-plain).max(), .01)

    def test_rough_walls_keep_their_share_at_every_hit_but_those_on_the_smooth_plate(self):
        # A compressor on a steel plate in a hall of ribbed walls: paths are
        # counted by hand, up to two hits, the plate under the machine.
        plate, steel = (1., 4., 2., 5.), tabulated_wall((.02,)*6, HZ, SIZE)
        wall = tabulated_wall((.2, .15, .1, .05, .04, .05), HZ, SIZE)
        cells, delta = receiver_images(self.size, self.start, self.seat, 2)
        rest = [(wall, wall)]*3, np.zeros(SIZE//2+1)+1e-4, plate, steel
        smooth = patched_floor_paths(cells, self.start, delta, self.size, *rest)
        keeps = np.sqrt(1-np.linspace(.1, .6, SIZE//2+1))       # rougher for shorter waves
        rough = patched_floor_paths(cells, self.start, delta, self.size, *rest, keeps)
        # The floor image lands at x = 2+4.5*1.2/2.9 = 3.9, y = 3.4, on the
        # plate: nothing is lost. Floor and ceiling: x = 2.7, y = 3.2, once.
        hits = {(0, 0, 0): 0, (1, 0, 0): 1, (0, 1, 1): 2, (0, 0, -1): 0, (0, 0, -2): 1}
        seen = set()
        for cell, a, b in zip(map(tuple, cells), np.fft.rfft(smooth), np.fft.rfft(rough)):
            if cell in hits:
                np.testing.assert_allclose(b, a*keeps**hits[cell], atol=1e-12)
                seen.add(cell)
        self.assertEqual(seen, set(hits))
        np.testing.assert_array_equal(smooth, patched_floor_paths(cells, self.start, delta, self.size, *rest, 1.))

    def test_tabulated_reflections_return_the_exact_paths(self):
        # A pump in a workshop: three finishes, a soft mat under the
        # machine, 1300 images. The table rounds only the angle.
        cells, delta = receiver_images(self.size, self.start, self.seat, 5)
        wall = [tabulated_wall(a, HZ, SIZE) for a in (
            (.2, .15, .1, .05, .04, .05), (.4, .3, .2, .2, .15, .1), (.4, .6, .8, .9, .9, .9))]
        walls = [(wall[0], wall[1]), (wall[2], wall[0]), (wall[1], wall[0])]
        air, mat = np.zeros(SIZE//2+1)+1e-4, (1., 4., 2., 5.)
        exact = patched_floor_paths(cells, self.start, delta, self.size, walls, air, mat, wall[2])

        def worst(angles):
            table = PathTable(self.size, self.start, walls, air, mat, wall[2], angles=angles)(cells, delta)
            return np.sqrt(((table-exact)**2).sum()/(exact**2).sum())
        fine = worst(1024)
        self.assertLess(fine, 2e-3)
        self.assertGreater(worst(32), 10*fine)      # the angle is the only thing rounded
        # The sum over all images takes either evaluator.
        many = dict(channel=np.zeros(len(cells), int), count=1, walls=walls, air=air, rate=HZ, speed=343., tail_limit=1e-3)
        table = PathTable(self.size, self.start, walls, air, mat, wall[2])
        a = pressure_trains(cells, delta, paths_of=table, **many)
        b = pressure_trains(cells, delta, paths_of=lambda c, d: patched_floor_paths(
            c, self.start, d, self.size, walls, air, mat, wall[2]), **many)
        self.assertLess(np.sqrt(((a-b)**2).sum()/(b**2).sum()), 2e-3)
        self.assertGreater(abs(b-pressure_trains(cells, delta, **many)).max(), .01*abs(b).max())


if __name__ == "__main__":
    unittest.main()
