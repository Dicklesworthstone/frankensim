"""Enclosures with ribbed walls, heard from machinery with a beam and no instrument in sight."""
import unittest

import numpy as np

import relief_room as relief
from enclosed_band import direction_net
from late_reflections import direction_patches, distant_images
from room_boundary import air_propagation, pressure_trains, tabulated_wall

RATE = 48000
# A press shop: brick between steel columns, crates on the floor, roof beams, the press on a bare plinth.
BRICK, CRATES, ROOF = (.03, .03, .03, .04, .05, .07), (.3, .35, .4, .4, .45, .4), (.2, .15, .1, .05, .04, .05)
SHOP = relief.Room((8.3, 13.1, 5.9), relief.Surface(BRICK, .3, .25), relief.Surface(CRATES, .5, .4),
                   relief.Surface(ROOF, .25, .3), (0., 8.3, 0., 4.2), (.1, .07, .05, .05, .05, .05))
PRESS, AXIS, EAR = (3.1, 2.4, 1.3), (.2, .97, .1), (3.9, 6.8, 1.7)


def even(angle, f):
    """The same in all directions, at the level of a free monopole."""
    return np.ones_like(f)


def hatch(angle, f):
    """An opening of 90 mm radius in a panel, near enough: narrower with frequency."""
    return 1/(1+(f/1900*np.sin(min(angle, np.pi/2)))**2+(angle > np.pi/2)*f/900)


class RoughCube(unittest.TestCase):
    """Sound spreads evenly only in a room of even proportions, so the statistical laws are tried in one."""
    @classmethod
    def setUpClass(cls):
        rough = np.ones((7, relief.COSINES))
        cube = relief.Room((12.,)*3, *(relief.Surface((.1,)*6),)*3)
        ears = [(x, y, z) for x in (3., 9.) for y in (3., 9.) for z in (3., 9.)]
        cls.time, cls.power = relief.trace(cube, (6.,)*3, np.array([0., 1., 0.]), np.ones(181), ears,
                                           np.full(7, .1), rough, 12000, 700., np.random.default_rng(3))
        cls.volume, cls.area = 12.**3, 6*144.

    def level(self, lean=1.):
        """Steady scattered field over 16 pi (1-a)/(S a), the diffuse field of a source of p^2 r^2 = 1."""
        return lean*self.power.sum(axis=1).mean()/(16*np.pi*.9/(self.area*.1))

    def test_steady_field_is_the_diffuse_one(self):
        self.assertAlmostEqual(self.level(), 1, delta=.06)

    def test_a_patch_a_third_too_loud_is_refused(self):
        self.assertGreater(abs(self.level(4/3)-1), .06)

    def test_decay_is_eyrings(self):
        course = np.bincount((self.time.ravel()*100).astype(int), self.power.ravel())
        left = np.cumsum(course[::-1])[::-1]
        left /= left[0]
        fall = 3*(np.argmax(left < 10**-2.5)-np.argmax(left < 10**-.5))*.01
        eyring = 24*np.log(10)*self.volume/relief.SPEED/(-self.area*np.log(.9))
        self.assertAlmostEqual(fall/eyring, 1, delta=.08)


class Shop(unittest.TestCase):
    def test_mirror_and_scattered_energy_make_one(self):
        wall = SHOP.walls
        f = 1000*2**np.linspace(-.5, .5, 33)
        for cosine in (.2, .6, 1.):
            mirror = abs(wall.mirrored(2*np.pi*f, np.array([cosine]))[0])**2
            rest = np.interp(cosine, np.linspace(0, 1, relief.COSINES), wall.scattered()[3])
            self.assertAlmostEqual(mirror.mean()+rest, 1, delta=2e-3)

    def test_joints_on_piers_are_a_wall_of_four_levels(self):
        """Counted out level by level, against the product of the two scales; and one scale alone is refused."""
        f, cosine = 8000*2**np.linspace(-.5, .5, 33), .8
        pier, joint = (.3, .25), (.17, .01)
        levels = [(a*b, x+y) for a, x in ((pier[0], 0.), (1-pier[0], pier[1])) for b, y in ((joint[0], 0.), (1-joint[0], joint[1]))]
        want = sum(share*np.exp(-4j*np.pi*f*depth*cosine/relief.SPEED) for share, depth in levels)
        wall = relief.Surface(BRICK, *pier, finer=(joint,))
        got = wall.mirrored(2*np.pi*f, np.array([cosine]))[0]
        self.assertLess(abs(got-want).max(), 1e-12)
        rest = np.interp(cosine, np.linspace(0, 1, relief.COSINES), wall.scattered()[6])
        self.assertAlmostEqual((abs(want)**2).mean()+rest, 1, delta=2e-3)
        alone = relief.Surface(BRICK, *pier).mirrored(2*np.pi*f, np.array([cosine]))[0]
        self.assertGreater((abs(alone)**2).mean()-(abs(want)**2).mean(), .1)

    def test_waveform_carries_the_energy_of_the_rays(self):
        h, course = relief.scattered_paths(SHOP, PRESS, AXIS, hatch, [EAR], reach=250., rays=12000, humidity=None)
        f = np.fft.rfftfreq(h.shape[1], 1/RATE)
        power = abs(np.fft.rfft(h[0]))**2
        for b, centre in enumerate(relief.BANDS):
            got = power[(f > centre*.8) & (f < centre*1.25)].mean()
            self.assertAlmostEqual(got/course[0, b].sum(), 1, delta=.35)

    def test_scattered_sound_follows_the_source_above_the_tables(self):
        """A press muffled above 6 kHz: a tenth of the pressure at eight of the nine frequencies of the 8 kHz octave."""
        def muffled(angle, f):
            return np.where(f < 6000, 1., .1)
        plain, dull = (abs(np.fft.rfft(relief.scattered_paths(SHOP, PRESS, AXIS, beam, [EAR], reach=60., rays=3000, humidity=None)[0][0]))**2
                       for beam in (even, muffled))
        f = np.arange(len(plain))*RATE/(2*(len(plain)-1))
        self.assertLess(abs(plain-dull)[f < 3900].max(), 1e-3*plain.max())
        self.assertAlmostEqual(dull[f > 8000].sum()/plain[f > 8000].sum(), (1+8*.01)/9, delta=.02)

    def test_smooth_surfaces_scatter_nothing(self):
        flat = relief.Room(SHOP.size, *(relief.Surface(BRICK),)*3)
        h, _ = relief.scattered_paths(flat, PRESS, AXIS, hatch, [EAR], reach=60., rays=500)
        self.assertEqual(abs(h).max(), 0)

    def test_smooth_room_is_the_plain_image_solution(self):
        """A shop with one side open to the yard and a tarpaulin on another, against the images alone."""
        linings = BRICK, (.1, .2, .4, .5, .6, .6), (.9,)*6, CRATES, ROOF, BRICK
        shop = relief.Room(SHOP.size, tuple(map(relief.Surface, linings[:4])), *map(relief.Surface, linings[4:]))
        got = relief.mirrored_paths(shop, PRESS, AXIS, even, EAR, reach=60.)
        ray = np.subtract(EAR, PRESS)
        cells, sites = distant_images(SHOP.size, PRESS, ray, np.zeros(3), 60., 0)
        cells, sites = np.vstack((np.zeros((1, 3), int), cells)), np.vstack((ray, sites))
        w, air = [tabulated_wall(a, RATE, 1024) for a in linings], air_propagation(RATE, 1024, .5)
        want, wrong = (pressure_trains(cells, sites, np.zeros(len(cells), int), 1, pairs, air, RATE, relief.SPEED, radius=1e-3,
                                       range_gain=relief.DENSITY/(4*np.pi*np.linalg.norm(sites, axis=1)), tail_limit=1e9)[0]
                       for pairs in ([w[:2], w[2:4], w[4:]], [w[:2], w[3:1:-1], w[4:]]))
        n = min(len(want), len(wrong), len(got)-64)
        self.assertLess(abs(got[64:64+n]-want[:n]).max(), 2e-3*abs(want).max())
        self.assertGreater(abs(got[64:64+n]-wrong[:n]).max(), .05*abs(want).max())

    def test_each_wall_is_heard_from_its_own_side(self):
        """With one rough wall, nothing scattered comes sooner than the shortest way over that wall."""
        flat, ribbed = relief.Surface(BRICK), relief.Surface(BRICK, .5, .2)
        for side in range(4):
            shop = relief.Room(SHOP.size, tuple(ribbed if k == side else flat for k in range(4)), flat, flat)
            h, _ = relief.scattered_paths(shop, PRESS, AXIS, even, [EAR], reach=40., rays=20000, humidity=None)
            image = np.array(PRESS)
            a = side//2
            image[a] = 2*SHOP.size[a]*(side % 2)-image[a]
            way = np.linalg.norm(image-EAR)/relief.SPEED*RATE
            energy = np.cumsum(h[0]**2)
            self.assertLess(energy[int(way)-40], 2e-3*energy[-1])
            self.assertGreater(energy[int(way*1.25)], .02*energy[-1])

    def test_what_the_plinth_changes_comes_by_its_image(self):
        soft = relief.Room(SHOP.size, SHOP.walls, SHOP.floor, SHOP.ceiling, SHOP.deck, (.9,)*6)
        a, b = (relief.mirrored_paths(r, PRESS, AXIS, even, (3.5, 3.6, 1.2), reach=60.) for r in (SHOP, soft))
        first = np.argmax(abs(a-b) > .5*abs(a-b).max())
        image = np.linalg.norm(np.subtract((3.5, 3.6, -1.2), PRESS))/relief.SPEED*RATE+64
        self.assertAlmostEqual(first, image, delta=3)

    def test_same_seed_same_room(self):
        a, b = (relief.response(SHOP, PRESS, AXIS, hatch, [EAR], reach=80., rays=2000) for _ in range(2))
        self.assertEqual(abs(a-b).max(), 0)


class Kept(unittest.TestCase):
    """The press's scattered sound, sorted by the direction in which it left, before anything is known of the press's beam."""
    def trains(self, room, grid, **options):
        units, into = grid
        part = np.array([s.scattered() for s in room.surfaces()])
        found = [t for _, _, t in relief.scattered_trains(room, PRESS, [EAR], part, into, len(units), humidity=None, **options)]
        return units, np.concatenate(found)*relief.DENSITY/(4*np.pi)

    def test_all_directions_together_are_an_even_source(self):
        options = dict(reach=60., rays=1500)
        want = relief.scattered_paths(SHOP, PRESS, AXIS, even, [EAR], humidity=None, **options)[0][0]
        for grid in (direction_patches(.2), direction_net(.2)):
            _, trains = self.trains(SHOP, grid, **options)
            self.assertLess(abs(trains.sum(axis=0)-want).max(), 1e-5*abs(want).max())

    def test_a_beam_put_in_afterwards_is_that_beam(self):
        """One ribbed wall, a press heard only within 60 degrees of its axis, turned to the ribs and away from them."""
        soft, ribbed = relief.Surface((.5,)*6), relief.Surface(BRICK, .5, .2)
        shop = relief.Room(SHOP.size, (soft, soft, ribbed, soft), soft, soft)
        options = dict(reach=40., rays=6000)
        units, trains = self.trains(shop, direction_patches(.1), **options)
        level = []
        for axis in ((0., -1., 0.), (0., 1., 0.)):
            got = trains[units @ axis > .5].sum(axis=0)
            want = relief.scattered_paths(shop, PRESS, axis, lambda a, f: np.full_like(f, float(a < np.pi/3)), [EAR], humidity=None, **options)[0]
            level.append((got**2).sum())
            self.assertAlmostEqual(level[-1]/(want**2).sum(), 1, delta=.1)
        self.assertGreater(level[0], 8*level[1])        # a beam put on the wrong way round would be seen


if __name__ == "__main__":
    unittest.main()
