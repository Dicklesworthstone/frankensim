"""Late wall images against a duct's plane wave, a truncated sum and the image-by-image integral."""
import unittest

import numpy as np
from scipy.signal import butter, sosfiltfilt

from baffled_radiation import BaffledSurface
from late_reflections import LEAD, direction_patches, directional_integral, distant_images, late_response
from room_boundary import receiver_images

RHO, C, HZ, WAVE = 1.2, 343., 48000, 1024


def plate(width, depth, n=6):
    """A rigid plate moving along its normal, and the same plate rocking about one edge direction."""
    x, y = np.meshgrid((np.arange(n)+.5)/n*width-width/2, (np.arange(n)+.5)/n*depth-depth/2)
    x, y = x.ravel(), y.ravel()
    table = np.column_stack((x, y, 0*x, np.full(len(x), width*depth/n**2), np.ones(len(x)), x/width))
    return BaffledSurface(table, RHO, C, HZ, centre=(0., 0., 0.))


def rigid():
    zero, still = np.zeros(WAVE//2+1), np.zeros(WAVE//2+1)
    return [(zero, zero)]*3, still


class LateReflections(unittest.TestCase):
    def test_plate_at_the_end_of_a_ventilation_shaft_sends_a_plane_wave(self):
        # Below the first cross mode (c/2/1.3 = 132 Hz) a plate of area s in
        # the end wall of a rigid shaft of area S makes p = rho c (s/S) v, at
        # any distance and for as long as it moves. One sample of unit
        # acceleration is a velocity step of 1/HZ, so the response is that
        # constant. The shaft is 400 m long with the plate half way: no end is
        # heard for 1.1 s.
        size, origin, mic = (1.3, .9, 400.), (.5, .4, 200.), np.array((.2, .1, 3.))
        s = plate(.4, .3)
        walls, gas = rigid()
        early, _ = s.response(mic, size, origin, 10, walls, gas)
        (first, late), = late_response(s, size, origin, [mic], walls, gas, order=10, seconds=.45, jobs=4)
        whole = np.zeros((first+len(late), 2))
        early = early[:len(whole)]        # what follows are echoes from the far ends
        whole[:len(early)] += early
        cut = whole[:, 0].copy()
        whole[first:] += late
        low = butter(4, 60, fs=HZ, output="sos")
        want = RHO*C*.4*.3/(1.3*.9)/HZ
        window = slice(int(.06*HZ), int(.40*HZ))
        got = sosfiltfilt(low, whole[:, 0])[window]/want
        self.assertLess(abs(got-1).max(), .002)
        # The sum that stops at the tenth reflection must fail the same check.
        self.assertGreater(abs(sosfiltfilt(low, cut)[window]/want-1).max(), .9)

    def test_grouped_images_converge_to_the_image_by_image_integral(self):
        size, origin, mic = (6.2, 4.7, 3.1), (2.3, 1.9, .8), np.array((1.1, .7, .6))
        s = plate(1.1, .6, 8)
        zero = np.zeros(WAVE//2+1)
        walls, gas = [(zero+.04, zero+.1), (zero+.06, zero+.03), (zero+.02, zero+.2)], zero+.001
        near, _ = s.response(mic, size, origin, 5, walls, gas)
        more, _ = s.response(mic, size, origin, 7, walls, gas)
        exact = more.copy()
        exact[:len(near)] -= near
        _, sites = receiver_images(size, origin, np.asarray(origin)+mic, 7)
        reach = np.linalg.norm(sites, axis=1).max()+1e-6
        f = np.fft.rfftfreq(1 << 15, 1/HZ)
        errors = []
        for step in (.2, .1, .05):
            (first, late), = late_response(s, size, origin, [mic], walls, gas, order=5, seconds=reach/C, step=step, jobs=4)
            # Remove what the exact sum does not contain: images of more than seven hits inside the same radius.
            (skip, extra), = late_response(s, size, origin, [mic], walls, gas, order=7, seconds=reach/C, step=step, jobs=4)
            got = np.zeros((1 << 15, 2))
            got[first:first+len(late)] += late
            got[skip:skip+len(extra)] -= extra
            a, b = np.fft.rfft(exact, 1 << 15, axis=0), np.fft.rfft(got, axis=0)
            m = (f > 60) & (f < 700)
            errors.append(np.linalg.norm((a-b)[m])/np.linalg.norm(a[m]))
            self.assertLess(abs(10*np.log10((abs(b[m])**2).sum()/(abs(a[m])**2).sum())), .4)
        self.assertLess(errors[1], .75*errors[0])
        self.assertLess(errors[2], .75*errors[1])
        self.assertLess(errors[2], .1)

    def test_smooth_plate_counted_hits_and_arrivals_by_another_way(self):
        # A loudspeaker panel in a warehouse with rough walls. Everything is
        # compared with sums over the images themselves, path by path.
        size, origin, mic = (6.2, 4.7, 3.1), (2.3, 1.9, .8), np.array((1.1, .7, .6))
        s = plate(.5, .3, 3)
        zero = np.zeros(WAVE//2+1)
        walls, gas = [(zero+.04, zero+.1), (zero+.06, zero+.03), (zero+.02, zero+.2)], zero+.001
        plain = dict(order=1, seconds=.03, step=.4)
        a, = late_response(s, size, origin, [mic], walls, gas, **plain)
        # However many processes share the images, the sum is the same, bit for bit.
        shared, = late_response(s, size, origin, [mic], walls, gas, jobs=3, **plain)
        self.assertEqual(shared[0], a[0])
        np.testing.assert_array_equal(shared[1], a[1])

        def same(x, y, tolerance=1e-6):
            n = max(x[0]+len(x[1]), y[0]+len(y[1]))
            u, v = (np.pad(h, ((first, n-first-len(h)), (0, 0))) for first, h in (x, y))
            return abs(u-v).max() <= tolerance*abs(v).max()
        # A plate of the floor's own admittance changes nothing; one that swallows sound does.
        whole = (0, 6.2, 0, 4.7)
        self.assertTrue(same(late_response(s, size, origin, [mic], walls, gas, floor=(whole, zero+.02), **plain)[0], a))
        self.assertFalse(same(late_response(s, size, origin, [mic], walls, gas, floor=(whole, zero+1.), **plain)[0], a, .05))
        # Hits 2 and 3 are all hits above 1 less all above 3.
        some, = late_response(s, size, origin, [mic], walls, gas, most=3, **plain)
        rest, = late_response(s, size, origin, [mic], walls, gas, **{**plain, "order": 3})
        both = np.zeros((rest[0]+len(rest[1])+some[0]+len(some[1]), 2))
        for first, h in (some, rest):
            both[first:first+len(h)] += h
        self.assertTrue(same((0, both), a, 1e-5))
        # Rough walls that keep nothing leave only what comes by the other
        # way: here one arrival in one direction, 700 samples after the motion.
        units, _ = direction_patches(.4)
        way = np.zeros((len(units), 900), "f4")
        way[7, 700] = .25
        (first, got), = late_response(s, size, origin, [mic], walls, gas, floor=((-2, -1, 0, 1), zero+.02, 0.), added=[way], **plain)
        self.assertGreaterEqual(first, 0)       # a caller adds it to its own samples from there on
        want = .25*directional_integral(s, units[7])
        at = 700-LEAD-first
        np.testing.assert_allclose(got[at:at+len(want)], want, atol=1e-6*abs(want).max())
        got[at:at+len(want)] = 0
        self.assertLess(abs(got).max(), 1e-6*abs(want).max())
        with self.assertRaises(ValueError):
            late_response(s, size, origin, [mic], walls, gas, added=[way[1:]], **plain)

    def test_images_agree_with_the_shared_lattice_and_patches_cover_the_sphere(self):
        size, origin, mic = (3., 4., 5.), (1., 2., 1.5), np.array((.3, -.4, .2))
        cells, sites = distant_images(size, origin, mic, np.zeros(3), 200., 2)
        a = {tuple(k): p for k, p in zip(cells, sites)}
        for k, p in zip(*receiver_images(size, origin, np.asarray(origin)+mic, 4)):
            if abs(k).sum() > 2:
                np.testing.assert_allclose(a[tuple(k)], p, atol=1e-12)
            else:
                self.assertNotIn(tuple(k), a)
        units, patch = direction_patches(.1)
        np.testing.assert_array_equal(patch(units), np.arange(len(units)))
        v = np.random.default_rng(3).normal(size=(20000, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        seen = units[patch(v)]
        self.assertGreater((seen*v).sum(1).min(), np.cos(.1))
        self.assertTrue(np.all(np.sign(seen[:, 2]) == np.sign(v[:, 2])))
        with self.assertRaises(ValueError):
            distant_images(size, origin, np.array((9., 0., 0.)), np.zeros(3), 10., 2)


if __name__ == "__main__":
    unittest.main()
