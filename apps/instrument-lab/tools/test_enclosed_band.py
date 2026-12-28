"""An open source in a room against the plane wave of a shaft, a smooth function on the net and a planted crossover."""
import unittest

import numpy as np
from enclosed_band import arrivals, direction_net, enclosed_band, replace_band
from thin_wall_radiation import ThinWalls

RHO, C, HZ, WAVE = 1.2, 343., 48000, 1024


def plate(width, depth, nx, ny):
    x, y = np.meshgrid((np.arange(nx)+.5)/nx*width-width/2, (np.arange(ny)+.5)/ny*depth-depth/2)
    c = np.column_stack((x.ravel(), y.ravel(), 0*x.ravel()))
    return ThinWalls(c, np.tile([width/nx/2, 0, 0], (len(c), 1)), np.tile([0, depth/ny/2, 0], (len(c), 1)))


class OpenSource(unittest.TestCase):
    def test_a_plate_that_shakes_in_a_shaft_sends_its_force_as_a_plane_wave(self):
        # Under the first cross mode (c/2/1.3 = 132 Hz) a force F along a
        # rigid shaft of area S sends F/(2S) both ways, with opposite signs,
        # and nothing follows the front. The shaft is 400 m long with the
        # plate half way. Echoes are kept for .2 s, so the first .15 s of the
        # response under 110 Hz are complete. Images of more than 20 wall
        # hits are at least 18 m away. (Of more than 10, 9 m: the far
        # pressure is then not yet good enough, and the error 5 %.)
        size, origin, length = (1.3, .9, 400.), (.5, .4, 200.), 1 << 15
        walls = [(np.zeros(WAVE//2+1),)*2]*3
        source = plate(.4, .3, 8, 6)
        motion = np.ones((len(source.area), 1))
        grid = np.array([5., 25., 50., 75., 100., 125.])
        spots = [(.2, .1, 3.), (-.1, .2, -4.)]
        room = dict(centre=np.zeros(3), rate=HZ, c=C, length=length, top=125., size=size, origin=origin,
                    walls=walls, gas=np.zeros(WAVE//2+1), order=20, seconds=.2, jobs=4)

        def field(k, points):
            return source.response(k, points, motion, RHO)

        def signal(spectrum):
            f = np.arange(len(spectrum))*HZ/length
            soft = np.cos(np.pi/2*np.clip((f-50)/60, 0, 1))**2
            return np.fft.irfft(np.pad(spectrum*soft, (0, length//2+1-len(f))))[:int(.15*HZ)]
        ways = arrivals(spots, late=walls, step=.1, **room)
        whole = enclosed_band(field, grid, ways)
        halves = [enclosed_band(field, grid, ways, share=(i, 2)) for i in (0, 1)]
        early = enclosed_band(field, grid, arrivals(spots, **room))
        f = np.arange(len(whole[0]))*HZ/length
        force = np.interp(f, grid, [(source.difference(2*np.pi*g/C, motion[:, 0], RHO)*source.area).sum().real
                                    for g in grid])
        for i, (_, _, z) in enumerate(spots):
            np.testing.assert_allclose(halves[0][i]+halves[1][i], whole[i], atol=1e-5*abs(whole[i]).max())
            want = signal(np.sign(z)*force/(2*1.3*.9)*np.exp(-2j*np.pi*f*abs(z)/C))
            self.assertLess(abs(signal(whole[i][:, 0])-want).max(), .03*abs(want).max())
            # The sum that stops at the twentieth reflection must fail.
            self.assertGreater(abs(signal(early[i][:, 0])-want).max(), .08*abs(want).max())

    def test_late_images_over_a_plate_counted_hits_and_arrivals_by_another_way(self):
        # A pump in a store room with rough walls: only what the room does to
        # the arrivals of each direction, compared part by part.
        zero, whole = np.zeros(WAVE//2+1), (0, 6.2, 0, 4.7)
        walls = [(zero+.04, zero+.1), (zero+.06, zero+.03), (zero+.02, zero+.2)]
        nodes = len(direction_net(.3)[0])

        def late(order=1, **options):
            room = arrivals([(1.1, .7, .6)], centre=np.zeros(3), rate=HZ, c=C, length=4096, top=700., size=(6.2, 4.7, 3.1),
                            origin=(2.3, 1.9, .8), walls=walls, late=walls, gas=zero+.001, order=order, seconds=.03,
                            step=.3, jobs=1, **options)
            return room.spectra[0][-nodes:]
        plain = late()
        self.assertGreater(abs(plain).max(), .1)
        close = dict(atol=1e-5*abs(plain).max(), rtol=0)
        np.testing.assert_allclose(late(late_floor=(whole, zero+.02)), plain, **close)
        self.assertGreater(abs(late(late_floor=(whole, zero+1.))-plain).max(), .05*abs(plain).max())
        np.testing.assert_allclose(late(most=3)+late(order=3), plain, **close)
        # Walls that keep nothing in the mirror direction leave only what comes by the other way.
        way = np.random.default_rng(2).normal(size=plain.shape).astype("c8")
        np.testing.assert_allclose(late(late_floor=((-2, -1, 0, 1), zero+.02, 0.), added=[way]), way, atol=1e-5)
        with self.assertRaises(ValueError):
            late(added=[way[1:]])

    def test_the_net_interpolates_every_direction_to_second_order(self):
        v = np.random.default_rng(3).normal(size=(20000, 3))
        v = np.concatenate((v/np.linalg.norm(v, axis=1)[:, None], np.eye(3), -np.eye(3)))
        errors = []
        for step in (.1, .05, .025):
            units, between = direction_net(step)
            nodes, shares = between(v)
            np.testing.assert_allclose(shares.sum(1), 1, atol=1e-12)
            self.assertGreaterEqual(shares.min(), 0)
            # A source 1 m off the centre at 220 Hz.
            wave = np.exp(4j*(units@(.6, 0, .8)))
            errors.append(abs((wave[nodes]*shares).sum(1)-np.exp(4j*(v@(.6, 0, .8)))).max())
        self.assertLess(errors[1], .3*errors[0])
        self.assertLess(errors[2], .3*errors[1])
        self.assertLess(errors[2], .003)

    def test_the_crossover_changes_only_what_lies_under_it(self):
        length = 4096
        g = np.random.default_rng(5)
        kernel = g.normal(size=(3000, 3))*np.exp(-np.arange(3000)/300)[:, None]
        own = np.fft.rfft(kernel, length, axis=0)[:120]
        np.testing.assert_allclose(replace_band(kernel, own, length, HZ, 650., 850.), kernel, atol=1e-12)
        full = np.pad(kernel, ((0, length-3000), (0, 0)))
        after = np.fft.rfft(replace_band(full, 2*own, length, HZ, 650., 850.), axis=0)
        before, f = np.fft.rfft(full, axis=0), np.fft.rfftfreq(length, 1/HZ)
        np.testing.assert_allclose(after[f < 640], 2*before[f < 640], atol=1e-9)
        np.testing.assert_allclose(after[f > 860], before[f > 860], atol=1e-9)
        with self.assertRaises(ValueError):
            replace_band(kernel, own, length, HZ, 650., 5000.)


if __name__ == "__main__":
    unittest.main()
