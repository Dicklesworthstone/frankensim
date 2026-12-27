"""python3 test_passed_bodies.py, from this folder."""
import unittest

import numpy as np

from edge_diffraction import diffracted
from passed_bodies import past_bar, past_bodies, past_plate

C = 343.23


def rigid_sheet(path, inside, offset, before, after, rate):
    """The same case by another route: edge waves of a thin rigid polygon, summed in time (edge_diffraction.py)."""
    line = before/(before+after)
    source, ear = np.array([0, 0, -before]), np.array([offset/line, 0, after])
    straight = np.linalg.norm(ear-source)
    start, taps = diffracted(source[None], ear, path, np.array([0., 0., 1.]), C/rate)
    n = 1 << 14
    f = np.fft.rfftfreq(n, 1/rate)
    edge = np.fft.rfft(taps[0], n)*np.exp(-2j*np.pi*f*(start/rate-straight/C))*straight
    return f, edge+(0 if inside else 1)


def rigid_disc(radius, offset, before, after, rate, sides=96):
    turn = 2*np.pi*np.arange(sides+1)/sides
    path = np.column_stack((radius*np.cos(turn), radius*np.sin(turn), np.zeros(sides+1)))
    path[-1] = path[0]
    return rigid_sheet(path, offset < radius, offset, before, after, rate)


class PassedBodies(unittest.TestCase):
    def test_bright_spot_on_the_axis(self):
        # Fresnel's own case: right behind the middle of a round plate it is as loud as without it, only later.
        k = np.linspace(1, 400, 57)
        t = past_plate(k, .1, 0, 2., 3.)
        np.testing.assert_allclose(t, np.exp(-1j*k*.01/(2*1.2)), atol=1e-10)

    def test_half_of_the_wave_at_a_straight_edge(self):
        # A very wide bar whose edge lies on the line of sight leaves half the pressure at every frequency.
        k = np.linspace(20, 400, 40)
        np.testing.assert_allclose(past_bar(k, 400., 400., 2., 3.), .5, atol=2e-3)

    def test_long_waves_and_far_lines_do_not_see_the_body(self):
        self.assertLess(abs(past_plate([.5], .17, .1, 1., 1.4)-1)[0], .03)
        self.assertLess(abs(past_plate([40.], .05, 1.5, 1., 1.4)-1)[0], .03)
        self.assertLess(abs(past_bar([40.], .05, 1.5, 1., 1.4)-1)[0], .08)

    def test_plate_against_the_edge_waves_of_a_rigid_sheet(self):
        # A 0.34 m plate between a source 1.0 m behind it and a listener 1.45 m in front: in its shadow and beside it.
        for offset in (.08, .15, .33):
            f, edge = rigid_disc(.17, offset, 1., 1.45, 192000.)
            band = (f > 1500) & (f < 9000)
            here = past_plate(2*np.pi*f[band]/C, .17, offset, 1., 1.45)
            off = np.sqrt(np.mean(abs(here-edge[band])**2))
            self.assertLess(off, .12, f"offset {offset}: {off:.3f}")
            # And the check can fail: a plate of twice the size is not this one.
            wrong = np.sqrt(np.mean(abs(past_plate(2*np.pi*f[band]/C, .34, offset, 1., 1.45)-edge[band])**2))
            self.assertGreater(wrong, 2*off)

    def test_a_bar_and_the_slit_of_its_width(self):
        # Two half planes leave a slit open: what each of them stops is missing once. A bar as wide stops just that.
        k = np.linspace(5, 300, 60)
        beside = past_bar(k, 200., 200.03, 1., 2.)      # stops everything from 30 mm on
        np.testing.assert_allclose(past_bar(k, .03, 0, 1., 2.), 1-(2*beside-1), atol=6e-3)

    def test_a_path_by_the_floor_past_a_tank(self):
        # A machine 1.2 m up in a 6 x 5 x 3 m workshop, heard 0.8 m up by way of the floor. A tank stands where the
        # echo comes up again, and not where it goes down.
        k = np.linspace(5, 160, 40)
        size, source, delta = np.array([6., 5, 3]), np.array([2., 2, 1.2]), np.array([2.4, 0, -2.])
        tank = ("plate", (3.98, 2.05, .45), (0, 0, 1), .2, 0.)
        total = np.hypot(2.4, 2.)
        way = delta/total
        up = np.array([3.98, 2.05, -.45])-source              # to the tank's own image under the floor
        far = up @ way
        by_hand = past_plate(k, .2*np.sqrt(2./total), np.linalg.norm(up-far*way), far, total-far)
        np.testing.assert_allclose(past_bodies(k, source, delta, size, [tank]), by_hand, atol=1e-9)
        self.assertLess(abs(by_hand).min(), .5)               # it does stand in the way
        aside = ("plate", (2.9, 4.5, .6), (0, 0, 1), .2, 0.)
        np.testing.assert_array_equal(past_bodies(k, source, delta, size, [aside]), 1)

    def test_a_body_is_in_the_way_of_its_own_echo_only(self):
        # Straight up from the lid of a drum-shaped machine nothing is in the way; by the floor the machine itself is.
        k = np.linspace(20, 160, 40)
        size, lid, ear = np.array([6., 5, 3]), np.array([2., 2, .7]), np.array([2.1, 2, 2.])
        machine = ("plate", (2, 2, .6), (0, 0, 1), .2, .2)
        np.testing.assert_array_equal(past_bodies(k, lid, ear-lid, size, [machine], own=0), 1)
        echo = past_bodies(k, lid, ear*[1, 1, -1]-lid, size, [machine], own=0)
        self.assertLess(np.sqrt(np.mean(abs(echo)**2)), .75)
        # A post beside the path by two walls and the floor, and the same path walked the other way.
        post = ("bar", (3., 1., 0.), (3., 1., 2.8), .05)
        a, b = np.array([1., 1.2, 1.]), np.array([4.5, .9, 1.4])
        out = past_bodies(k, a, b*[1, -1, -1]-a, size, [post, machine])
        back = past_bodies(k, b, a*[1, -1, -1]-b, size, [post, machine])
        np.testing.assert_allclose(out, back, atol=1e-9)

    def test_a_short_bar_against_the_edge_waves_of_a_rigid_sheet(self):
        # A board of 0.16 x 0.36 m, the line of sight 70 mm from its lower end, from 200 Hz to 6 kHz.
        x, low, high = .08, -.07, .29
        path = np.array([[-x, low, 0], [x, low, 0], [x, high, 0], [-x, high, 0], [-x, low, 0]])
        for offset in (.03, .15):
            f, edge = rigid_sheet(path, offset < x, offset, .7, 1.3, 192000.)
            band = (f > 200) & (f < 6000)
            k = 2*np.pi*f[band]/C
            off = np.sqrt(np.mean(abs(past_bar(k, x, offset, .7, 1.3, (low, high))-edge[band])**2))
            self.assertLess(off, .12, f"offset {offset}: {off:.3f}")
            endless = np.sqrt(np.mean(abs(past_bar(k, x, offset, .7, 1.3)-edge[band])**2))
            self.assertGreater(endless, 1.5*off, f"offset {offset}: {off:.3f}, endless {endless:.3f}")
        # Long waves see only how large a body is, not its shape.
        square, disc = past_bar([.4], .1, 0, 1., 2., (-.1, .1)), past_plate([.4], .2/np.sqrt(np.pi), 0, 1., 2.)
        np.testing.assert_allclose(square, disc, atol=1e-4)

    def test_nothing_arrives_before_the_free_wave(self):
        # The highest frequencies of a 48 kHz window and a wide plate close by: too few points in the integral would
        # give sound ahead of its time, which a window shows at its end.
        f = np.fft.rfftfreq(4096, 1/48000)
        fade = np.cos(np.pi/2*np.clip((f-18000)/6000, 0, 1))**2
        for part in (past_plate(2*np.pi*f/C, .25, .4, .4, 1.1), past_bar(2*np.pi*f/C, .15, .3, .3, 1.1, (-.1, .4))):
            train = np.fft.irfft((part-1)*fade, 4096)
            self.assertLess(abs(train[-2048:-32]).max(), 2e-4)
            self.assertGreater(abs(train[:200]).max(), .02)

    def test_refuses_what_it_does_not_know(self):
        for bad in ((.1, 0, 0, 1), (.1, 0, 1, -1), (0, 0, 1, 1), (.1, -1, 1, 1)):
            with self.assertRaises(ValueError):
                past_plate([1.], *bad)


if __name__ == "__main__":
    unittest.main()
