"""Rooms known by plan and finishes, heard from machinery with no strings or keys."""
import unittest

import numpy as np

import occupied_room as rooms
from modal_response import AIR

RATE = 48000
# A plant room with an operators' gallery: hard walls, a timber lining and
# a pump casing on a raised deck. One breathing mode of the casing.
PLANT = rooms.Room((9.1, 6.3, 4.7), (0., 3., 1.2, 5.1), 1.1, 60., memory=1024, seconds=.42)
MASS, HZ, LOSS, AREA = 3.2, 900., 260., .011
CASING = (np.array([[2*np.pi*HZ, LOSS, 1/np.sqrt(MASS)]]), np.zeros((1, 3)),
          np.array([[AREA/np.sqrt(MASS)]]), np.zeros(1))
AT, OFFSET = (1.7, 2.9, 1.3), (1.9, .7, .4)


def eyring(room, mean):
    """Statistical decay from volume, area and air loss, 125 Hz to 4 kHz."""
    x, y, z = room.size
    area, volume = 2*(x*y+y*z+z*x), x*y*z
    air = np.array([0, 0, 0, .003, .010, .024])     # 4m, Hall, table 15.1, 20 C and 50 %
    return .161*volume/(-area*np.log(1-mean)+air*volume)


class Plant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = rooms.port_response(CASING, PLANT, AT, OFFSET, np.eye(3), order=4)

    def test_first_sound_is_the_free_field_of_the_casing(self):
        # Force on a mass and spring, volume acceleration of the skin,
        # spherical spreading. Compare until the first wall answers.
        r = np.linalg.norm(OFFSET)
        w0, g = 2*np.pi*HZ, LOSS
        wd = np.sqrt(w0*w0-g*g/4)
        t = np.arange(4096)/RATE
        velocity = np.exp(-g*t/2)*(np.cos(wd*t)-g/(2*wd)*np.sin(wd*t))/MASS
        f = np.fft.rfftfreq(4096, 1/RATE)
        s = 2j*np.pi*f
        want = AIR.density*AREA/(4*np.pi*r)*s*np.fft.rfft(velocity)/RATE*np.exp(-s*r/AIR.speed)
        floor = np.hypot(np.hypot(*OFFSET[:2]), 2*AT[2]+OFFSET[2])
        until = int((floor-.05)/AIR.speed*RATE)
        got = self.kernel[0, :until]
        # Band-limit both the same way: a pulse shorter than the direct window.
        pulse = np.hanning(65)[1:-1]
        pulse = np.diff(pulse, prepend=0., append=0.)
        exact = np.convolve(np.fft.irfft(want), pulse)[:until]
        heard = np.convolve(got, pulse)[:until]
        self.assertLess(np.linalg.norm(heard-exact), .03*np.linalg.norm(exact))
        self.assertGreater(np.linalg.norm(heard-1.1*exact), .05*np.linalg.norm(exact))

    def test_decay_follows_the_volume_and_the_finishes(self):
        # Backward integral of the kilohertz octave from 60 ms on. One place
        # in a room scatters by a tenth, so add the energy at several.
        f = np.fft.rfftfreq(1 << 17, 1/RATE)
        energy = 0.
        for place in ((1.9, .7, .4), (-1., -.6, .3), (.2, -1., -.1), (2.8, -1.4, .9),
                      (.9, 1.3, -.4), (4.1, .5, .2), (3.2, 1.8, 1.4), (5.3, -1.1, -.2)):
            kernel = rooms.port_response(CASING, PLANT, AT, place, np.eye(3), order=2)
            spectrum = np.fft.rfft(kernel[0], 1 << 17)
            spectrum[(f < 1000/2**.5) | (f > 1000*2**.5)] = 0
            energy = energy+np.fft.irfft(spectrum)[:int(.42*RATE)]**2
        left = np.cumsum(energy[::-1])[::-1]
        level = 10*np.log10(left/left[int(.06*RATE)])
        a, b = np.searchsorted(-level, [5., 20.])
        measured = 60*(b-a)/RATE/15
        # Eyring assumes a diffuse field. Between plain parallel walls the
        # paths along the longest axis meet fewer surfaces and live longer.
        ratio = measured/eyring(PLANT, PLANT.absorption())[3]
        self.assertGreater(ratio, .9)
        self.assertLess(ratio, 1.15)
        # Without the people in the gallery the same plan rings on.
        empty = rooms.Room(PLANT.size, PLANT.platform, PLANT.panelling, 0.)
        self.assertGreater(eyring(PLANT, empty.absorption())[3], 1.5*measured)

    def test_mean_absorption_by_hand(self):
        x, y, z = PLANT.size
        areas = 2*(x+y)*(z-1.1), x*y, 2*(x+y)*1.1, 3*3.9, 60.
        by_hand = sum(a*rooms.FINISHES[k][2] for a, k in
                      zip(areas, ("masonry", "plaster", "panelling", "platform", "audience")))/sum(areas)
        self.assertAlmostEqual(PLANT.absorption()[2], by_hand)


class PublishedHall(unittest.TestCase):
    def test_occupied_decay_as_measured(self):
        # Wulfrank 2006, fig. 10, after refurbishment, 85 % occupied.
        published = np.array([1.55, 1.58, 1.55, 1.48, 1.35, 1.23])
        hall = rooms.WIGMORE
        self.assertLess(abs(eyring(hall, hall.absorption())/published-1).max(), .13)
        # The same walls on laths would swallow the bass.
        x, y, z = hall.size
        bare = 2*(x+y)*(z-hall.panelling)/(2*(x*y+y*z+z*x))
        lath = hall.absorption()+bare*(np.array(rooms.FINISHES["plaster"])-rooms.FINISHES["masonry"])
        self.assertGreater(abs(eyring(hall, lath)/published-1).max(), .25)


if __name__ == "__main__":
    unittest.main()
