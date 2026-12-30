"""The recital hall as the piano's listener positions use it."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import steinway_room as room
from occupied_room import FINISHES
from room_boundary import air_propagation, patched_floor_paths, receiver_images
from steinway_keybed import Keybed


class HallMemory(unittest.TestCase):
    def test_every_long_grazing_path_fits_the_wall_memory(self):
        # Many bounces along the hall, nearly parallel to the floor, ring
        # longest. `image_paths` refuses a path above 1e-7 at the end.
        hall = room.ROOMS["hall"]
        walls, floor, _ = hall.surfaces(room.HZ)
        gas = air_propagation(room.HZ, hall.memory, room.HUMIDITY)
        origin = np.asarray(hall.origin)
        for source in (np.asarray(room.CENTRE), Keybed.prepare(1.2, 343.).surface.centre):
            for name in ("rim", "bench", "row", "main"):
                for mic in room.MICS[name]:
                    cells, points = receiver_images(hall.size, origin, origin+np.asarray(mic), 10)
                    long = (abs(cells[:, 0]) >= 7) & (abs(cells[:, 1]) <= 1) & (abs(cells[:, 2]) <= 1)
                    self.assertGreater(long.sum(), 20)
                    path = patched_floor_paths(cells[long], origin+source, points[long]-source,
                                               hall.size, walls, gas, *floor)
                    self.assertLess(abs(path[:, -16:]).max(), 5e-8, (name, mic))

    def test_the_occupied_hall_decays_as_measured(self):
        # Wulfrank 2006, fig. 10, after refurbishment, 85 % occupied, 125 Hz
        # to 4 kHz. Air: Hall, table 15.1, 20 C and 50 % humidity, 4mV.
        published = np.array([1.55, 1.58, 1.55, 1.48, 1.35, 1.23])
        air = np.array([0, 0, 0, .003, .010, .024])
        hall = room.ROOMS["hall"]
        x, y, z = hall.size
        area, volume = 2*(x*y+y*z+z*x), x*y*z

        def eyring(mean):
            return .161*volume/(-area*np.log(1-mean)+air*volume)
        self.assertLess(abs(eyring(hall.absorption())/published-1).max(), .13)
        # The same walls on laths swallow the bass.
        bare = 2*(x+y)*(z-hall.panelling)/area
        lath = hall.absorption()+bare*(np.array(FINISHES["plaster"])-FINISHES["masonry"])
        self.assertGreater(abs(eyring(lath)/published-1).max(), .25)

    def test_what_the_walls_scatter_decays_as_the_occupied_hall(self):
        # The share of .3 was fitted to these figures of Wulfrank's; walls
        # that scatter a third as much keep the sound far longer.
        published = np.array([1.55, 1.48, 1.35, 1.23])

        def decay(share):
            hall = replace(room.ROOMS["hall"], scatter=share)
            source, seat = (np.add(hall.origin, p) for p in (room.CENTRE, room.MICS["row"][0]))
            (_, _, h), = hall.aside(source, [seat], lambda way: np.zeros(len(way), int), 1, speed=344., humidity=.65, rays=8000)
            f, spectrum, seconds = np.fft.rfftfreq(h.shape[1], 1/room.HZ), np.fft.rfft(h[0]), []
            for band in (500, 1000, 2000, 4000):
                part = np.fft.irfft(spectrum*((f > band/2**.5) & (f < band*2**.5)), h.shape[1])
                left = 10*np.log10(np.cumsum(part[::-1]**2)[::-1]/(part**2).sum())
                between = np.flatnonzero((left < -5) & (left > -25))
                seconds.append(-60/np.polyfit(between/room.HZ, left[between], 1)[0])
            return np.array(seconds)
        self.assertLess(abs(decay(.3)/published-1).max(), .12)
        self.assertGreater(abs(decay(.1)/published-1).max(), .25)


class OpenCase(unittest.TestCase):
    def test_deep_bass_goes_round_the_edges_and_the_treble_keeps_its_wall(self):
        # Under the first resonance of its air the case is a short tube with
        # a stiff piston: the two faces push against each other. In an
        # endless wall they cannot.
        x, y = (np.ravel(v) for v in np.meshgrid(*((np.arange(24)+.5)/24*n for n in (1.36, 2.04)), indexing="ij"))
        rows = np.column_stack((x, y, 0*x, np.full(len(x), 1.36*2.04/24**2), 0*x+1))
        gas = dict(temperatureK=293.15, pressurePa=101325, densityKgM3=1.2, soundSpeedMS=343.)
        take = SimpleNamespace(model=dict(acousticGas=gas), surface=rows)
        with patch.object(room, "CASE", [(.17, np.arange(20., 921, 20), (650., 850.))]):
            wall, case = (room.pair(take, "row", "studio", 2, case=c)[0] for c in (False, True))
        length = 1 << 17
        f = np.arange(length//2+1)*room.HZ/length
        wall, case = (np.fft.rfft(k[:, 0].astype(float), length) for k in (wall, case))

        def level(lo, hi):
            m = (f >= lo) & (f < hi)
            return 10*np.log10((abs(case[m])**2).sum()/(abs(wall[m])**2).sum())
        self.assertLess(level(20, 50), -6)
        self.assertGreater(level(80, 120), 3)
        self.assertLess(abs(case-wall)[f > 900].max(), 1e-6*abs(wall).max())


if __name__ == "__main__":
    unittest.main()
