"""The recital hall as the piano's listener positions use it."""
import unittest
import numpy as np
import steinway_room as room
from room_boundary import air_propagation, patched_floor_paths, receiver_images
from steinway_keybed import Keybed


class HallMemory(unittest.TestCase):
    def test_every_long_grazing_path_fits_the_wall_memory(self):
        # Many bounces along the hall, nearly parallel to the floor, ring
        # longest. `image_paths` refuses a path above 1e-7 at the end.
        hall = room.ROOMS["hall"]
        walls, floor, _ = hall.surfaces()
        gas = air_propagation(room.HZ, hall.WAVE, .65)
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


if __name__ == "__main__":
    unittest.main()
