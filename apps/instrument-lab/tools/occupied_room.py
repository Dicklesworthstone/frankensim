"""Rectangular rooms known by plan, volume and finishes, and any vibrating body heard inside one.

A room is described by what an architect publishes: its size, the finish of
each surface and the area under seated people. Nothing here is set from a
recording. The body is a set of modes with a retarded exterior field, so a
loudspeaker cabinet in a lecture room, a pump casing in a plant room and a
bowed instrument on a platform take the same route to a pressure capsule.
"""
from dataclasses import dataclass

import numpy as np

import modal_response as modal
from late_reflections import distant_images
from room_boundary import (PathTable, air_propagation, panel_coverage, patched_floor_paths, pressure_trains,
                           receiver_images, tabulated_wall)

# Diffuse absorption at 125 Hz to 4 kHz: D. E. Hall, Musical Acoustics,
# table 15.1, as printed at hyperphysics.gsu.edu/hbase/Acoustic/revmod.html
FINISHES = {
    "masonry": (.03,.03,.03,.04,.05,.07),       # brick; hard plaster on it
    "plaster": (.20,.15,.10,.05,.04,.05),       # on lath
    "panelling": (.60,.30,.10,.10,.10,.10),     # plywood on studs
    "platform": (.40,.30,.20,.20,.15,.10),      # wooden floor
    "audience": (.40,.60,.80,.90,.90,.90),      # occupied upholstered seats
}


@dataclass(frozen=True)
class Room:
    """x runs from the stage wall to the audience, y across, z up, in metres."""
    size: tuple
    platform: tuple     # x0, x1, y0, y1
    panelling: float    # height
    seated: float       # floor and balcony area under the audience, m²
    memory: int = 10240     # samples of wall memory; the panelling rings on
    seconds: float = 2.

    def absorption(self):
        """Mean absorption by area, 125 Hz to 4 kHz: hard plaster walls, a vault on laths."""
        x, y, z = self.size
        x0, x1, y0, y1 = self.platform
        area = {"masonry": 2*(x+y)*(z-self.panelling), "plaster": x*y, "panelling": 2*(x+y)*self.panelling,
                "platform": (x1-x0)*(y1-y0), "audience": self.seated}
        return sum(np.array(FINISHES[n])*a for n, a in area.items())/sum(area.values())

    def surfaces(self, rate):
        """Walls and platform of the early paths, and the walls of the late ones.

        Niches, a curved ceiling and people send late sound from each surface
        to every other. After the resolved reflections each hit therefore
        meets the mean absorption by area, the assumption of Eyring's formula.
        """
        x, y, z = self.size
        wall = {n: tabulated_wall(a, rate, self.memory) for n, a in FINISHES.items()}
        x0, x1, y0, y1 = self.platform
        balcony = (self.seated-(x*y-(x1-x0)*(y1-y0)))/(y*z)
        side = panel_coverage(wall["masonry"], self.panelling/z, wall["panelling"])
        back = panel_coverage(side, balcony, wall["audience"])
        late = tabulated_wall(self.absorption(), rate, self.memory)
        return ([(side, back), (side, side), (wall["audience"], wall["plaster"])],
                (self.platform, wall["platform"]), [(late, late)]*3)


# Wigmore Hall's published plan and volume (22.9 x 12.3 m, 542 seats of 5.3
# m3; Wulfrank 2006, kahle.be/articles/Wulfrank_Wigmore_Hall_2006.pdf).
# "Hard plaster" side walls and mahogany panels are Wulfrank's. Platform,
# panel height, seat area and a vault on laths are estimates. The published
# decay times (fig. 10, occupied) were not used: they check the result.
WIGMORE = Room((22.90, 12.30, 542*5.3/(22.9*12.3)), (0., 4.4, 2.6, 9.7), 1.8, 270.)


def port_response(model, room, source, offset, frame, *, order=8, humidity=.5, rays=2, rate=48000, fluid=modal.AIR):
    """Pressure at one cardioid, facing the source, per unit force at each port of a modal radiator.

    `offset` is the capsule from the source in room axes, `frame` the matrix
    taking room displacements to the radiator's own axes. The direct wave
    and the first reflections leave the actual surface toward the capsule.
    Later ones share the exterior field of the nearest of a set of rays and
    keep their own flight time, spreading, walls and air loss.
    """
    walls, floor, mixed = room.surfaces(rate)
    air = air_propagation(rate, room.memory, humidity)
    source, offset = np.asarray(source, float), np.asarray(offset, float)
    rays = modal.cube_directions(rays)
    near, delta = receiver_images(room.size, source, source+offset, order)
    far, sites = distant_images(room.size, source, offset, np.zeros(3), room.seconds*fluid.speed, order)
    keep = int((room.seconds+.05)*rate)
    first = abs(near).sum(axis=1) <= 1
    pickup = modal.cardioid(near, delta, offset)
    terms = []
    for i in np.flatnonzero(first):
        wall, = patched_floor_paths(near[i:i+1], source, delta[i:i+1], room.size, walls, air, *floor)
        terms.append((modal.propagation(model, delta[i] @ frame, rate=rate, fluid=fluid), wall*pickup[i]))
    resolved = near[~first], delta[~first], lambda k, d: patched_floor_paths(k, source, d, room.size, walls, air, *floor)
    table = PathTable(room.size, source, mixed, air, (0, 0, 0, 0), mixed[2][0])
    groups = []
    for cells, points, of in (resolved, (far, sites, table)):
        distance = np.linalg.norm(points, axis=1)
        groups.append((cells, points, modal.cardioid(cells, points, offset)/distance,
                       np.argmax((points @ frame) @ rays.T, axis=1), of))
    for j, ray in enumerate(rays):
        train = np.zeros(keep)
        for cells, points, gain, nearest, of in groups:
            ids = np.flatnonzero(nearest == j)
            if len(ids):
                part, = pressure_trains(cells[ids], points[ids], np.zeros(len(ids), int), 1, walls, air, rate,
                                        fluid.speed, range_gain=gain[ids], paths_of=of, tail_limit=1e-4)
                train[:min(keep, len(part))] += part[:keep]
        if train.any():
            terms.append((modal.propagation(model, ray, far=True, rate=rate, fluid=fluid), train))
    return modal.project_paths(model[0], terms, rate, tile=32)
