"""Rectangular rooms known by plan, volume and finishes, and any vibrating body heard inside one.

A room is described by what an architect publishes: its size, the finish of
each surface and the area under the seats. Nothing here is set from a
recording. The body is a set of modes with a retarded exterior field, so a
loudspeaker cabinet in a lecture room, a pump casing in a plant room and a
bowed instrument on a platform take the same route to a pressure capsule.
"""
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

import modal_response as modal
import relief_room as relief
from late_reflections import distant_images
from room_boundary import (PathTable, air_propagation, panel_coverage, patched_floor_paths, pressure_trains,
                           receiver_images, tabulated_wall)

# Diffuse absorption at 125 Hz to 4 kHz: D. E. Hall, Musical Acoustics,
# table 15.1, as printed at hyperphysics.gsu.edu/hbase/Acoustic/revmod.html
FINISHES = {
    "masonry": (.03,.03,.03,.04,.05,.07),       # brick; hard plaster on it
    "plaster": (.20,.15,.10,.05,.04,.05),       # on lath
    "panelling": (.60,.30,.10,.10,.10,.10),     # plywood on studs
    "platform": (.40,.30,.20,.20,.15,.10),      # boards over an air space
    "boards": (.15,.11,.10,.07,.06,.07),        # wooden floor on joists
    "audience": (.40,.60,.80,.90,.90,.90),      # occupied upholstered seats
    "seats": (.20,.40,.60,.70,.60,.60),         # the same with nobody on them
}


@dataclass(frozen=True)
class Room:
    """x runs from the stage wall to the audience, y across, z up, in metres."""
    size: tuple
    platform: tuple     # x0, x1, y0, y1
    panelling: float    # height
    seated: float       # floor and balcony area under the seats, m²
    seats: str = "audience"     # their finish: "seats" when the room is empty
    gallery: float = 0.     # its floor, m²: aisles above, plaster on laths below
    cove: float = 0.        # height of the lath and plaster curve from wall to ceiling
    memory: int = 10240     # samples of wall memory; the panelling rings on
    seconds: float = 2.
    scatter: float = 0.     # share of the reflected energy that every surface but the platform sends in all directions

    HITS: ClassVar = 30     # of a mirror path that scatters: by then .7^15 of its energy is left at a share of .3

    def mean_absorption(self):
        """Eyring's mean over every surface, 125 Hz to 4 kHz, and their area: hard plaster, a vault on laths."""
        x, y, z = self.size
        x0, x1, y0, y1 = self.platform
        stage = (x1-x0)*(y1-y0)
        area = {"masonry": 2*(x+y)*(z-self.panelling-self.cove),
                "plaster": x*y+2*(x+y)*self.cove+self.gallery,
                "panelling": 2*(x+y)*self.panelling, "platform": stage, self.seats: self.seated,
                "boards": max(0., x*y-stage+self.gallery-self.seated)}
        total = sum(area.values())
        return sum(np.array(FINISHES[n])*a for n, a in area.items())/total, total

    def absorption(self):
        """Loss at each hit on the six walls.

        The paths meet only the walls of the box, so each hit there takes its
        share of the gallery's loss.
        """
        x, y, z = self.size
        mean, total = self.mean_absorption()
        return 1-(1-mean)**(total/(2*(x*y+y*z+z*x)))

    def surfaces(self, rate):
        """Walls and platform of the early paths, and the walls of the late ones.

        Niches, a curved ceiling and people send late sound from each surface
        to every other. After the resolved reflections each hit therefore
        meets the mean absorption by area, the assumption of Eyring's formula.
        With `scatter` that assumption is not needed: see `aside`.
        """
        x, y, z = self.size
        wall = {n: tabulated_wall(a, rate, self.memory) for n, a in FINISHES.items()}
        x0, x1, y0, y1 = self.platform
        balcony = (self.seated-(x*y-(x1-x0)*(y1-y0)))/(y*z)
        side = panel_coverage(panel_coverage(wall["masonry"], self.cove/(z-self.panelling), wall["plaster"]),
                              self.panelling/z, wall["panelling"])
        back = panel_coverage(side, balcony, wall[self.seats])
        late = tabulated_wall(self.absorption(), rate, self.memory)
        return ([(side, back), (side, side), (wall[self.seats], wall["plaster"])],
                (self.platform, wall["platform"]), [(late, late)]*3)

    def aside(self, source, receivers, into, groups, *, speed, humidity, **options):
        """`relief_room.scattered_trains` of this room: what its surfaces send out of the mirror direction."""
        y, z = self.size[1:]
        x0, x1, y0, y1 = self.platform
        a = {n: np.array(v) for n, v in FINISHES.items()}
        curve, panels = self.cove/(z-self.panelling), self.panelling/z
        balcony = (self.seated-(self.size[0]*y-(x1-x0)*(y1-y0)))/(y*z)
        side = (1-panels)*((1-curve)*a["masonry"]+curve*a["plaster"])+panels*a["panelling"]
        back = (1-balcony)*side+balcony*a[self.seats]
        room = relief.Room(self.size, tuple(relief.Surface(tuple(v)) for v in (side, back, side, side)),
                           relief.Surface(FINISHES[self.seats]), relief.Surface(FINISHES["plaster"]),
                           self.platform, FINISHES["platform"])
        part = np.full((7, len(relief.BANDS), relief.COSINES), self.scatter)
        part[6] = 0
        return relief.scattered_trains(room, source, receivers, part, into, groups,
                                       reach=speed*self.seconds, speed=speed, humidity=humidity, **options)


# Wigmore Hall's published plan and volume (22.9 x 12.3 m, 542 seats of 5.3
# m3; Wulfrank 2006, kahle.be/articles/Wulfrank_Wigmore_Hall_2006.pdf).
# "Hard plaster" side walls and mahogany panels are Wulfrank's. Platform,
# panel height, seat area and a vault on laths are estimates. The published
# decay times (fig. 10, occupied) were not used: they check the result.
WIGMORE = Room((22.90, 12.30, 542*5.3/(22.9*12.3)), (0., 4.4, 2.6, 9.7), 1.8, 270.)


# The Great Hall of Mechanics Hall, Worcester, Massachusetts: 105 x 80 x 40
# feet with a thrust stage of 46.8 x 16.9 (mechanicshall.org/renting), plaster
# on brick (gammaelectronics.xyz/audio_jan93_MECHANICS-HALL.html) and "almost
# 1400" cushioned seats (organweb.com/specs/mech-hall.html), half a square
# metre each. The National Register nomination of 1972 describes a gallery on
# three sides, nine feet deep, and "a deep cove" above the cornice
# (npgallery.nps.gov/AssetDetail/NRIS/72000152). A cove of eight feet, and
# laths under it, the ceiling and the gallery, are estimates. The published
# decay, just over 2 s empty and 1.6 s full (mechanicshall.org/booking/recordings),
# with the low notes lasting "a bit longer", was not used: it checks the result.
FOOT = .3048
WORCESTER = Room((105*FOOT, 80*FOOT, 40*FOOT), (0., 16.9*FOOT, (40-23.4)*FOOT, (40+23.4)*FOOT), 0., 708.,
                 "seats", 9*(2*105+80-2*9)*FOOT**2, 8*FOOT, seconds=3.2)


def port_response(model, room, source, offset, frame, *, pressure=.5, order=8, humidity=.5, rays=2, rate=48000,
                  fluid=modal.AIR, split=None):
    """Signal of one first-order capsule, facing the source, per unit force at each port of a modal radiator.

    `pressure` is the part of the capsule that hears pressure, the rest hears
    its gradient: 1 is omnidirectional, 1/2 a cardioid. `offset` is the
    capsule from the source in room axes, `frame` the matrix taking room
    displacements to the radiator's own axes. The direct wave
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

    def capsule(cells, points):
        cosine = 2*modal.cardioid(cells, points, offset)-1
        return pressure+(1-pressure)*cosine

    pickup = capsule(near, delta)
    terms = []
    for i in np.flatnonzero(first):
        wall, = patched_floor_paths(near[i:i+1], source, delta[i:i+1], room.size, walls, air, *floor)
        terms.append((modal.propagation(model, delta[i] @ frame, rate=rate, fluid=fluid), wall*pickup[i]))
    resolved = near[~first], delta[~first], lambda k, d: patched_floor_paths(k, source, d, room.size, walls, air, *floor)
    table = PathTable(room.size, source, mixed, air, (0, 0, 0, 0), mixed[2][0])
    groups = []
    for cells, points, of in (resolved, (far, sites, table)):
        distance = np.linalg.norm(points, axis=1)
        groups.append((cells, points, capsule(cells, points)/distance,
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
    return modal.project_paths(model[0], terms, rate, tile=32, split=split)
