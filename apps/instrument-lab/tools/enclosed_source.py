"""What receivers in a room hear of a vibrating surface that stands in it.

A machine cover in a plant room, a loudspeaker on a stage and a soundboard
in a hall are one problem. At high frequencies the surface is taken as part
of an endless wall (`baffled_radiation`). At low ones both of its faces
sound and the edges matter, so there it is solved with the open walls around
it (`thin_wall_radiation`, `enclosed_band`). The room does not act back: a
wave that the floor returns under the source is heard, and does not go round
inside it again. Phases, frames and units are those of these modules.
"""
from dataclasses import dataclass

import numpy as np
from baffled_radiation import BaffledSurface
from enclosed_band import arrivals, direction_net, enclosed_band, replace_band
from late_reflections import direction_patches, late_response
from thin_wall_radiation import ThinWalls

LENGTH = 1 << 17        # samples of the transforms


@dataclass(frozen=True)
class OpenBand:
    """The surface among thin walls that stand open in air, solved at the frequencies `grid`.

    `motion` holds the surface's shapes on the first panels. The band takes
    the place of all that is under the crossover (Hz): of the endless wall
    or, where several bands are given, of the bands before it.
    """
    walls: ThinWalls
    motion: np.ndarray
    grid: np.ndarray
    crossover: tuple


@dataclass(frozen=True)
class Enclosure:
    """A shoebox as its wave memories: the arguments of `image_paths` and `late_response`."""
    size: tuple
    origin: tuple
    walls: list
    gas: np.ndarray
    floor: tuple = None
    late: list = None       # walls that images of more than `order` hits meet; none: no such images
    seconds: float = 1.
    aside: object = None    # (centre, receivers, into, groups, c, **options): what the walls scatter, or none
    hits: float = np.inf


def gather(surface: BaffledSurface, receivers, room: Enclosure, *, order, bands=(), jobs=6):
    """The share of `heard` that runs in processes of its own: the late images, and the arrivals of each band.

    A process that forks after a large matrix product can hang (macOS). With
    more than one source in a room, gather for each of them first.
    """
    rough = room.aside is not None
    floor, far, beyond = room.floor, None, {}
    if rough:
        beyond = dict(floor=floor, most=room.hits)
    if room.late is not None:
        if rough:
            units, patch = direction_patches(.1)
            trains = {}
            for i, _, some in room.aside(surface.centre, receivers, patch, len(units), surface.c):
                trains.setdefault(i, []).append(some)
            beyond["added"] = [np.concatenate(trains[i]) for i in range(len(receivers))]
        far = late_response(surface, room.size, room.origin, receivers, room.late, room.gas,
                            order=order, seconds=room.seconds, jobs=jobs, **beyond)
    paths = []
    for band in bands:
        beyond = {}
        if rough:
            units, between = direction_net(.05)
            bins, parts = int(band.grid[-1]*LENGTH/surface.rate)+1, {}
            for i, _, some in room.aside(surface.centre, receivers, between, len(units), surface.c, rate=surface.rate//2):
                parts.setdefault(i, []).append(np.fft.rfft(some, LENGTH//2, axis=1)[:, :bins].astype("c8"))
            beyond = dict(late_floor=floor, most=room.hits, added=[np.concatenate(parts[i]) for i in range(len(receivers))])
        paths.append(arrivals(receivers, centre=surface.centre, rate=surface.rate, c=surface.c, length=LENGTH, top=band.grid[-1],
                              size=room.size, origin=room.origin, walls=room.walls, floor=floor, late=room.late,
                              gas=room.gas, order=order, seconds=room.seconds, jobs=max(1, jobs-1), **beyond))
    return far, paths


def heard(surface: BaffledSurface, receivers, room: Enclosure, gathered=None, *, order, bands=(), edge_cells=(), jobs=6):
    """For each receiver (samples, shapes) of pressure per unit acceleration of each shape, and the number of rays.

    `gathered` is what `gather` returned for the same arguments.
    """
    far, paths = gathered or gather(surface, receivers, room, order=order, bands=bands, jobs=jobs)
    spectra = [enclosed_band(lambda k, points: band.walls.response(k, points, band.motion, surface.rho), band.grid, path)
               for band, path in zip(bands, paths, strict=True)]
    result = []
    for i, p in enumerate(receivers):
        kernel, rays = surface.response(p, room.size, room.origin, order, room.walls, room.gas,
                                       edge_cells=edge_cells, floor=room.floor)
        if far is not None:
            first, tail = far[i]
            whole = np.zeros((max(len(kernel), first+len(tail)), kernel.shape[1]), np.float32)
            whole[:len(kernel)] = kernel
            whole[first:first+len(tail)] += tail
            kernel = whole
        if bands:
            whole = np.zeros((LENGTH, kernel.shape[1]), np.float32)
            whole[:len(kernel)] = kernel
            kernel = whole
            for band, spectrum in zip(bands, spectra):
                kernel = replace_band(kernel, spectrum[i], LENGTH, surface.rate, *band.crossover)
        result.append((kernel, rays))
    return result
