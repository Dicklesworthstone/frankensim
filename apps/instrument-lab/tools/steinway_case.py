"""The open case of the concert grand as thin hard walls, with its soundboard as the wall that moves.

A description only: the sound comes from `thin_wall_radiation.ThinWalls`.
Frame of steinway_room.py: +x from the bass hinge to the treble curve, +y
from the pianist to the tail, +z up, the soundboard at z = 0. The numbers are
those of the case that the page draws (steinwayCabinet.ts and
steinwayHarp.ts, whose frame has y up and the keys towards +z).

The board's outline follows a square grid, so the rim is stepped, and every
part is a sheet at the middle of its thickness. Left out: music desk, iron
plate, strings, action, under-braces and legs.
"""
import numpy as np
from steinway_room import HINGE, OPENING, PROFILE
from thin_wall_radiation import ThinWalls

RIM = -.188, .131           # lower and upper edge of the rim band
KEYBED = -.141              # plane of the key bed
KEYS = -.565                # its front edge, under the player's side of the keys
FALLBOARD = -.40, .12       # y, and height where it meets the cornice
CORNICE = -.275             # rear edge, level with the top of the fallboard
PINBLOCK = -.38, -.235, -.009


def case(surface, width, *, parts=("rim", "front", "lid"), dtype=np.float32, threads=1):
    """The walls, and the normal acceleration of the first panels per unit acceleration of each board shape.

    `surface` has the rows of `BaffledSurface`: x, y, z, area, shapes. A cell
    of the grid belongs to the board when more than half of it is covered.
    Every cell moves the volume of air that its rows move; rows outside all
    cells go to the nearest.
    """
    if not (width > 0 and set(parts) <= {"rim", "front", "lid"}):
        raise ValueError("Expected a positive width and known parts")
    h = width
    x, y, _, area = np.asarray(surface[:, :4], float).T
    i, j = np.floor(x/h).astype(int), np.floor(y/h).astype(int)
    if min(i.min(), j.min()) < 0:
        raise ValueError("Expected the board at positive x and y")
    cover = np.zeros((i.max()+1, j.max()+1))
    np.add.at(cover, (i, j), area)
    inside = np.pad(cover > .5*h*h, 1)
    cells = np.argwhere(inside)-1
    middle = (cells+.5)*h
    index = np.full(cover.shape, -1)
    index[tuple(cells.T)] = np.arange(len(cells))
    owner = index[i, j]
    for n in np.nonzero(owner < 0)[0]:
        owner[n] = np.argmin(((middle-(x[n], y[n]))**2).sum(1))
    motion = np.zeros((len(cells), surface.shape[1]-4))
    np.add.at(motion, owner, np.asarray(surface[:, 4:], float)*area[:, None])
    motion /= h*h
    panels = []

    def sheet(corner, along, across, *, size=h):
        """A flat rectangle from one corner, cut into panels of about `size`."""
        corner, along, across = (np.asarray(v, float) for v in (corner, along, across))
        n, m = (max(1, round(np.linalg.norm(v)/size)) for v in (along, across))
        for a in range(n):
            for b in range(m):
                panels.append((corner+(a+.5)/n*along+(b+.5)/m*across, along/(2*n), across/(2*m)))

    def wall(start, along, low, high):
        """Upright, cut where the key bed meets it."""
        levels = [low]+([KEYBED] if low < KEYBED < high else [])+[high]
        for a, b in zip(levels, levels[1:]):
            sheet((*start, a), (*along, 0), (0, 0, b-a))
    for a, b in cells:
        sheet((a*h, b*h, 0), (h, 0, 0), (0, h, 0))
    columns = cells[:, 0].max()+1
    first = [min(b for a, b in cells if a == n) for n in range(columns)]
    if "rim" in parts:
        for a, b in cells:
            for da, db, start, along in ((1, 0, (a+1, b), (0, 1)), (-1, 0, (a, b), (0, 1)),
                                         (0, 1, (a, b+1), (1, 0)), (0, -1, (a, b), (1, 0))):
                if inside[a+da+1, b+db+1]:
                    continue
                start, along = np.multiply(start, h), np.multiply(along, h)
                wall(start, along, RIM[0], 0)
                # The belly rail, towards the keys, ends at the board.
                if not (0 <= a+da < columns and b+db < first[a+da]):
                    wall(start, along, 0, RIM[1])
        front = round(KEYS/h)
        for a in range(columns):
            for b in range(front, first[a]):
                sheet((a*h, b*h, KEYBED), (h, 0, 0), (0, h, 0))
        for a, edge in ((0, 0), (columns-1, columns*h)):
            for b in range(front, first[a]):
                wall((edge, b*h), (0, h), RIM[0], 0)
                wall((edge, b*h), (0, h), 0, RIM[1])
    if "front" in parts:
        span = (columns*h, 0, 0)
        sheet((0, FALLBOARD[0], KEYBED), span, (0, 0, FALLBOARD[1]-KEYBED))
        sheet((0, FALLBOARD[0], FALLBOARD[1]), span, (0, CORNICE-FALLBOARD[0], 0))
        sheet((0, PINBLOCK[0], PINBLOCK[2]), span, (0, PINBLOCK[1]-PINBLOCK[0], 0))
    if "lid" in parts:
        slope = np.array([np.cos(OPENING), 0, np.sin(OPENING)])
        n = round(PROFILE[-1, 0]/h)
        step = PROFILE[-1, 0]/n
        for a in range(n):
            hinge = HINGE+(0, a*step, 0)
            sheet(hinge, (0, step, 0), slope*np.interp((a+.5)*step, *PROFILE.T))
            # The strip between the rim and the hinge outside it.
            rim = np.array([0, a*step, RIM[1]])
            sheet(rim, (0, step, 0), HINGE+(0, a*step, 0)-rim)
    centre, half_u, half_v = (np.array(v) for v in zip(*panels))
    return ThinWalls(centre, half_u, half_v, dtype=dtype, threads=threads), motion
