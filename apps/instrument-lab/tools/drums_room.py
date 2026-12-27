"""One small source on the floor of a rectangular room, heard wherever a listener stands.

A piece is solved in free air at three kinds of points: the listener's, their mirror images under the
floor, and a ring of distant points all around the piece. No recording and no finished sound enters the
room: every wall image receives the pressure the piece sent in that image's own direction.

- A drum is solved as if each of its ends sat in an infinite wall. free_body.py turns that into the pressure of one
  body in free space at all these points. A cymbal has no such ends and is taken as solved.
- The straight path is that pressure itself.
- The floor's echo is the pressure solved at the mirror point, times the reflection of the rug or the
  planks where the ray lands.
- Every other image, up to the time the room has fallen by 60 dB, takes the nearest of the distant
  points, its own flight time, spreading, air loss and the reflections it met.

- The straight path and the echoes of the first 60 ms pass the other pieces, the piece's own body on its way back
  up from the floor, and the seated player. What each leaves of the wave is passed_bodies.py's. Later echoes come
  from all sides after many reflections; rigid bodies turn that sound round and do not take it away.

Walls react locally and reflect like mirrors: no scattering by them, and what a body throws back is not followed.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft

from free_body import TwoEnds
from passed_bodies import past_bodies
from room_boundary import (PathTable, air_propagation, panel_coverage, patched_floor_paths, pressure_trains,
                           receive_pressure, receiver_images, tabulated_wall)

HERE = Path(__file__).resolve().parents[3]
STAGE = HERE/"data/instruments/descriptions/drums/stage/places.tsv"
TABLE = HERE/"data/acoustics/diffuse-absorption.tsv"
RATE = 48000
C = 343.23          # the solver's air at 20 °C [m/s]
HUMIDITY = .45      # choice
WAVE = 4096
TAIL = 2e-4         # what may be left of a path at the end of that window, before spreading: -130 dB re the direct sound
RAYS = 32
STEPS = 1200        # whole samples between the reference distance of 1 m and the distant points
FAR = 1+STEPS*C/RATE
FLOOR = (0, 0, -1)  # the image cell of one floor contact
EARLY = .060*C      # how much longer than the straight path an echo may be and still be followed past the bodies [m]

# Slats of 52 mm every 105 mm in two bays of three, 2.75 m of the 3.5 m high.
SLATS = .052/.105*2/3*2.75/3.5
FELT, WOOD = "draperies, medium velour", "plywood sheet on studs"
PLASTER, TILE = "plaster on lath", "acoustic tile, suspended"
# What lies behind the slats on the walls at -x, +x, behind the set (-z) and behind the player (+z), and the
# ceiling. Rooms declared before any was heard: the same drawn studio, lined more or less, under a hard ceiling or
# under a hung one.
ROOMS = {
    "felt": ((FELT, FELT, FELT, FELT), PLASTER),
    "half": ((FELT, WOOD, FELT, WOOD), PLASTER),
    "wood": ((WOOD, WOOD, WOOD, WOOD), PLASTER),
    "felt-hung": ((FELT, FELT, FELT, FELT), TILE),
    "half-hung": ((FELT, WOOD, FELT, WOOD), TILE),
}


def cavity(p):
    """Room coordinates (x right, y up, z towards the player) in the image lattice's: floor first, height last."""
    middle, size = box()
    return np.array([p[0]-middle[0]+size[0]/2, p[2]-middle[2]+size[2]/2, p[1]])


@lru_cache
def box():
    rows = {c[0]: c[1:] for c in (line.split("\t") for line in STAGE.read_text().splitlines()) if c[0] in ("room", "rug")}
    point = lambda cell: np.array([float(v) for v in cell.split(",")])
    return point(rows["room"][0]), point(rows["room"][1])


def rug():
    row = next(c for c in (line.split("\t") for line in STAGE.read_text().splitlines()) if c[0] == "rug")
    at, size = (np.array([float(v) for v in cell.split(",")]) for cell in row[1:3])
    low, high = cavity(at-size/2), cavity(at+size/2)
    return low[0], high[0], low[1], high[1]


@lru_cache
def finish(name):
    row = next(c for c in (line.split("\t") for line in TABLE.read_text().splitlines()) if c[0] == name)
    return tabulated_wall(tuple(map(float, row[1:7])), RATE, WAVE)


def absorption(name):
    return next(np.array(c[1:7], float) for c in (line.split("\t") for line in TABLE.read_text().splitlines()) if c[0] == name)


def rays():
    """Directions of the distant points in the room, nearly even over the sphere (a golden spiral)."""
    k = np.arange(RAYS)+.5
    up, turn = 1-2*k/RAYS, np.pi*(1+5**.5)*k
    across = np.sqrt(1-up*up)
    return np.column_stack((across*np.cos(turn), up, across*np.sin(turn)))


def points(at, ears):
    """Where a piece at `at` must be solved: the ears, their images under the floor, the distant points."""
    at, ears = np.asarray(at, float), np.asarray(ears, float)
    return np.vstack((ears, ears*[1, -1, 1], at+FAR*rays()))


def reverberation(room):
    """Eyring's reverberation time by octave [s], from the areas and the table alone."""
    (x, y, z), (walls, ceiling) = box()[1], ROOMS[room]
    x0, x1, y0, y1 = rug()
    carpet = (x1-x0)*(y1-y0)
    lost = carpet*absorption("heavy carpet on concrete")+(x*z-carpet)*absorption("wooden platform floor")+x*z*absorption(ceiling)
    for behind, area in zip(walls, (z*y, z*y, x*y, x*y)):
        lost = lost+area*((1-SLATS)*absorption(behind)+SLATS*absorption(WOOD))
    whole = 2*(x*y+y*z+z*x)
    return 24*np.log(10)/C*x*y*z/(-whole*np.log(1-lost/whole))

LEAD = 32           # samples that everything runs late while bodies are in the way, taken off again at the end: an edge's
#                     wave that arrives between two samples begins some samples ahead of its time


@lru_cache
def limbs(who):
    """The player's trunk, head and legs as bars and one ball, in room coordinates: rows `limb` of the stage's table."""
    point = lambda cell: tuple(float(v) for v in cell.split(","))
    rows = [c for c in (line.split("\t") for line in STAGE.read_text().splitlines()) if c[0] == "limb" and c[1] == who]
    return tuple(("bar", point(c[3]), point(c[4]), float(c[5])) for c in rows)


def past(source, delta, size, bodies, own):
    """`past_bodies` on the window's frequencies. From 18 kHz, above what is heard, to the top of the band the bodies'
    effect fades out: an edge's wave that arrives between two samples would otherwise ring through the whole window."""
    f = np.fft.rfftfreq(WAVE, 1/RATE)
    fade = np.cos(np.pi/2*np.clip((f-18000)/(RATE/2-18000), 0, 1))**2
    return 1+(past_bodies(2*np.pi*f/C, source, delta, size, bodies, own)-1)*fade


@lru_cache(maxsize=256)
def network(room, at, ear, bodies=(), own=None):
    """The floor echo's own filter for one ear and, in a room, the impulse response from each distant point's direction."""
    size = box()[1][[0, 2, 1]]
    walls, ceiling = ROOMS[room or "felt"]   # the one echo of open air meets the floor alone
    left, right, back, front = (panel_coverage(finish(w), SLATS, finish(WOOD)) for w in walls)
    surfaces = [(left, right), (back, front), (finish("wooden platform floor"), finish(ceiling))]
    air = air_propagation(RATE, WAVE, HUMIDITY)
    source, place = cavity(at), cavity(ear)
    carpet = finish("heavy carpet on concrete")
    late = PathTable(size, source, surfaces, air, rug(), carpet)

    straight = np.linalg.norm(place-source)

    def behind(paths):
        """The same paths, less what the bodies take out of the early ones."""
        def left(cells, delta):
            trains = paths(cells, delta)
            for i in np.flatnonzero(np.linalg.norm(delta, axis=1) < straight+EARLY) if bodies else ():
                part = past(source, delta[i], size, bodies, own)
                trains[i] = np.fft.irfft(np.fft.rfft(trains[i])*part, WAVE)
            return np.roll(trains, LEAD, axis=1) if bodies else trains
        return left

    def exact(cells, delta):
        return patched_floor_paths(cells, source, delta, size, surfaces, air, rug(), carpet)
    reach = C*reverberation(room).max() if room else 0
    cells, delta = receiver_images(size, source, place, max(1, int(np.ceil(reach/size.min()))), direct=False)
    first = np.all(cells == FLOOR, axis=1)
    echo = pressure_trains(cells[first], delta[first], np.zeros(1, int), 1, surfaces, air, RATE, C,
                           radius=None, tail_limit=TAIL, paths_of=behind(exact))
    if room is None:
        return echo, None
    near = ~first & (np.linalg.norm(delta, axis=1) < reach)
    out = rays()[:, [0, 2, 1]]
    ray = np.argmax(delta[near]/np.linalg.norm(delta[near], axis=1)[:, None] @ out.T, axis=1)
    images = pressure_trains(cells[near], delta[near], ray, RAYS, surfaces, air, RATE, C, tail_limit=TAIL,
                             interleaved=True, paths_of=behind(late))
    return echo, images


def in_lattice(bodies):
    """Bodies on the stage, (`plate`, middle, axis, radius, depth) or (`bar`, one end, other end, radius), in the
    lattice's order of axes and as something that can be remembered."""
    turn = lambda v: (float(v[0]), float(v[2]), float(v[1]))
    put = lambda p: tuple(float(v) for v in cavity(p))
    return tuple(("plate", put(b[1]), turn(b[2]), float(b[3]), float(b[4])) if b[0] == "plate" else
                 ("bar", put(b[1]), put(b[2]), float(b[3])) for b in bodies)


def observe(solved, at, ears, rooms, body=None, bodies=(), own=None):
    """Pressure at every ear [Pa] from the pressures solved at `points(at, ears)`. A room of None is open air.
    `body` is the radius, the depth and the first end's outward normal of a drum. `bodies` stand on the stage;
    `own` is the number of the one that sounds."""
    count = len(ears)
    if solved.shape[1] != 2*count+RAYS:
        raise ValueError("the piece was solved at other points")
    lead = LEAD if bodies else 0
    solved = np.concatenate([solved, np.zeros((lead, solved.shape[1]), solved.dtype)])
    # One point at a time: a minute of a piece at every point is a gigabyte.
    where = points(at, ears)-np.asarray(at, float)
    change = TwoEnds(*body, C).correction(solved[:, 2*count:], RATE, rays(), FAR) if body else lambda place: 0
    point = lambda k: np.array(solved[:, k], float)+change(where[k])
    heard = np.zeros((len(solved), count), np.float32)
    bodies = in_lattice(bodies)
    size = box()[1][[0, 2, 1]]
    for k, (ear, room) in enumerate(zip(ears, rooms, strict=True)):
        echo, images = network(room, tuple(at), tuple(ear), bodies, own)
        direct = point(k)
        if bodies:
            n = fft.next_fast_len(len(direct)+WAVE, real=True)
            part = past(cavity(at), cavity(ear)-cavity(at), size, bodies, own)
            direct = fft.irfft(fft.rfft(direct, n)*fft.rfft(np.roll(np.fft.irfft(part, WAVE), LEAD), n), n)[:len(solved)]
        direct = direct+receive_pressure(point(count+k)[None], echo)
        if room is not None:
            total = np.zeros(len(solved))
            for ray, train in enumerate(images):
                # Back to the reference distance: earlier by whole samples, stronger by the ratio of distances.
                sent = np.zeros(len(solved))
                sent[:-STEPS] = point(2*count+ray)[STEPS:]*FAR
                total += receive_pressure(sent[None], train[None])
            direct += total
        heard[:, k] = direct
    return heard[lead:]


if __name__ == "__main__":
    for name in ROOMS:
        print(name, "reverberation 125 Hz-4 kHz [s]:", *np.round(reverberation(name), 2))
