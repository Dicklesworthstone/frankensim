"""Rectangular enclosures whose surfaces stand out in relief, heard from one small source with a beam.

Piers, ribs, ceiling beams and rows of seats give a surface two levels a
depth d apart; the raised one covers a share c of it. In the mirror
direction the two levels return c + (1-c) exp(-2i w d cos/C) (Kirchhoff),
two arrivals. What is missing from the square of that,
4 c (1-c) sin^2(w d cos/C), leaves in all other directions, here by
Lambert's law. Relief of several scales, each laid evenly over the coarser
one, returns the product of their parts.

- Mirror paths: every wall image up to a number of hits, with the
  surfaces' absorption and relief, and the source's own beam.
- Scattered paths: rays. Every patch a ray meets is heard at each
  receiver after its own flight. Their energy is computed; their sign is
  drawn at random, one a patch and the same at every receiver.

A press in a ribbed shed, a horn loudspeaker in a station and a brass bell
in a church take the same route. Nothing here is set from a recording.
"""
from dataclasses import dataclass

import numpy as np
from scipy.fft import next_fast_len

from late_reflections import distant_images
from room_boundary import (OCTAVES, air_propagation, floor_landings, patched_floor_paths, pressure_trains,
                           tabulated_wall)

SPEED, DENSITY = 343.23, 1.2041     # air at 20 C [m/s, kg/m3]
COSINES = 65
BANDS = *OCTAVES, 8000.     # a source goes on narrowing and weakening where the absorption tables end


@dataclass(frozen=True)
class Surface:
    """Diffuse absorption at 125 Hz to 4 kHz, the last value also above; share and depth [m] of the raised level.

    `finer` holds the same pair for each smaller scale of relief that lies on
    both levels alike, as joints lie on the piers and between them.
    """
    absorption: tuple
    share: float = 0.
    depth: float = 0.
    finer: tuple = ()

    def mirrored(self, omega, cosine):
        """The mirror direction's part of the pressure, by path and frequency."""
        part = 1.
        for share, depth in ((self.share, self.depth), *self.finer):
            part = part*(share+(1-share)*np.exp(-2j*omega*depth*cosine[:, None]/SPEED))
        return part

    def scattered(self):
        """Octave means of the scattered part against the cosine of incidence, (7, 65)."""
        omega = 2*np.pi*np.array(BANDS)[:, None]*2**np.linspace(-.5, .5, 33)
        cosine = np.linspace(0, 1, COSINES)
        return np.array([1-(abs(self.mirrored(w, cosine))**2).mean(axis=1) for w in omega])


@dataclass(frozen=True)
class Room:
    """x and y along the floor, z up, in metres.

    `walls` is one surface for all four, or four: at x = 0, at the far x, at
    y = 0, at the far y. An open side is a wall that absorbs nearly all.
    `deck` is a flat part (x0, x1, y0, y1) of the floor, of the floor's own
    material unless given.
    """
    size: tuple
    walls: Surface | tuple
    floor: Surface
    ceiling: Surface
    deck: tuple = (0., 0., 0., 0.)
    deck_absorption: tuple = ()

    def surfaces(self):
        """The four walls, floor, ceiling and deck."""
        walls = (self.walls,)*4 if isinstance(self.walls, Surface) else self.walls
        return *walls, self.floor, self.ceiling, Surface(self.deck_absorption or self.floor.absorption)


def _beam_energy(beam):
    """p^2 r^2 for unit volume acceleration, octave means by degree from the axis, (7, 181)."""
    f = np.array(BANDS)[:, None]*2**np.linspace(-.5, .5, 9)
    p = np.array([beam(a, f.ravel()).reshape(f.shape) for a in np.radians(np.arange(181))])
    return (DENSITY/(4*np.pi))**2*(p**2).mean(axis=2).T


def trace(room, source, axis, energy, receivers, absorbed, scattered, rays, reach, rng, *,
          faintest=1e-7, speed=SPEED, origins=False):
    """One band: flight time and p^2 of every scattered arrival, (receivers, arrivals) each.

    `absorbed` (7) and `scattered` (7, 65) go in the order of
    `Room.surfaces`. `energy` (181) is the source's p^2 r^2 by degree. With
    `origins` follow the directions (rays, 3) in which the rays left, and the
    number of the ray that brought each arrival.
    """
    size, receivers = np.asarray(room.size, float), np.asarray(receivers, float)
    x0, x1, y0, y1 = room.deck
    z = 1-(2*np.arange(rays)+1)/rays
    turn = np.pi*(3-np.sqrt(5))*np.arange(rays)
    d = np.column_stack((np.sqrt(1-z*z)*np.cos(turn), np.sqrt(1-z*z)*np.sin(turn), z))
    begun, who, brought = d.copy(), np.arange(rays), []
    x = np.tile(np.asarray(source, float), (rays, 1))
    angle = np.degrees(np.arccos(np.clip(d @ axis, -1, 1)))
    w = np.interp(angle, np.arange(181), energy)*4*np.pi/rays
    least, gone, loose = faintest*w, np.zeros(rays), np.zeros(rays, bool)
    times, powers = [], []
    while len(x):
        row = np.arange(len(x))
        with np.errstate(divide="ignore", invalid="ignore"):
            to = np.where(d != 0, (np.where(d > 0, size, 0.)-x)/d, np.inf)
        k = to.argmin(axis=1)
        x = np.clip(x+to[row, k, None]*d, 0, size)
        gone = gone+to[row, k]
        inward = np.where(d[row, k] > 0, -1., 1.)
        on_deck = (x[:, 0] >= x0) & (x[:, 0] <= x1) & (x[:, 1] >= y0) & (x[:, 1] < y1)
        face = np.where(k < 2, 2*k+(d[row, k] > 0), np.where(d[:, 2] > 0, 5, np.where(on_deck, 6, 4)))
        at = abs(d[row, k])*(COSINES-1)
        j = np.minimum(at.astype(int), COSINES-2)
        part = scattered[face, j]+(scattered[face, j+1]-scattered[face, j])*(at-j)
        w = w*(1-absorbed[face])
        # Sound that was scattered once has no image left to carry it: from then on all of it is heard from the patches.
        out = np.where(loose, w, w*part)
        ray = receivers[:, None]-x
        r2 = (ray**2).sum(axis=2)
        r = np.sqrt(r2)
        times.append((gone+r)/speed)
        powers.append(out*np.maximum(ray[:, row, k]*inward/r, 0)/(np.pi*r2))
        brought.append(who)
        spread = rng.random(len(x)) < part
        u, v = rng.random(len(x)), 2*np.pi*rng.random(len(x))
        d[row, k] = np.where(spread, inward*np.sqrt(1-u), -d[row, k])
        for step, wave in ((1, np.cos(v)), (2, np.sin(v))):
            c = (k+step) % 3
            d[row, c] = np.where(spread, np.sqrt(u)*wave, d[row, c])
        loose = loose | spread
        go = (gone < reach) & (w > least)
        x, d, w, gone, loose, least, who = (v[go] for v in (x, d, w, gone, loose, least, who))
    found = np.concatenate(times, axis=1), np.concatenate(powers, axis=1)
    return (*found, begun, np.concatenate(brought)) if origins else found


def _octave_windows(freqs):
    """One window a band; their squares add to one at every frequency."""
    x = np.clip(np.log2(np.maximum(freqs, 1e-9)/BANDS[0]), 0, len(BANDS)-1)
    return np.array([np.cos(np.pi/2*np.clip(abs(x-b), 0, 1)) for b in range(len(BANDS))])


def _aired(h, rate, humidity, block=512, speed=SPEED):
    """The air's own loss, by the distance each moment has travelled."""
    window = np.hanning(block+1)[:block]
    loss = air_propagation(rate, block, humidity).real
    padded = np.pad(h, ((0, 0), (block, block)))
    out = np.zeros_like(padded)
    for s in range(0, padded.shape[1]-block, block//2):
        far = max(0, (s-block/2)/rate*speed)
        out[:, s:s+block] += np.fft.irfft(np.fft.rfft(padded[:, s:s+block]*window)*np.exp(-loss*far), block)
    return out[:, block:-block]


def scattered_paths(room, source, axis, beam, receivers, *, reach, rays=40000, rate=48000, humidity=.5, seed=7):
    """Pressure at each receiver per unit volume acceleration, and its energy by receiver, band and 10 ms.

    `humidity=None` leaves the air's loss out.
    """
    axis = np.asarray(axis, float)/np.linalg.norm(axis)
    energy = _beam_energy(beam)
    faces = room.surfaces()
    absorbed = np.array([(*s.absorption, s.absorption[-1]) for s in faces], float)
    part = np.array([s.scattered() for s in faces])
    count = int((reach/SPEED+.05)*rate)
    step = rate//100
    out = np.zeros((len(receivers), count))
    course = np.zeros((len(receivers), len(BANDS), count//step+1))
    windows = _octave_windows(np.fft.rfftfreq(2*count, 1/rate))
    for b in range(len(BANDS)):
        rng = np.random.default_rng([seed, b])
        t, e = trace(room, source, axis, energy[b], receivers, absorbed[:, b], part[:, b], rays, reach, rng)
        sign = rng.choice([-1., 1.], t.shape[1])
        for o in range(len(receivers)):
            i = np.rint(t[o]*rate).astype(int)
            ok = i < count
            y = np.bincount(i[ok], (np.sqrt(e[o])*sign)[ok], count)
            out[o] += np.fft.irfft(np.fft.rfft(y, 2*count)*windows[b], 2*count)[:count]
            course[o, b] = np.bincount(i[ok]//step, e[o][ok], count//step+1)[:count//step+1]
    return (out if humidity is None else _aired(out, rate, humidity)), course


def scattered_trains(room, source, receivers, scattered, into, groups, *, reach, rays=40000, rate=48000, speed=SPEED,
                     humidity=.5, seed=7, some=64):
    """What scattered sound brings to each receiver, kept apart by the direction in which it left the source.

    For a source whose radiation is multiplied in afterwards, as a large
    panel's, which differs from shape to shape. Here pressure times distance
    is one in all directions, so an entry is in 1/m. `scattered` (7, 7, 65)
    is by surface, band and cosine of incidence. `into` takes unit vectors
    either to one of `groups` numbers or to (numbers, shares), each (n, k),
    as `direction_patches` and `direction_net` do. Yields the receiver's
    number, the first group and the trains (up to `some` groups, samples
    from the source's motion on).
    """
    absorbed = np.array([(*s.absorption, s.absorption[-1]) for s in room.surfaces()], float)
    count = int((reach/speed+.05)*rate)
    long = 2*next_fast_len(count, real=True)
    windows = _octave_windows(np.fft.rfftfreq(long, 1/rate))
    bands = []
    for b in range(len(BANDS)):
        rng = np.random.default_rng([seed, b])
        t, e, begun, ray = trace(room, source, (0., 0., 1.), np.ones(181), receivers, absorbed[:, b], scattered[:, b], rays,
                                 reach, rng, speed=speed, origins=True)
        sign = rng.choice([-1., 1.], len(ray))
        rank = np.argsort(ray, kind="stable")
        bands.append((np.rint(t*rate).astype("i4")[:, rank], (np.sqrt(e)*sign).astype("f4")[:, rank],
                      np.searchsorted(ray[rank], np.arange(rays+1))))
    where = into(begun)
    nodes, shares = where if isinstance(where, tuple) else (where[:, None], np.ones((rays, 1)))
    for o in range(len(receivers)):
        for low in range(0, groups, some):
            wide = min(some, groups-low)
            ray, k = np.nonzero((nodes >= low) & (nodes < low+wide))
            total = np.zeros((wide, long//2+1), "c8")
            for (at, pressure, first), window in zip(bands, windows):
                n = first[ray+1]-first[ray]
                own = np.repeat(np.arange(len(ray)), n)
                each = np.arange(len(own))-np.repeat(np.cumsum(n)-n, n)+first[ray][own]
                i = at[o, each]
                ok = i < count
                y = np.bincount((nodes[ray, k][own]-low)[ok]*count+i[ok], (pressure[o, each]*shares[ray, k][own])[ok], wide*count)
                total += np.fft.rfft(y.reshape(wide, count), long, axis=1)*window
            h = np.fft.irfft(total, long, axis=1)[:, :count]
            yield o, low, (h if humidity is None else _aired(h, rate, humidity, speed=speed)).astype("f4")


def mirrored_paths(room, source, axis, beam, receiver, *, reach, hits=24, rate=48000, humidity=.5, bins=30, memory=1024):
    """Pressure at a receiver per unit volume acceleration along the mirror paths; the beam delays all by 64 samples."""
    source, receiver, size = (np.asarray(v, float) for v in (source, receiver, room.size))
    axis = np.asarray(axis, float)/np.linalg.norm(axis)
    faces = room.surfaces()
    *sides, deck = (tabulated_wall(s.absorption, rate, memory) for s in faces)
    pairs, air = [sides[0:2], sides[2:4], sides[4:6]], air_propagation(rate, memory, humidity)
    omega = 2*np.pi*np.fft.rfftfreq(memory, 1/rate)
    cells, sites = distant_images(size, source, receiver-source, np.zeros(3), reach, 0)
    keep = abs(cells).sum(axis=1) <= hits
    cells = np.vstack((np.zeros((1, 3), int), cells[keep]))
    sites = np.vstack(((receiver-source)[None], sites[keep]))
    distance = np.linalg.norm(sites, axis=1)

    def paths_of(cell, delta):
        h = np.fft.rfft(patched_floor_paths(cell, source, delta, size, pairs, air, room.deck, deck))
        cosine = abs(delta)/np.linalg.norm(delta, axis=1)[:, None]
        count = abs(cell)
        low = (count+(cell < 0))//2
        high = count-low
        low[:, 2] -= _deck_hits(room, source, delta)     # the deck is flat
        for a in range(3):
            h *= faces[2*a].mirrored(omega, cosine[:, a])**low[:, a, None]
            h *= faces[2*a+1].mirrored(omega, cosine[:, a])**high[:, a, None]
        return np.fft.irfft(h, memory)

    way = np.minimum(bins-1, (np.arccos(np.clip(sites @ axis/distance, -1, 1))*bins/np.pi).astype(int))
    trains = pressure_trains(cells, sites, way, bins, pairs, air, rate, SPEED, radius=1e-3,
                             range_gain=DENSITY/(4*np.pi*distance), tail_limit=1e9, paths_of=paths_of)
    freqs = np.fft.rfftfreq(128, 1/rate)
    long = trains.shape[1]+127
    total = np.zeros(long//2+1, complex)
    for k in range(bins):
        ray = np.roll(np.fft.irfft(beam((k+.5)*np.pi/bins, freqs)), 64)*np.hanning(128)
        total += np.fft.rfft(trains[k], long)*np.fft.rfft(ray, long)
    return np.fft.irfft(total, long)


def _deck_hits(room, source, delta):
    rows, points = floor_landings(room.size, source, delta)
    x0, x1, y0, y1 = room.deck
    inside = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return np.bincount(rows[inside], minlength=len(delta))


def response(room, source, axis, beam, receivers, *, reach, seed=7, rays=40000, **options):
    """Pressure at each receiver per unit volume acceleration of the source, 64 samples late, (receivers, samples)."""
    rough, _ = scattered_paths(room, source, axis, beam, receivers, reach=reach, seed=seed, rays=rays)
    rough = np.pad(rough, ((0, 0), (64, 0)))
    smooth = [mirrored_paths(room, source, axis, beam, r, reach=reach, **options) for r in receivers]
    out = np.zeros((len(smooth), max(rough.shape[1], *(len(h) for h in smooth))))
    out[:, :rough.shape[1]] += rough
    for row, h in zip(out, smooth):
        row[:len(h)] += h
    return out
