"""Low-frequency sound, inside a rectangular room, of a source that is known by its pressure in open air.

A fan in a plant room, a machine with its hatch open and a loudspeaker
without a box all send sound to both sides and round their edges. Their
open-air pressure comes from a boundary solve, one frequency at a time. Here
each wall image of a receiver asks for that pressure at its own place, with
the wall reflections and the air loss of its path. The images of many wall
hits are far away and look up the pressure between the nodes of a net of
directions. The room does not act back on the source.

Spectra have the phase exp(i w t) and the bins of a real transform of
`length` samples; sample 0 is the instant of the source's motion.
"""
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
from scipy import fft
from scipy.interpolate import CubicSpline

from late_reflections import FAR, distant_images
from room_boundary import cavity_paths, patched_floor_paths, receiver_images

_shared = {}


def direction_net(step):
    """Unit vectors on circles about z, poles included, and a function from directions to nodes and shares.

    The interpolation is linear along each circle and between circles, so its
    error falls with the square of `step` (rad). A source in a baffle jumps
    at z = 0 and needs `late_reflections.direction_patches` instead.
    """
    if not 0 < step <= np.pi/4:
        raise ValueError("Expected a small positive angle")
    rows = int(np.ceil(np.pi/step))
    polar = np.arange(rows+1)*np.pi/rows
    # Nodes spaced by `step` along a small circle would turn by a large angle
    # there and leave an error of first order. The root keeps it second.
    around = np.maximum(4, np.ceil(2*np.pi*np.sqrt(abs(np.sin(polar)))/step)).astype(int)
    around[[0, -1]] = 1
    first = np.r_[0, np.cumsum(around)]
    row = np.repeat(np.arange(rows+1), around)
    turn = (np.arange(first[-1])-first[row])*2*np.pi/around[row]
    units = np.column_stack((np.sin(polar[row])*np.cos(turn), np.sin(polar[row])*np.sin(turn), np.cos(polar[row])))

    def between(v):
        t = np.arccos(np.clip(v[:, 2], -1, 1))*rows/np.pi
        i = np.minimum(rows-1, t.astype(int))
        whole = np.mod(np.arctan2(v[:, 1], v[:, 0])/(2*np.pi), 1)
        nodes, shares = [], []
        for circle, share in ((i, 1-(t-i)), (i+1, t-i)):
            a = whole*around[circle]
            j = a.astype(int)
            for k, part in ((j, 1-(a-j)), (j+1, a-j)):
                nodes.append(first[circle]+k % around[circle])
                shares.append(share*part)
        return np.column_stack(nodes), np.column_stack(shares)
    return units, between


def _hold(items):
    _shared.update(items)


def _arrival_spectra(job):
    """Spectra of the arrivals at some nodes, as pressure at unit strength times distance."""
    kind, base, count, nodes, shares, cells, delta = job
    walls, floor = _shared["walls"][kind]
    size, start, gas, rate, c, length = (_shared[k] for k in ("size", "start", "gas", "rate", "c", "length"))
    train = np.zeros((count, length), "f4")
    for a in range(0, len(cells), 256):
        s = slice(a, a+256)
        d = np.linalg.norm(delta[s], axis=1)
        h = (cavity_paths(cells[s], delta[s], walls, gas) if floor is None else
             patched_floor_paths(cells[s], start, delta[s], size, walls, gas, *floor))/d[:, None]
        if abs(h[:, -64:]).max() > 1e-6*abs(h).max():
            raise ValueError("Wall response longer than its window")
        t = d*rate/c
        k = t.astype(int)
        if k.max()+1+h.shape[1] > length:
            raise ValueError("The last arrivals would fold back to the start: take a longer transform")
        for r, node, share, i, f in zip(h.astype("f4"), nodes[s]-base, shares[s], k, t-k):
            for g, w in zip(node, share):
                if w > 0:
                    train[g, i:i+len(r)] += r*np.float32(w*(1-f))
                    train[g, i+1:i+1+len(r)] += r*np.float32(w*f)
    return kind, base, fft.rfft(train, axis=1)[:, :_shared["bins"]].astype("c8")


@dataclass(frozen=True)
class Arrivals:
    """Where a room asks for the open-air pressure, and what it makes of it at each receiver."""
    centre: np.ndarray
    rate: float
    c: float
    length: int
    points: np.ndarray      # source frame
    rows: list              # for each receiver the points that it uses
    spectra: list           # (rows, bins): pressure at unit strength times distance


def arrivals(receivers, *, centre, rate, c, length, top, size, origin, walls, gas, order, seconds,
             floor=None, late=None, late_floor=None, most=np.inf, added=None, step=.05, jobs=1):
    """The images of each receiver, up to `top` Hz.

    `centre` and `receivers` are in the source's frame, whose zero lies at
    `origin` in the room. Images nearer than `seconds` of flight count. Those
    of up to `order` wall hits meet `walls` (and `floor`, as in
    `image_paths`), each at its own place. Those of more hits meet the walls
    `late` (and `late_floor`), or are left out without them. They take the
    source's far pressure, which at distance r is wrong by 1/(k r): choose
    `order` so that they are many wavelengths away.

    `most` and `added` are for walls that scatter, as in
    `late_reflections.late_response`: the largest number of hits that still
    counts, and for each receiver the spectra (nodes of `direction_net(step)`,
    bins) in 1/m of what arrives by any other way.
    """
    if not (seconds > 0 and jobs >= 1 and 0 < top < rate/2):
        raise ValueError("Expected a positive duration, a process and a band")
    if late is None and not (late_floor is None and added is None):
        raise ValueError("Later arrivals need the walls that late images meet")
    size, origin, centre = (np.asarray(v, float) for v in (size, origin, centre))
    units, between = direction_net(step)
    bins = int(top*length/rate)+1
    if added is not None and [np.shape(a) for a in added] != [(len(units), bins)]*len(receivers):
        raise ValueError("Expected spectra for every receiver, node and bin")
    _hold(dict(walls=((walls, floor), (late, late_floor)), size=size, start=origin+centre, gas=gas, rate=rate, c=c,
               length=length, bins=bins))
    points, rows, spectra = [] if late is None else [centre+FAR*units], [], []
    with get_context("fork").Pool(jobs) as pool:
        for number, receiver in enumerate(receivers):
            receiver = np.asarray(receiver, float)
            cells, sites = receiver_images(size, origin, origin+receiver, order)
            heard = np.linalg.norm(sites-centre, axis=1) < c*seconds
            cells, sites = cells[heard], sites[heard]
            tasks = []
            for a in range(0, len(cells), 48):
                own = np.arange(len(cells))[a:a+48, None]
                tasks.append((0, a, len(own), own, np.ones(own.shape), cells[a:a+48], sites[a:a+48]-centre))
            parts = [np.zeros((len(sites), bins), "c8")]
            begin = sum(map(len, points))
            mine = [np.arange(begin, begin+len(sites))]
            if late is not None:
                far, places = distant_images(size, origin, receiver, centre, c*seconds, order)
                keep = abs(far).sum(axis=1) <= most
                far, delta = far[keep], places[keep]-centre
                nodes, shares = between(delta/np.linalg.norm(delta, axis=1)[:, None])
                rank = np.argsort(nodes[:, 0], kind="stable")
                for part in np.array_split(rank, max(1, len(rank)//4096)):
                    if len(part):
                        lo, hi = nodes[part].min(), nodes[part].max()+1
                        tasks.append((1, lo, hi-lo, nodes[part], shares[part], far[part], delta[part]))
                parts.append(np.zeros((len(units), bins), "c8") if added is None else np.array(added[number], "c8"))
                mine.append(np.arange(len(units)))
            for kind, base, spectrum in pool.imap_unordered(_arrival_spectra, tasks):
                parts[kind][base:base+len(spectrum)] += spectrum
            points.append(sites)
            rows.append(np.concatenate(mine))
            spectra.append(np.concatenate(parts))
    return Arrivals(centre, rate, c, length, np.concatenate(points), rows, spectra)


def enclosed_band(field, grid, room, *, share=(0, 1)):
    """For each receiver the spectrum (bins, shapes) of pressure per unit acceleration, up to `grid[-1]` Hz.

    `field(k, points)` is the open-air pressure (points, shapes) per unit
    acceleration at wavenumber k. `grid` lists the frequencies (Hz) that are
    solved. Between them the pressure, freed of its flight time, follows a
    cubic spline, so the spacing must resolve the source's own resonances:
    halve it to check. Under the first the source is taken as it is there.
    The results of the n shares (i, n) of the grid add up to the whole.
    """
    grid = np.asarray(grid, float)
    if not (grid.ndim == 1 and len(grid) > 3 and grid[0] > 0 and np.all(np.diff(grid) > 0)
            and int(grid[-1]*room.length/room.rate)+1 <= room.spectra[0].shape[1]):
        raise ValueError("Expected ascending frequencies inside the band of the arrivals")
    bins = int(grid[-1]*room.length/room.rate)+1
    f = np.maximum(np.arange(bins)*room.rate/room.length, grid[0])
    weights = CubicSpline(grid, np.eye(len(grid)), axis=0)(f).astype("f4")
    d = np.linalg.norm(room.points-room.centre, axis=1)
    out = None
    for j in range(share[0], len(grid), share[1]):
        k = 2*np.pi*grid[j]/room.c
        open_air = (field(k, room.points)*(d*np.exp(1j*k*d))[:, None]).astype("c8")
        if out is None:
            out = [np.zeros((bins, open_air.shape[1]), "c8") for _ in room.rows]
        used = np.nonzero(abs(weights[:, j]) > 1e-7)[0]
        s = slice(used[0], used[-1]+1)
        for total, rows, spectrum in zip(out, room.rows, room.spectra):
            total[s] += weights[s, j:j+1]*(spectrum[:, s].T @ open_air[rows])
    return out


def replace_band(kernel, spectrum, length, rate, low, high):
    """The impulse responses in `kernel` (samples, shapes) with `spectrum` in place of their own below a crossover.

    The two parts add to one at every frequency and neither is delayed
    (sine squared from `low` to `high` Hz).
    """
    kernel = np.asarray(kernel)
    f = np.arange(len(spectrum))*rate/length
    if not (0 < low < high <= f[-1]+rate/length and len(kernel) <= length and kernel.shape[1:] == spectrum.shape[1:]):
        raise ValueError("Expected a crossover inside the spectrum and matching shapes")
    share = np.sin(np.pi/2*np.clip((high-f)/(high-low), 0, 1))**2
    out = np.empty_like(kernel)
    for a in range(0, kernel.shape[1], 32):
        s = slice(a, a+32)
        whole = np.zeros((length//2+1, kernel[:, s].shape[1]), complex)
        whole[:len(f)] = (spectrum[:, s]-fft.rfft(kernel[:, s], length, axis=0)[:len(f)])*share[:, None]
        out[:, s] = kernel[:, s]+fft.irfft(whole, length, axis=0)[:len(kernel)]
    return out
