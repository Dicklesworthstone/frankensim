"""Every wall image of a rectangular enclosure that a low-order image sum leaves out.

`BaffledSurface.response` integrates the vibrating surface anew for each
image. The number of images grows with the cube of the time covered, so it
has to stop long before the enclosure has fallen silent. A distant image,
however, sees the whole surface from one direction. Here every remaining
image keeps its own flight time, spreading, wall reflections and air loss,
and only the surface integral is shared, by the images of one small patch of
directions. The patch width `step` is the only approximation: the error of
the pressure falls with it, and the surface's own integral is `ray`.
"""
from multiprocessing import get_context

import numpy as np
from scipy import fft

from room_boundary import cavity_paths, patched_floor_paths

FAR = 400.      # metres at which the directional integral is evaluated
LEAD = 420      # samples kept before the flight time of the surface centre
TAIL = 900
BLOCK = 4096
_shared = {}


def distant_images(size, origin, receiver, centre, reach, order):
    """Cells and receiver images (surface frame) of more than `order` wall hits within `reach` metres."""
    size, site = np.asarray(size, float), np.asarray(origin, float)+receiver
    if not (np.all(size > 0) and np.all((0 < site) & (site < size)) and reach > 0 and order >= 0):
        raise ValueError("Expected a receiver inside the enclosure and a positive reach")
    axes = [np.arange(-n, n+1) for n in np.ceil(reach/size).astype(int)+1]
    where = [k*s+np.where(k % 2, s-x, x)-o for k, s, x, o in zip(axes, size, site, origin)]
    kx, ky = np.meshgrid(axes[0], axes[1], indexing="ij")
    x, y = np.meshgrid(where[0], where[1], indexing="ij")
    cells, sites = [], []
    for kz, z in zip(axes[2], where[2]):
        keep = ((abs(kx)+abs(ky)+abs(kz) > order)
                & ((x-centre[0])**2+(y-centre[1])**2+(z-centre[2])**2 < reach**2))
        n = np.count_nonzero(keep)
        cells.append(np.column_stack((kx[keep], ky[keep], np.full(n, kz))))
        sites.append(np.column_stack((x[keep], y[keep], np.full(n, z))))
    return np.concatenate(cells), np.concatenate(sites)


def direction_patches(step):
    """Unit vectors of patches of nearly equal area, and the patch of any unit vector.

    No patch crosses the plane z = 0, where a baffled source changes sign.
    """
    if not 0 < step <= np.pi/4:
        raise ValueError("Expected a small positive angle")
    rows = 2*int(round(np.pi/2/step))
    polar = (np.arange(rows)+.5)*np.pi/rows
    around = np.maximum(3, np.round(2*np.pi*np.sin(polar)/step)).astype(int)
    first = np.r_[0, np.cumsum(around)]
    row = np.repeat(np.arange(rows), around)
    turn = (np.arange(first[-1])-first[row]+.5)*2*np.pi/around[row]
    units = np.column_stack((np.sin(polar[row])*np.cos(turn), np.sin(polar[row])*np.sin(turn), np.cos(polar[row])))

    def patch(v):
        i = np.minimum(rows-1, (np.arccos(np.clip(v[:, 2], -1, 1))*rows/np.pi).astype(int))
        a = np.mod(np.arctan2(v[:, 1], v[:, 0]), 2*np.pi)
        return first[i]+np.minimum(around[i]-1, (a*around[i]/(2*np.pi)).astype(int))
    return units, patch


def directional_integral(surface, unit, *, sub=8):
    """Far pressure times distance per unit acceleration of each shape, from LEAD samples before the centre's flight time."""
    out = np.zeros((LEAD+TAIL, surface.shapes.shape[1]))
    p = surface.centre+FAR*unit
    ways = [(p, False)]
    if surface.screen is not None:
        hinge, n = surface.screen.hinge, surface.screen.normal
        if (p-hinge) @ n < 0:       # as in image_paths: the screen's lower face sends sound here
            ways.append((hinge+(p-hinge) @ (np.eye(3)-2*np.outer(n, n)), True))
    for q, reflected in ways:
        ray = surface.ray(q, reflected, sub=sub)
        if ray is not None:
            start = ray[0]-int(round(FAR*surface.rate/surface.c))+LEAD
            if start < 0 or start+len(ray[1]) > len(out):
                raise ValueError("Surface too wide for the directional window")
            out[start:start+len(ray[1])] += ray[1]*FAR
    return out


def _hold(items):
    _shared.update(items)


def _integral(unit):
    return directional_integral(_shared["surface"], unit).astype("f4")


def _arrivals(job):
    """Impulse response of the images of each patch, as pressure at unit strength times distance."""
    cells, delta, patch, first, length = job
    walls, floor, size, start, gas, rate, c = (_shared[k] for k in ("walls", "floor", "size", "start", "gas", "rate", "c"))
    out, residue = np.zeros((_shared["patches"], length), "f4"), 0.
    for a in range(0, len(cells), 256):
        s = slice(a, a+256)
        d = np.linalg.norm(delta[s], axis=1)
        h = (cavity_paths(cells[s], delta[s], walls, gas) if floor is None else
             patched_floor_paths(cells[s], start, delta[s], size, walls, gas, *floor))/d[:, None]
        residue = max(residue, abs(h[:, -64:]).max()/abs(h).max())
        t = d*rate/c-first
        k = t.astype(int)
        for row, g, i, f in zip(h, patch[s], k, t-k):
            out[g, i:i+len(row)] += row*(1-f)
            out[g, i+1:i+1+len(row)] += row*f
    return out, residue


def late_response(surface, size, origin, receivers, walls, gas, *, order, seconds, step=.1, jobs=1,
                  floor=None, most=np.inf, added=None):
    """For each receiver (first sample, pressure per unit modal acceleration) of all images beyond `order` up to `seconds`.

    `walls`, `gas` and `floor` are those of `image_paths`. Add the result to
    `surface.response(..., order, ...)` for the complete enclosure.

    Images of more than `most` wall hits are left out, which is allowed where
    the walls scatter so much that the mirror direction keeps next to nothing
    after them. `added` holds what reaches each receiver by any other way, as
    (patches of `direction_patches(step)` in which it left the surface,
    samples from the surface's motion on). An entry is in 1/m: it multiplies
    the surface's far pressure times distance, as a free path's 1/r does.
    """
    if not (seconds > 0 and jobs >= 1):
        raise ValueError("Expected a positive duration and at least one process")
    units, patch = direction_patches(step)
    wave = 2*(len(gas)-1)
    if added is not None and (len(added) != len(receivers) or any(np.ndim(a) != 2 or len(a) != len(units) for a in added)):
        raise ValueError("Expected arrivals for every receiver and patch")
    _hold(dict(surface=surface, walls=walls, floor=floor, size=size, start=np.asarray(origin)+surface.centre, gas=gas,
               rate=surface.rate, c=surface.c, patches=len(units)))
    hop, results = BLOCK-(LEAD+TAIL)+1, []
    with get_context("fork").Pool(jobs) as pool:
        pattern = np.stack(pool.map(_integral, units, chunksize=4))
        for number, receiver in enumerate(receivers):
            cells, sites = distant_images(size, origin, np.asarray(receiver, float), surface.centre, surface.c*seconds, order)
            keep = abs(cells).sum(axis=1) <= most
            cells, sites = cells[keep], sites[keep]
            extra = np.zeros((len(units), 0), "f4") if added is None else added[number]
            if not (len(cells) or extra.shape[1]):
                results.append((0, np.zeros((0, pattern.shape[2]), "f4")))
                continue
            delta = sites-surface.centre
            d = np.linalg.norm(delta, axis=1)
            first = 0 if extra.shape[1] else int(d.min()*surface.rate/surface.c)-1
            length = max(extra.shape[1], int(d.max(initial=0)*surface.rate/surface.c)-first+wave+3)
            group = patch(delta/d[:, None])
            shares = [np.arange(len(cells))[i::jobs] for i in range(jobs)]
            train = np.zeros((len(units), length), "f4")
            for part, residue in pool.imap(_arrivals, [(cells[i], delta[i], group[i], first, length) for i in shares]):
                if residue > 1e-6:
                    raise ValueError("Wall response longer than its window")
                train += part
            train[:, :extra.shape[1]] += extra
            blocks = -(-length//hop)
            spectrum = np.pad(train, ((0, 0), (0, blocks*hop-length))).reshape(len(units), blocks, hop)
            spectrum = fft.rfft(spectrum, BLOCK, axis=2, workers=jobs).astype("c8").transpose(2, 1, 0)
            out = np.zeros((blocks*hop+BLOCK, pattern.shape[2]), "f4")
            for a in range(0, pattern.shape[2], 64):
                kernel = fft.rfft(pattern[:, :, a:a+64], BLOCK, axis=1, workers=jobs).astype("c8").transpose(1, 0, 2)
                pieces = fft.irfft(np.matmul(spectrum, kernel), BLOCK, axis=0, workers=jobs)
                for b in range(blocks):
                    out[b*hop:b*hop+BLOCK, a:a+64] += pieces[:, b]
            start = first-LEAD      # nothing is heard before the surface moves
            results.append((max(start, 0), out[max(-start, 0):length+LEAD+TAIL]))
    return results
