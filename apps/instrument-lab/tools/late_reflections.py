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
from mmap import mmap
from multiprocessing import get_context

import numpy as np
from scipy import fft

from room_boundary import cavity_paths, patched_floor_paths

FAR = 400.      # metres at which the directional integral is evaluated
LEAD = 420      # samples kept before the flight time of the surface centre
TAIL = 900
BLOCK = 4096
STEP = 16       # shapes whose spectra are held at a time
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


def _table(size):
    """Zeros that this process shares with those forked from it."""
    return np.frombuffer(mmap(-1, 4*max(size, 1)), "f4")[:size]


def _integral(unit):
    _shared["pattern"][unit] = directional_integral(_shared["surface"], _shared["units"][unit])


def _arrivals(number, share, shares):
    """Adds the impulse responses of the images in every `shares`-th patch, as pressure at unit strength times distance.

    A patch belongs to one process, so all of them write into one table.
    """
    walls, floor, size, start, gas, rate, c = (_shared[k] for k in ("walls", "floor", "size", "start", "gas", "rate", "c"))
    cells, delta, patch, first, _, width = _shared["paths"][number]
    mine = patch % shares == share
    cells, delta, patch = cells[mine], delta[mine], patch[mine]
    out, residue = _shared["train"][:len(_shared["units"])*width].reshape(-1, width), 0.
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
    return residue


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

    The processes share one table of arrivals (patches x samples, single
    precision). It and the spectra made from it are the largest things held.
    """
    if not (seconds > 0 and jobs >= 1):
        raise ValueError("Expected a positive duration and at least one process")
    units, patch = direction_patches(step)
    wave = 2*(len(gas)-1)
    if added is not None and (len(added) != len(receivers) or any(np.ndim(a) != 2 or len(a) != len(units) for a in added)):
        raise ValueError("Expected arrivals for every receiver and patch")
    hop, shapes, paths, results = BLOCK-(LEAD+TAIL)+1, surface.shapes.shape[1], [], []
    for number, receiver in enumerate(receivers):
        cells, sites = distant_images(size, origin, np.asarray(receiver, float), surface.centre, surface.c*seconds, order)
        keep = abs(cells).sum(axis=1) <= most
        cells, delta = cells[keep], sites[keep]-surface.centre
        extra = 0 if added is None else added[number].shape[1]
        d = np.linalg.norm(delta, axis=1)
        first = 0 if extra or not len(d) else int(d.min()*surface.rate/surface.c)-1
        length = max(extra, int(d.max()*surface.rate/surface.c)-first+wave+3 if len(d) else 0)
        paths.append((cells, delta, patch(delta/d[:, None]), first, length, -(-length//hop)*hop))
    pattern = _table(len(units)*(LEAD+TAIL)*shapes).reshape(len(units), LEAD+TAIL, shapes)
    table = _table(len(units)*max((p[-1] for p in paths), default=0))
    _shared.update(surface=surface, walls=walls, floor=floor, size=size, start=np.asarray(origin)+surface.centre, gas=gas,
                   rate=surface.rate, c=surface.c, units=units, paths=paths, pattern=pattern, train=table)
    try:
        with get_context("fork").Pool(jobs) as pool:
            pool.map(_integral, range(len(units)), chunksize=4)
            for number, (*_, first, length, width) in enumerate(paths):
                if not length:
                    results.append((0, np.zeros((0, shapes), "f4")))
                    continue
                table[:] = 0
                if max(pool.starmap(_arrivals, [(number, i, jobs) for i in range(jobs)], chunksize=1)) > 1e-6:
                    raise ValueError("Wall response longer than its window")
                train = table[:len(units)*width].reshape(len(units), width)
                if added is not None:
                    train[:, :added[number].shape[1]] += added[number]
                spectrum = fft.rfft(train.reshape(len(units), -1, hop), BLOCK, axis=2).transpose(2, 1, 0)
                out = np.zeros((width+BLOCK, shapes), "f4")
                for a in range(0, shapes, STEP):
                    kernel = fft.rfft(pattern[:, :, a:a+STEP], BLOCK, axis=1).transpose(1, 0, 2)
                    pieces = fft.irfft(np.matmul(spectrum, kernel), BLOCK, axis=0)
                    for b in range(width//hop):
                        out[b*hop:b*hop+BLOCK, a:a+STEP] += pieces[:, b]
                start = first-LEAD      # nothing is heard before the surface moves
                results.append((max(start, 0), out[max(-start, 0):length+LEAD+TAIL]))
    finally:
        _shared.clear()
    return results
