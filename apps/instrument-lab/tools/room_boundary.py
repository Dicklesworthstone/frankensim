"""Specular propagation in rectangular cavities with locally reacting walls."""
from functools import lru_cache

import numpy as np
from scipy import fft
from scipy.optimize import brentq, least_squares
from scipy.signal import oaconvolve


def image_sites(size, site, order, *, origin=0, lexicographic=False, indexing="xy"):
    """Unfold one point in a shoebox. Index parity sets the mirror axes.

    All lengths are in metres. Source and receiver unfolding are reciprocal.
    Keep the requested accumulation order for deterministic delay lines.
    """
    size = np.asarray(size)
    point = np.asarray(site) + origin
    if (order < 0 or point.shape != (3,) or size.shape != (3,)
            or not np.all(np.isfinite(size)) or not np.all((0 <= point) & (point <= size))):
        raise ValueError("Invalid rectangular cavity or image source")
    axis = np.arange(-order, order+1)
    if lexicographic:
        indexing = "ij"
    cells = np.stack(np.meshgrid(axis, axis, axis, indexing=indexing), -1).reshape(-1, 3)
    cells = cells[abs(cells).sum(axis=1) <= order]
    if lexicographic:
        positions = (cells+cells%2)*size + np.where(cells%2, -point, point)
    else:
        positions = cells*size + np.where(cells%2, size-point, point)
    return cells, positions-origin


def receiver_images(size, source, receiver, order, *, indexing="xy", direct=True,
                    baffled=False):
    """Ray displacements from an interior source or a radiator in the floor.

    The baffle excludes the negative half-space, including the spurious
    second copy of the source that a floor reflection would put at z=0.
    A separately observed direct pressure must be excluded here.
    """
    receiver = np.asarray(receiver)
    if not np.all((0 < receiver) & (receiver < size)):
        raise ValueError("Receiver outside the room")
    cells, sites = image_sites(size, receiver, order, indexing=indexing)
    select = np.any(cells != 0, axis=1)
    if baffled:
        if source[2] != 0:
            raise ValueError("Baffle must coincide with the z=0 wall")
        select &= cells[:, 2] >= 0
        if direct:
            return (np.vstack(([0, 0, 0], cells[select])),
                    np.vstack((receiver, sites[select]))-source)
    elif direct:
        return cells, sites-source
    return cells[select], sites[select]-source


def compression_paths(size, source, receiver_offset, absorption, order, volume, speed, rate):
    """Delayed pressure response to d²p/dt² of a compact, compressing volume.

    Angle-independent energy absorption at each wall. Excludes direct sound,
    which is observed separately at the same probe. The receiver offset in
    metres also sets the reference flight distance for delays in samples.
    """
    if (not (volume > 0 and speed > 0 and rate > 0) or np.shape(absorption)!=(3,2)
            or not np.all((0<=np.asarray(absorption)) & (np.asarray(absorption)<=1))):
        raise ValueError("Invalid compact source, rate or absorption")
    cells,images = image_sites(size,source,order,lexicographic=True)
    receiver=np.asarray(source)+receiver_offset
    if not np.all((0<=receiver) & (receiver<=size)):
        raise ValueError("Probe outside the cavity")
    direct=np.linalg.norm(receiver_offset)
    if not direct > 0:
        raise ValueError("Coincident compact source and probe")
    paths=[]
    for cell, image in zip(cells,images):
        if not cell.any():
            continue
        gain=1.
        for k,(a,b) in zip(cell,absorption):
            for i in range(abs(k)):
                gain*=np.sqrt(1-(b if (k>0) != (i%2==1) else a))
        d=np.linalg.norm(receiver-image)
        paths.append([(d-direct)*rate/speed,gain*volume/(4*np.pi*speed*speed*d)])
    return paths


def reflection(cosine, admittance):
    """Pressure ratio for outward normal velocity = admittance * p / (rho*c)."""
    return (cosine-admittance)/(cosine+admittance)


@lru_cache(maxsize=32)
def diffuse_wall(absorption):
    """Infer the high-impedance branch of a real wall from diffuse absorption.

    As in fs-material's angular layer integration the incident energy of
    a diffuse field is weighted by 2 mu dmu, mu = cos(incidence).
    The inverse is not unique. Assume the stiff branch and no wall reactance.
    """
    if not 0 < absorption < 1:
        raise ValueError("Expected a dissipative wall")
    x, w = np.polynomial.legendre.leggauss(64)
    mu = (x+1)/2

    def residual(y):
        return (w*mu) @ (1-reflection(mu, y)**2)-absorption

    # The slope vanishes at the maximum diffuse absorptance.
    peak = brentq(lambda y: (w*mu) @ (mu*(mu-y)/(mu+y)**3), 0., 1.)
    return brentq(residual, 0., peak)


OCTAVES = (125., 250., 500., 1000., 2000., 4000.)


def diffuse_absorption(admittance):
    """Energy fraction that a diffuse field loses at one reflection."""
    x, w = np.polynomial.legendre.leggauss(48)
    mu = (x+1)/2
    return (w*mu) @ (1-abs(reflection(mu[:, None], np.atleast_1d(admittance)))**2)


def _wall_elements(s):
    """Positive-real functions of complex frequency s, one row each.

    A dashpot, then dashpots relieved by a spring or a mass and damped
    mass-spring panels, tuned an octave apart.
    """
    rows = [np.ones_like(s)]
    for f in 30., 60., 125., 250., 500., 1000., 2000., 4000., 8000.:
        w = 2*np.pi*f
        rows += [w/(s+w), s/(s+w), s*w/(s*s+s*w+w*w)]
    return np.array(rows)


@lru_cache(maxsize=64)
def _wall_weights(absorption, bands):
    alpha, basis = np.array(absorption), _wall_elements(2j*np.pi*np.array(bands))
    if alpha.shape != (len(bands),) or not np.all((0 < alpha) & (alpha < .95)):
        raise ValueError("Expected one diffuse absorption below 0.95 per band")

    ends = _wall_elements(2j*np.pi*np.array([bands[0]/2, 2*bands[-1]]))

    def residual(q):
        inside, outside = (diffuse_absorption(np.exp(q) @ b) for b in (basis, ends))
        return np.r_[10*np.log(inside/alpha), .3*np.log(outside/alpha[[0, -1]]), .02*(q+7)]
    fits = (least_squares(residual, np.full(len(basis), q), max_nfev=200) for q in (-6., -4.))
    weights = np.exp(min(fits, key=lambda r: r.cost).x)
    if abs(diffuse_absorption(weights @ basis)-alpha).max() > .1:
        raise ValueError("No wall of these broad elements comes within 0.1 of the table")
    return weights


def tabulated_wall(absorption, rate, size, *, bands=OCTAVES):
    """Normalized admittance of a lining known only by its absorption table.

    Identified, not measured: a table says how much energy a diffuse field
    loses in each band and nothing about phase or a peak between bands. An
    octave beyond its ends the last band is assumed to continue, with a
    thousandth of a tabulated value's weight. The weights of the elements
    above are non-negative, so whatever the fit, the wall is causal and
    cannot return more energy than it receives at any frequency or angle.
    """
    weights = _wall_weights(tuple(map(float, absorption)), tuple(map(float, bands)))
    z = np.exp(-2j*np.pi*np.fft.rfftfreq(size))
    y = weights @ _wall_elements(2*rate*(1-z)/(1+z+1e-9))   # bilinear, as in vented_panel
    y[0], y[-1] = y[0].real, y[-1].real
    return y


def paths(cells, delta, walls):
    """Signed pressure multipliers. Each axis has a low and high face."""
    mu = abs(delta)/np.linalg.norm(delta, axis=1)[:, None]
    hits = abs(cells)
    low = (hits+(cells < 0))//2
    high = hits-low
    left, right = np.asarray(walls).T
    return np.prod(reflection(mu, left)**low * reflection(mu, right)**high, axis=1)


def vented_panel(rate, size, rho, speed, *, depth=.014, radius=60e-6,
                 thickness=.0008, porosity=.04, viscosity=1.81e-5):
    """Normalized admittance of parallel short bores over sealed air.

    R v + M dv/dt + p_gap = p, C dp_gap/dt = v. Viscous work R v²
    becomes heat. The remaining work changes bore kinetic energy and
    cavity compression. Use a trapezoidal step, including at Nyquist.
    """
    if not (0 < porosity < 1 and size%2 == 0 and
            min(rate, size, rho, speed, depth, radius, thickness, viscosity) > 0):
        raise ValueError("Expected a passive vented layer")
    resistance = 8*viscosity*thickness/(porosity*radius**2)
    inertance = rho*(4*thickness/3+1.7*radius)/porosity
    compliance = depth/(rho*speed**2)
    z = np.exp(-2j*np.pi*np.fft.rfftfreq(size))
    u, v = 2*rate*(1-z), 1+z
    return rho*speed*u*v/(inertance*u*u+resistance*u*v+v*v/compliance)


def panel_coverage(bare, fraction, panel):
    """Equal pressure on adjoining patches, so their volume flows add."""
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid panel coverage")
    return (1-fraction)*bare + fraction*panel


def lined_paths(cells, delta, floor, wall, panel, fraction):
    """Pressure impulse of each path, excluding free flight.

    Each bottom hit sees the unlined floor. Elsewhere, small adjoining
    areas experience the same pressure and their normal flows add.
    """
    admittance = panel_coverage(wall, fraction, panel)
    return cavity_paths(cells, delta, [(admittance, admittance)]*2+[(floor, admittance)],
                        np.zeros_like(panel))


def air_propagation(rate, size, humidity):
    """Complex excess propagation constant in 20 °C air at 101325 Pa.

    Use fs-material/src/iso9613.rs iso9613_terms at reference T and p.
    Each relaxation a*r*s/(s+r) has real part a*r*f²/(r²+f²) at s=i*f.
    Keep its dispersion as well as loss, relative to the wavefront.
    Approximate the classical f² limit by a fast passive pole at rate Hz.
    """
    if not (0 <= humidity <= 1 and rate > 0 and size > 0 and size%2 == 0):
        raise ValueError("Invalid air propagation grid or relative humidity")
    t = 293.15
    h = 100*humidity*10**(4.6151-6.8346*(273.16/t)**1.261)
    oxygen = 24+4.04e4*h*(.02+h)/(.391+h)
    nitrogen = 9+280*h
    # Bilinear derivative in cycles/s. Avoid a singularity at Nyquist.
    z = np.exp(-2j*np.pi*np.fft.rfftfreq(size))
    u, v = rate/np.pi*(1-z), 1+z
    return sum(a*r*u/(u+r*v) for a, r in (
        (.01275*np.exp(-2239.1/t), oxygen),
        (.1068*np.exp(-3352/t), nitrogen),
        (1.84e-11*rate, rate)))


def _transfer(cells, delta, walls, air):
    distance = np.linalg.norm(delta, axis=1)[:, None]
    hits = abs(cells)
    low = (hits+(cells < 0))//2
    transfer = np.exp(-distance*air).astype(complex, copy=False)
    for axis, (left, right) in enumerate(walls):
        cosine = abs(delta[:, axis:axis+1])/distance
        if left is right:
            transfer *= reflection(cosine, left)**hits[:, axis:axis+1]
        else:
            n = low[:, axis:axis+1]
            transfer *= reflection(cosine, left)**n
            transfer *= reflection(cosine, right)**(hits[:, axis:axis+1]-n)
    return transfer


def cavity_paths(cells, delta, walls, air):
    """Each low/high face has its own admittance. Exclude geometric delay."""
    return np.fft.irfft(_transfer(cells, delta, walls, air), axis=1)


def floor_landings(size, start, delta):
    """Where each unfolded straight path from `start` meets the floor z = 0.

    Cavity coordinates, folded back into it. Returns the path of every
    landing and its (x, y).
    """
    size, start, delta = (np.asarray(v, float) for v in (size, start, delta))
    rows, points = [np.zeros(0, int)], [np.zeros((0, 2))]
    for i, d in enumerate(delta):
        if d[2] == 0:
            continue
        # Mirror images of the floor lie at even multiples of the height.
        ends = np.array([start[2], start[2]+d[2]])/(2*size[2])
        k = np.arange(np.ceil(ends.min()), np.floor(ends.max())+1)
        t = (2*size[2]*k-start[2])/d[2]
        t = t[(t > 0) & (t < 1)]
        p = np.mod(start[:2]+t[:, None]*d[:2], 2*size[:2])
        rows.append(np.full(len(t), i))
        points.append(np.where(p > size[:2], 2*size[:2]-p, p))
    return np.concatenate(rows), np.concatenate(points)


def patched_floor_paths(cells, start, delta, size, walls, air, area, admittance, mirrored=1.):
    """`cavity_paths` over a floor of another material inside a rectangle.

    `area` = (x0, x1, y0, y1) in the cavity. At each landing a path meets
    the material on which its centre ray falls. Surfaces with relief send
    part of the reflected energy in other directions: `mirrored` is the part
    of the pressure (one number, or one a frequency) that the mirror
    direction keeps at every hit outside the rectangle, which stays smooth.
    The rest is not in these paths; `relief_room.trace` follows it.
    """
    rows, points = floor_landings(size, start, delta)
    x0, x1, y0, y1 = area
    inside = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    on, off = (np.bincount(rows[s], minlength=len(cells))[:, None] for s in (inside, ~inside))
    if np.any((on+off)[:, 0] != (abs(cells[:, 2])+(cells[:, 2] < 0))//2):
        raise ValueError("Path geometry and wall counts disagree")
    floor, ceiling = walls[2]
    transfer = _transfer(cells, delta, [walls[0], walls[1], (np.zeros_like(floor), ceiling)], air)
    cosine = (abs(delta[:, 2])/np.linalg.norm(delta, axis=1))[:, None]
    transfer *= reflection(cosine, admittance)**on * reflection(cosine, floor)**off
    transfer *= mirrored**(abs(cells).sum(axis=1)[:, None]-on)
    return np.fft.irfft(transfer, axis=1)


class PathTable:
    """`patched_floor_paths` for very many images, some microseconds each.

    The logarithm of every wall's reflection is tabulated once over the
    angle of incidence. A path is then one sum and one exponential. The
    only approximation is the nearest tabulated cosine: the error of a
    reflection is at most y/(angles (mu+y)^2) for a wall of admittance y.
    """

    def __init__(self, size, start, walls, air, area, admittance, *, angles=1024):
        self.size, self.start, self.area = size, start, area
        self.air = np.asarray(air, "c8")
        self.angles = angles
        cosine = ((np.arange(angles)+.5)/angles)[:, None]

        def table(y):
            ratio = reflection(cosine, y)
            with np.errstate(divide="ignore"):
                return (np.maximum(np.log(abs(ratio)), -60)+1j*np.angle(ratio)).astype("c8")
        floor, ceiling = walls[2]
        self.rows = [table(y) for y in (*walls[0], *walls[1], floor, admittance, ceiling)]

    def __call__(self, cells, delta):
        distance = np.linalg.norm(delta, axis=1)
        at = np.minimum(self.angles-1, (abs(delta)/distance[:, None]*self.angles).astype(int))
        hits = abs(cells)
        low = (hits+(cells < 0))//2
        rows, points = floor_landings(self.size, self.start, delta)
        x0, x1, y0, y1 = self.area
        inside = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
        on = np.bincount(rows[inside], minlength=len(cells))
        if np.any(np.bincount(rows, minlength=len(cells)) != low[:, 2]):
            raise ValueError("Path geometry and wall counts disagree")
        high = hits-low
        counts = (low[:, 0], high[:, 0], low[:, 1], high[:, 1], low[:, 2]-on, on, high[:, 2])
        total = -distance.astype("f4")[:, None]*self.air
        for table, axis, n in zip(self.rows, (0, 0, 1, 1, 2, 2, 2), counts):
            some = np.flatnonzero(n)
            total[some] += n[some, None].astype("f4")*table[at[some, axis]]
        return fft.irfft(np.exp(total), axis=1)


def pressure_trains(cells, delta, channel, count, walls, air, rate, speed, *,
                    radius=1., pickup=None, block=256, interleaved=False,
                    range_gain=None, tail_limit=1.e-8, paths_of=None):
    """Continue outgoing spherical pressure samples to a receiver.

    Each ray selects a channel of the measured or simulated pressure
    boundary. A source at radius R already includes R/c of flight and
    1/R spreading. Use radius=None when the source was sampled at the
    receiver image itself. Boundary scattering and excess air loss are
    evaluated on the full ray in either case. Interleaved accumulation
    preserves the summation order of streaming, one-ray-at-a-time inputs.
    Supply either a capsule pickup or a complete range_gain (including
    spherical spreading), never both. The latter keeps the reduction
    order of precomputed image weights without applying spreading twice.

    `paths_of(cells, delta)` replaces `cavity_paths` where a wall is not
    one material all over, or where the images are very many (`PathTable`).

    Applicable to fan enclosures, machinery noise and outdoor test sources
    in baffled chambers. One-way specular radiation, no diffraction.
    """
    if not (count > 0 and block > 0 and rate > 0 and speed > 0
            and (radius is None or radius > 0) and len(air) > 1 and tail_limit > 0):
        raise ValueError("Invalid pressure boundary or clock")
    if range_gain is not None:
        range_gain = np.asarray(range_gain)
        if (pickup is not None or range_gain.shape != (len(cells),)
                or not np.isfinite(range_gain).all()):
            raise ValueError("Expected one complete gain per path")
    if not len(cells):
        return np.zeros((count, 1))
    channel = np.asarray(channel)
    if (channel.shape != (len(cells),) or not np.issubdtype(channel.dtype, np.integer)
            or np.any((channel < 0) | (channel >= count))):
        raise ValueError("Invalid pressure channel")
    distance = np.linalg.norm(delta, axis=1)
    if not np.all(np.isfinite(distance) & (distance > (radius or 0))):
        raise ValueError("Ray ends inside the pressure boundary")
    delay = np.zeros_like(distance) if radius is None else (distance-radius)*rate/speed
    memory = 2*(len(air)-1)
    response = np.zeros((count, int(delay.max())+memory+2))
    for first in range(0, len(cells), block):
        take = slice(first, first+block)
        h = (paths_of(cells[take], delta[take]) if paths_of
             else cavity_paths(cells[take], delta[take], walls, air))
        if pickup is not None:
            h *= pickup[take, None]
        if not np.isfinite(h).all() or abs(h[:, -16:]).max() > tail_limit:
            raise ValueError("Unresolved wall response")
        if range_gain is not None:
            h *= range_gain[take, None]
        t = delay[take]
        k = channel[take]
        if interleaved:
            for row, j, arrival, dist in zip(h, k, t, distance[take], strict=True):
                i = int(arrival)
                ratio = dist/radius if radius is not None and range_gain is None else 1.
                response[j, i:i+memory] += row * ((1-(arrival-i))/ratio)
                response[j, i+1:i+memory+1] += row * ((arrival-i)/ratio)
        else:
            if radius is not None and range_gain is None:
                h /= distance[take, None]/radius
            i = t.astype(int)
            u = (t-i)[:, None]
            at = i[:, None]+np.arange(memory)
            np.add.at(response, (k[:, None], at), h*(1-u))
            np.add.at(response, (k[:, None], at+1), h*u)
    return response


def receive_pressure(outgoing, transfer, direct=None, *, tail_limit=None, dtype=None):
    """Sum retarded pressures and any separately resolved direct path in Pa."""
    frames = len(outgoing[0])
    width = transfer.shape[1]-1 if tail_limit is not None else 0
    result = np.zeros(frames+width)
    for source, h in zip(outgoing, transfer, strict=True):
        if len(source) != frames:
            raise ValueError("Inconsistent boundary pressure clocks")
        result += oaconvolve(np.asarray(source, dtype=dtype), h)[:len(result)]
    if direct is not None:
        if len(direct) != frames:
            raise ValueError("Inconsistent direct pressure clock")
        result[:frames] += direct
    if width and np.max(abs(result[frames:])) > tail_limit:
        raise ValueError("Lengthen the release")
    return result[:frames]
