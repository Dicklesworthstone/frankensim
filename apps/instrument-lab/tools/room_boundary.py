"""Specular propagation in rectangular cavities with locally reacting walls."""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq


def image_sites(size, site, order, *, origin=0, lexicographic=False):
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
    indexing = "ij" if lexicographic else "xy"
    cells = np.stack(np.meshgrid(axis, axis, axis, indexing=indexing), -1).reshape(-1, 3)
    cells = cells[abs(cells).sum(axis=1) <= order]
    if lexicographic:
        positions = (cells+cells%2)*size + np.where(cells%2, -point, point)
    else:
        positions = cells*size + np.where(cells%2, size-point, point)
    return cells, positions-origin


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


def lined_paths(cells, delta, floor, wall, panel, fraction):
    """Pressure impulse of each path, excluding free flight.

    Each bottom hit sees the unlined floor. Elsewhere, small adjoining
    areas experience the same pressure and their normal flows add.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid panel coverage")
    admittance = (1-fraction)*wall + fraction*panel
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


def cavity_paths(cells, delta, walls, air):
    """Each low/high face has its own admittance. Exclude geometric delay."""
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
    return np.fft.irfft(transfer, axis=1)
