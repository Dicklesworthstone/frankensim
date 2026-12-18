"""Specular propagation in rectangular cavities with locally reacting walls."""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq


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
    mu = abs(delta)/np.linalg.norm(delta, axis=1)[:, None]
    hits = abs(cells)
    bottom = (hits[:, 2]+(cells[:, 2] < 0))//2
    hits[:, 2] -= bottom
    transfer = (reflection(mu[:, 2], floor)**bottom)[:, None].astype(complex)
    for cosine, count in zip(mu.T, hits.T):
        transfer = transfer * reflection(cosine[:, None], admittance)**count[:, None]
    return np.fft.irfft(transfer, axis=1)
