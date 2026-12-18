"""Specular propagation in rectangular cavities with local resistive walls."""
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
