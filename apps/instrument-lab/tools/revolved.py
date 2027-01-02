"""Offline pressure port of an elastic shell of revolution, in SI units.

Axisymmetric reduction from the trumpet study's revolved.py. Straight conical
elements have axial and radial displacement and normal rotation at both ends.
Useful for a pressure vessel, a nozzle and a speaker cone. This supplies the
wall records for fs-duct, which owns the motion and gas exchange in time.
"""

import numpy as np
from scipy.linalg import eigh


def shell(x, r, thickness, young, nu, density, *, bead=0):
    """Mid-surface stations, isotropic metal, optional round wire of diameter bead.

    Return elastic stiffness, consistent mass and the volume swept out of
    each frustum per unit nodal motion. The transpose of the last maps
    pressure to force by virtual work. One-point strain integration avoids
    artificial shear and membrane stiffness in the thin-wall limit.
    """
    x, r = np.asarray(x), np.asarray(r)
    t = np.broadcast_to(thickness, len(x) - 1)
    if not (x.ndim == 1 and r.shape == x.shape and len(x) >= 2
            and np.isfinite([*x, *r, *t, young, nu, density, bead]).all()
            and np.all(r > 0) and np.all(t > 0)
            and -1 < nu < .5 and young > 0 and density > 0 and bead >= 0):
        raise ValueError("Invalid mid-surface, wall or metal")
    size = 3 * len(x)
    stiffness = np.zeros((size, size))
    mass = np.zeros_like(stiffness)
    sweep = np.zeros((len(t), size))
    pair = np.array([[2., 1.], [1., 2.]]) / 6
    plane = young * np.array([[1., nu], [nu, 1.]]) / (1 - nu**2)
    for i, (dx, dr, h) in enumerate(zip(np.diff(x), np.diff(r), t)):
        length = np.hypot(dx, dr)
        if not length:
            raise ValueError("Zero meridian length")
        c, s = dx / length, dr / length
        radius = (r[i] + r[i + 1]) / 2
        area = 2 * np.pi * radius * length
        # Rows are tangent stretch, hoop stretch, both curvatures, shear.
        d = np.zeros((5, 6))
        for end, sign in enumerate((-1., 1.)):
            u, w, b = 3 * end + np.arange(3)
            d[0, u], d[0, w] = sign * c / length, sign * s / length
            d[1, w] = .5 / radius
            d[2, b] = sign / length
            d[3, b] = .5 * s / radius
            d[4, u], d[4, w], d[4, b] = -sign * s / length, sign * c / length, -.5
            sweep[i, 3 * i + u] = -np.pi * radius * dr
            sweep[i, 3 * i + w] = np.pi * radius * dx
        law = np.zeros((5, 5))
        law[:2, :2] = h * plane
        law[2:4, 2:4] = h**3 / 12 * plane
        law[4, 4] = (5 / 6) * young * h / (2 * (1 + nu))
        j = slice(3 * i, 3 * i + 6)
        stiffness[j, j] += area * d.T @ law @ d
        mass[j, j] += area * density * np.kron(pair, np.diag([h, h, h**3 / 12]))
    if bead:
        area, inertia = np.pi * bead**2 / 4, np.pi * bead**4 / 64
        mass[-3:, -3:] += 2 * np.pi * r[-1] * density * np.diag([area, area, inertia])
        stiffness[-2:, -2:] += 2 * np.pi * young / r[-1] * np.diag([area, inertia])
    return stiffness, mass, sweep


def modes(stiffness, mass, cutoff, *, held=(), springs=()):
    """Frequencies (Hz) and mass-normalized shapes. Each spring is (DOF, stiffness)."""
    a = stiffness.copy()
    for i, k in springs:
        a[i, i] += k
    free = np.setdiff1d(np.arange(len(a)), held)
    select = np.ix_(free, free)
    values, vec = eigh(a[select], mass[select], subset_by_value=(-1.e6, (2 * np.pi * cutoff)**2))
    shapes = np.zeros((len(a), len(values)))
    shapes[free] = vec
    return np.sqrt(np.maximum(values, 0)) / (2 * np.pi), shapes
