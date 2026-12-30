"""Sound of thin hard walls that stand open in air while part of them vibrates.

A machine guard, an equipment cabinet with its door ajar and a fan in a
short duct all radiate from both faces of thin walls, and the sound of one
face reaches the other round the free edges. `BaffledSurface` cannot say
that: its source sits in an endless wall. Here every flat rectangular panel
carries one unknown, the pressure difference between its two faces, and the
air at every panel moves with the panel. Walls may meet three at a line, so
partitions and shelves are allowed.

The difference is constant on a panel. The static part of the kernel is
exact, the rest is integrated numerically, so panels must stay well under a
wavelength: compare two panel sizes before using a result. The walls do not
yield to the sound, and there is no loss in the air.
Phases follow exp(i w t). `fs_bem`'s open screens solve the same problem
with a continuous difference on triangles, but refuse walls that branch.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

GAUSS = (-3**-.5, 3**-.5)


class ThinWalls:
    """Rectangles given by centre and two half edges (rows of x, y, z in metres).

    The positive side is that of `half_u` x `half_v`. The rows of the large
    tables are shared among `threads`; the result does not depend on it.
    """
    def __init__(self, centre, half_u, half_v, *, dtype=np.float64, threads=1):
        c, u, v = (np.asarray(a, float) for a in (centre, half_u, half_v))
        if not (c.ndim == 2 and c.shape == u.shape == v.shape and c.shape[1:] == (3,) and len(c)
                and np.isfinite([c, u, v]).all()):
            raise ValueError("Expected matching finite rows of three coordinates")
        cross = np.cross(u, v)
        size = np.linalg.norm(cross, axis=1)
        square = np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)
        if not np.all(size > (1-1e-9)*square) or not np.all(square > 0):
            raise ValueError("Expected rectangular panels")
        self.centre, self.half_u, self.half_v = c, u, v
        self.normal, self.area = cross/size[:, None], 4*size
        if cKDTree(c).query_pairs(1e-9):
            raise ValueError("Two panels share one place")
        self.dtype, self.threads = np.dtype(dtype), threads

    def _by_rows(self, work, count, step=64):
        with ThreadPoolExecutor(self.threads) as pool:
            for _ in pool.map(work, (slice(a, min(a+step, count)) for a in range(0, count, step))):
                pass

    @cached_property
    def _geometry(self):
        """The parts of the matrix that no frequency changes."""
        c, u, v, dtype = self.centre, self.half_u, self.half_v, self.dtype
        distance = np.linalg.norm(c[:, None]-c[None], axis=2)
        corners = [c-u-v, c+u-v, c+u+v, c-u+v]
        # The normal derivative of a constant dipole layer is a line integral
        # round its rim plus k^2 times a single layer.
        static, edges = np.zeros(distance.shape), []
        for a, b in zip(corners, corners[1:]+corners[:1]):
            p, q = c[:, None]-a[None], c[:, None]-b[None]
            lp, lq = np.linalg.norm(p, axis=2), np.linalg.norm(q, axis=2)
            turn = (np.cross(p, q)*self.normal[:, None]).sum(2)
            static -= turn*(lp+lq)/(lp*lq*(lp*lq+(p*q).sum(2)))/(4*np.pi)
            for g in GAUSS:
                r = c[:, None]-((a+b)/2+g*(b-a)/2)[None]
                d = np.linalg.norm(r, axis=2)
                turn = (np.cross(r, ((b-a)/2)[None])*self.normal[:, None]).sum(2)
                edges.append((d.astype(dtype), (turn/(4*np.pi*d**3)).astype(dtype)))
        layer = np.zeros(distance.shape)
        for s in (-.75, -.25, .25, .75):
            for t in (-.75, -.25, .25, .75):
                layer += 1/np.linalg.norm(c[:, None]-(c+s*u+t*v)[None], axis=2)/16
        facing = self.normal@self.normal.T*self.area/(4*np.pi)
        inverse = np.divide(1, distance, out=np.zeros_like(distance), where=distance > 0)
        return *(m.astype(dtype) for m in (static, facing*layer, facing, distance, inverse)), edges

    def matrix(self, k):
        """Normal pressure gradient at each panel per unit pressure difference of each panel (1/m)."""
        if not (k > 0 and np.isfinite(k)):
            raise ValueError("Expected a positive wavenumber")
        k = self.dtype.type(k)
        static, layer, facing, distance, inverse, edges = self._geometry
        out = np.empty(static.shape, np.result_type(self.dtype, np.complex64))

        def fill(s):
            real, imag = static[s]+k*k*layer[s], np.zeros_like(static[s])
            for d, turn in edges:
                x = k*d[s]
                cos, sin = np.cos(x), np.sin(x)
                real += (cos+x*sin-1)*turn[s]
                imag += (x*cos-sin)*turn[s]
            x = k*distance[s]
            wave = -np.sin(x)*inverse[s]
            own = np.arange(s.start, s.stop)
            wave[own-s.start, own] = -k
            real += k*k*facing[s]*(np.cos(x)-1)*inverse[s]
            imag += k*k*facing[s]*wave
            out[s].real, out[s].imag = real, imag
        self._by_rows(fill, len(out))
        return out

    def field(self, k, points):
        """Pressure at each point per unit pressure difference of each panel."""
        points = np.asarray(points, float)
        out = np.zeros((len(points), len(self.area)), np.result_type(self.dtype, np.complex64))

        def fill(rows):
            x = points[rows]
            for s in (-.5, .5):
                for t in (-.5, .5):
                    r = x[:, None]-(self.centre+s*self.half_u+t*self.half_v)
                    d = np.sqrt((r*r).sum(2))
                    if not np.all(d > 0):
                        raise ValueError("Receiver on a panel")
                    share = np.einsum("ijk,jk->ij", r, self.normal)*self.area/(16*np.pi*d**3)
                    x1 = k*d
                    turn = np.remainder(x1, 2*np.pi).astype(self.dtype)
                    cos, sin = np.cos(turn), np.sin(turn)
                    out[rows].real += share*(cos+x1*sin)
                    out[rows].imag += share*(x1*cos-sin)
        self._by_rows(fill, len(points))
        return out

    def difference(self, k, acceleration, density):
        """Pressure on the positive face less that on the negative face (Pa).

        The air pushes back on a panel with minus this difference times its area.
        """
        return np.linalg.solve(self.matrix(k), -density*np.asarray(acceleration, self.dtype))

    def response(self, k, points, motion, density):
        """Pressure at each point (rows) per unit acceleration of each shape (columns of `motion`).

        `motion` holds the normal accelerations of the first panels. The
        walls after them stand still.
        """
        n = len(motion)
        if n > len(self.area):
            raise ValueError("More moving panels than panels")
        motion, rows = np.asarray(motion, self.dtype), self.field(k, points)
        if len(rows) > motion.shape[1]:
            whole = np.zeros((len(self.area), motion.shape[1]), motion.dtype)
            whole[:n] = motion
            return rows@self.difference(k, whole, density).astype(rows.dtype)
        return -density*(np.linalg.solve(self.matrix(k).T, rows.T).T[:, :n]@motion)
