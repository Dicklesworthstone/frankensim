"""The two ends of one rigid body, heard in free space.

A panel solver commonly gives the pressure of a moving surface as if it sat in an infinite rigid wall. A loudspeaker
in its box, a motor housing with two covers, a short duct with a fan and a drum have no such wall. Low sound passes
round the body: each end is heard on every side at half the wall's pressure, and the two ends add or cancel. High
sound stays on its own side as the wall would have it.

This module turns the wall's pressures into the body's. The body is a cylinder of radius a and depth L that is
closed by two ends facing opposite ways. Diffraction is taken from the exact series for a rigid sphere of the same
surface, and so of the same average shadow, on which each end is a uniformly moving cap of the end's own area:

    p_free(d) = sum over ends of  Q(d) V(angle between d and the end's normal)

Q is the wall's far pressure referred to the end's own plane, and V the capped sphere's far pressure over that of a
uniform piston in a wall. V tends to 1/2 at low frequency in every direction; no number is adjusted. The distance at
which two opposed ends act as a dipole follows from the sphere and lies within 8 % of boundary-element solves of
four closed cylinders (test_free_body.py, which also measures the pressures against such solves).

Distances are counted from the body's centre for the free pressures and from each end for the wall's, and the sphere's
waves are taken as they are at that distance, so a listener may stand close: two radii from an end. Each end's own
pattern is its distant one, sampled in the directions the solver was asked for and interpolated by a polynomial in the
direction's components along the end. No claim: the load on the moving surface, which belongs to
the solver; scattering by anything but the body; a body whose ends are not parallel; a depth far from its radius.
"""
import numpy as np
from scipy import fft
from scipy.special import eval_legendre, j1, spherical_jn, spherical_yn

ORDER = 40
FADE = 2.8, 3.8         # in k a: above, an end is heard by the wall's law on its own side and not at all behind
WIDEST = 2.2            # k a sin(angle) up to which the wall piston's own pattern is divided out


class TwoEnds:
    def __init__(self, radius, depth, axis, speed):
        """`axis` points out of the first end; the second faces the other way. `speed` is that of sound [m/s]."""
        if not (radius > 0 and depth > 0 and speed > 0 and np.linalg.norm(axis) > 0):
            raise ValueError("a body needs a radius, a depth, an axis and a gas")
        self.radius, self.depth, self.speed = radius, depth, speed
        self.axis = np.asarray(axis, float)/np.linalg.norm(axis)
        across = np.cross(self.axis, np.eye(3)[np.argmin(np.abs(self.axis))])
        self.along = across/np.linalg.norm(across)
        self.over = np.cross(self.axis, self.along)
        self.sphere = np.sqrt(radius*(radius+depth)/2)
        self.rim = 1-radius**2/(2*self.sphere**2)        # cosine of the cap's half angle

    def cap(self, cosine, k, away=np.inf):
        """Pressure of a uniformly moving cap per volume flow, over that of the same small source in free space, in the
        direction `cosine` from the cap's axis and `away` metres from the body's centre."""
        z = np.maximum(np.asarray(k, float)*self.sphere, 1e-6)
        out = z*(away/self.sphere)
        total = np.zeros(z.shape, complex)
        for m in range(ORDER):
            below = eval_legendre(m-1, self.rim) if m else 1.
            share = (below-eval_legendre(m+1, self.rim))/(1-self.rim)
            with np.errstate(all="ignore"):
                slope = spherical_jn(m, z, True)-1j*spherical_yn(m, z, True)
                if np.isfinite(away):  # each spherical wave as it is at this distance, without the common spreading and delay
                    wave = (spherical_jn(m, out)-1j*spherical_yn(m, out))*out*np.exp(1j*out)
                else:
                    wave = 1j**(m+1)
                term = share*eval_legendre(m, cosine)*wave/slope/z**2
            total -= np.where(np.isfinite(term), term, 0)
        return total

    def wrap(self, cosine, frequency):
        """V: a distant listener's free pressure over the wall's, for an end whose normal makes an angle of this cosine with
        the listener's direction. The free one is referred to the body's centre, the wall's to the end's plane."""
        low, holds = self.round(cosine, frequency)
        k = 2*np.pi*np.asarray(frequency, float)/self.speed
        return low*holds+(np.exp(.5j*k*self.depth*cosine) if cosine > 0 else 0.)*(1-holds)

    def round(self, cosine, frequency, away=np.inf):
        """What passes round the body: the free pressure over the wall's far one, both without spreading and delay, `away`
        metres from the body's centre; and the share of it that holds. The rest keeps to the wall's law."""
        k = 2*np.pi*np.asarray(frequency, float)/self.speed
        # The series is smooth: a few hundred values carry it.
        grid = np.linspace(0, FADE[1]/self.radius, 400)
        x = np.minimum(grid*self.radius*np.sqrt(max(0., 1-cosine**2)), WIDEST)
        piston = np.where(x > 1e-6, 2*j1(x)/np.maximum(x, 1e-9), 1)
        low = self.cap(cosine, grid, away)/(2*piston)
        low = np.interp(k, grid, low.real)+1j*np.interp(k, grid, low.imag)
        share = np.clip((k*self.radius-FADE[0])/(FADE[1]-FADE[0]), 0, 1)
        return low, 1-share*share*(3-2*share)

    def _pattern(self, directions):
        u, v = directions @ self.along, directions @ self.over
        return np.column_stack([np.ones_like(u), u, v, u*u, u*v, v*v])

    def correction(self, pressures, rate, directions, distance):
        """What to add to the wall's pressures so that they become the body's.

        `pressures[:, i]` is the wall's pressure at `distance` times the unit vector `directions[i]` from the first
        end's middle; each point hears only the end it faces. Returns a function of a listener's position about the
        same origin, whose signal is in the wall solver's own time.
        """
        directions = np.asarray(directions, float)
        if pressures.shape[1] != len(directions):
            raise ValueError("one pressure per direction")
        n = fft.next_fast_len(len(pressures)+rate//10, real=True)
        frequency = np.fft.rfftfreq(n, 1/rate)
        kept = int(np.searchsorted(frequency, FADE[1]*self.speed/(2*np.pi*self.radius)))
        frequency = frequency[:kept]
        k = 2*np.pi*frequency/self.speed
        ends = []
        for sign, plane in ((1., 0.), (-1., -self.depth)):
            facing = np.flatnonzero(directions @ self.axis*sign > 0)
            if len(facing) < 8:
                raise ValueError("at least eight distant points must face each end")
            weights = np.linalg.pinv(self._pattern(directions[facing]))
            fit = np.zeros((weights.shape[0], kept), complex)
            for column, i in enumerate(facing):
                spectrum = fft.rfft(np.asarray(pressures[:, i], float), n)[:kept]
                fit += weights[:, column, None]*(spectrum*np.exp(-1j*k*plane*(directions[i] @ self.axis)))
            ends.append((sign, plane, fit))

        def change_at(place):
            place = np.asarray(place, float)
            centre = place+self.axis*self.depth/2
            away = np.linalg.norm(centre)
            if not (np.linalg.norm(place) >= 2*self.radius and away >= 2*self.sphere):
                raise ValueError("a listener inside the body's near field")
            d = centre/away
            heard = lambda r: np.exp(1j*k*(distance-r))*distance/r
            change = np.zeros(kept, complex)
            for sign, plane, fit in ends:
                low, holds = self.round(float(d @ self.axis)*sign, frequency, away)
                part = (self._pattern(d[None]) @ fit)[0]*low*heard(away)
                own = place-self.axis*plane
                if own @ self.axis*sign > 0:
                    r = np.linalg.norm(own)
                    part -= (self._pattern(own[None]/r) @ fit)[0]*heard(r)
                change += part*holds
            whole = np.zeros(n//2+1, complex)
            whole[:kept] = change
            return fft.irfft(whole, n)[:len(pressures)]
        return change_at
