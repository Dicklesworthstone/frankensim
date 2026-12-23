"""Offline finite-screen extension of the fs-couple baffled pressure integral.

For a vibrating machine cover, an enclosure hatch or a pressure test panel,
the signed normal velocities on a plane drive both acoustic half spaces.
Include the direct image and one specular bounce off an optional rigid
screen for each unfolded room receiver, and optional first-order edge
diffraction to selected images. No scattering back onto the structure
or fit to the sound. The native free-space pressure
from fs_couple::baffled_pressure remains an independent check.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import fft, sparse

from edge_diffraction import diffracted
from room_boundary import cavity_paths, patched_floor_paths, receiver_images


def compact_disk(acceleration, radius, density):
    """Pressure times distance (Pa m) of a uniformly moving baffled disk.

    A single flight time represents the disk when its acoustic extent
    is small. Use the surface integral to resolve relative delays.
    """
    if not (radius > 0 and density > 0 and np.isfinite([radius, density]).all()):
        raise ValueError("Invalid radiator or medium")
    return acceleration * density * radius**2 / 2


@dataclass(frozen=True)
class Screen:
    """A plane inclined about a line parallel to y in the surface frame.

    The two profile columns are longitudinal station (m) and width (m)
    measured along the sloping plane. The source is on the negative side.
    """
    hinge: np.ndarray
    angle: float
    profile: np.ndarray

    @property
    def normal(self):
        return np.array([-np.sin(self.angle), 0., np.cos(self.angle)])

    def outline(self):
        """Closed perimeter, counterclockwise when seen from +normal."""
        uv = np.vstack(([0., self.profile[0, 0]], self.profile[:, ::-1],
                        [0., self.profile[-1, 0]], [0., self.profile[0, 0]]))
        frame = [[np.cos(self.angle), 0., np.sin(self.angle)], [0., 1., 0.]]
        return self.hinge + uv @ frame

    def intercept(self, surface, p):
        signed = (p-self.hinge) @ self.normal
        if signed <= 0.:
            return None
        u = surface.clearance/(surface.clearance-signed)
        y = surface.y + u*(p[1]-surface.y) - self.hinge[1]
        x = (surface.x-self.hinge[0]+u*(p[0]-surface.x))/np.cos(self.angle)
        width = np.interp(y, self.profile[:, 0], self.profile[:, 1])
        # Half weight on a shadow boundary is paired with the symmetric
        # limit in diffracted(). Corners are outside the wedge approximation.
        gap = np.minimum.reduce((x, width-x, y-self.profile[0, 0], self.profile[-1, 0]-y))
        return np.where(abs(gap) <= 16*np.finfo(float).eps, .5, gap > 0.)


def image_paths(size, origin, mic, centre, order, walls, gas, screen, floor=None):
    """Each ray carries its own complex wall and air impulse response.

    `floor` = (rectangle, admittance) lays another material on part of the
    enclosure's floor.
    """
    origin = np.asarray(origin)
    cells, points = receiver_images(size, origin, origin+mic, order)
    rank = np.argsort(np.linalg.norm(points-centre, axis=1))
    cells, points = cells[rank], points[rank]
    for reflected in ((False, True) if screen is not None else (False,)):
        source, sites, contacts = centre, points, cells
        if reflected:
            hinge, normal = screen.hinge, screen.normal
            flip = np.eye(3)-2*np.outer(normal, normal)
            below = (points-hinge)@normal < 0
            sites, contacts = points[below], cells[below]
            source = hinge + (centre-hinge)@flip
        # Wall incidence and atmospheric loss use the centre ray. Phase,
        # shadowing and spreading use every surface quadrature point.
        delta = sites-source
        for i in range(0, len(sites), 96):
            s = slice(i, i+96)
            if floor is None:
                filt = cavity_paths(contacts[s], delta[s], walls, gas)
            else:
                filt = patched_floor_paths(contacts[s], origin+source, delta[s], size, walls, gas, *floor)
            if not np.isfinite(filt).all() or abs(filt[:, -16:]).max() > 1.e-7:
                raise ValueError("Wave memory exceeds transform")
            for p, h in zip(sites[s], filt, strict=True):
                yield hinge+(p-hinge)@flip if reflected else p, reflected, h


@lru_cache(maxsize=16)
def cardinal(sub):
    # The delay bin is one of 'sub' fractional phases. Keep unit response
    # at DC. Relative time zero is at tap 12.
    x = np.arange(-12,13)[None,:]-np.arange(sub)[:,None]/sub
    sinc = np.sinc(x) * np.kaiser(25,8.)[None,:]
    return sinc / np.sum(sinc,axis=1,keepdims=True)


class BaffledSurface:
    """Quadrature rows [x, y, z, area, normal mode shapes...] in SI units.

    The surface frame has normal +z. The baffle plane passes through centre.
    """
    def __init__(self, surface, rho, c, rate, *, centre, screen=None):
        if not (min(rho, c, rate) > 0 and np.isfinite([rho, c, rate]).all()
                and surface.ndim == 2 and len(surface) and surface.shape[1] > 4
                and np.isfinite(surface).all() and np.all(surface[:, 3] >= 0)):
            raise ValueError("Invalid surface, clock or medium")
        self.rho = rho
        self.rate = rate
        self.centre = np.asarray(centre)
        if self.centre.shape != (3,) or not np.isfinite(self.centre).all():
            raise ValueError("Expected a finite point on the baffle plane")
        self.screen = screen
        self.c = c
        self.x,self.y,self.z = np.ascontiguousarray(surface[:,:3].T,dtype=float)
        self.area = np.asarray(surface[:,3],float)
        self.shapes = np.ascontiguousarray(surface[:,4:],dtype=float)
        self.cols = np.arange(len(self.area),dtype="i")
        if screen is not None:
            n = screen.normal
            self.clearance = (self.x-screen.hinge[0])*n[0]+(self.z-screen.hinge[2])*n[2]

    def distances(self, p):
        """Free-space distances from every quadrature point to the observer."""
        d = np.sqrt((self.x-p[0])**2+(self.y-p[1])**2+(self.z-p[2])**2)
        if not np.all(np.isfinite(d) & (d > 0)):
            raise ValueError("Invalid ray length")
        return d

    def side(self, point):
        return 1 if point[2] > self.centre[2] else -1

    def harmonic_receiver(self, point):
        """Outgoing pressure per generalized acceleration, exp(iωt).

        The returned callable evaluates a batch of frequencies against every
        shape, or one frequency per shape for a time integrator's modal ports.
        This is direct radiation without a secondary screen or wall images.
        """
        distance = self.distances(point)
        side = self.side(point)
        if np.all(self.area == self.area[0]):
            scale = side*self.rho*self.area[0]/(2*np.pi)
            shapes = self.shapes
        else:
            scale = side*self.rho/(2*np.pi)
            shapes = self.area[:, None]*self.shapes

        def project(w, *, diagonal=False):
            if w.ndim != 2 or w.shape[1] != 1:
                raise ValueError("Expected a column of angular frequencies")
            field = np.exp(-1j*w*distance/self.c)/distance
            if diagonal:
                if len(w) > shapes.shape[1]:
                    raise ValueError("More frequencies than modes")
                return scale*(field*shapes[:, :len(w)].T).sum(axis=1)
            return scale*(field@shapes)
        return project

    def cell_load(self, step):
        """One-pole pressure load of a uniform square mesh in a fluid.

        Use one independent radiating cell per site. The high-frequency
        specific resistance tends to rho*c. The pole is the local time-domain
        sheet approximation. Resolve non-local radiation separately.
        """
        if not (step > 0 and np.isfinite(step) and np.allclose(
                self.area, step**2, rtol=1e-12, atol=0)):
            raise ValueError("Local load requires equal square cells")
        drag = self.rho*self.c*step*step * (self.shapes**2).sum(axis=0)
        return drag, np.sqrt(2*np.pi)*self.c/step

    def add_acceleration(self, p, kernel):
        """Accumulate direct pressure per m/s² for each normal shape.

        Linear time interpolation preserves the integral and the first
        time moment of each retarded source. Rows of kernel are samples,
        columns are independent acceleration ports. Successive patches
        may carry opposite sign. The baffle separates the two half spaces.
        """
        d = self.distances(p)
        delay = d * self.rate / self.c
        if (kernel.ndim != 2 or kernel.shape[1] != self.shapes.shape[1]
                or not np.isfinite(delay).all() or np.max(delay) >= len(kernel)-1):
            raise ValueError("Insufficient space for all acoustic arrivals")
        lower = delay.astype(int)
        sign = self.side(p)
        weight = sign * self.rho * self.area / (2*np.pi*d)
        for offset in (0, 1):
            k = lower + offset
            np.add.at(kernel, k, self.shapes * (weight * (1-abs(delay-k)))[:, None])

    def ray(self, p, reflected, *, sub=16, free=False):
        hit = None if free or self.screen is None else self.screen.intercept(self, p)
        if reflected and (hit is None or not hit.any()):
            return None
        if not reflected and hit is not None and np.all(hit == 1.):
            return None
        d = self.distances(p)
        scale = self.side(p)*self.rho/(2*np.pi)
        weight = self.area*scale/d
        if hit is not None:
            weight *= hit if reflected else (1.-hit)
        delays = np.rint(d*(self.rate*sub/self.c)).astype("i")
        start = int(delays.min()//sub)
        if start < 12:
            raise ValueError("Flight shorter than the fractional-delay stencil")
        width = int(delays.max()//sub-start+1)
        # Factor the integral into a signed area sum at each delay
        # and a shared band-limited interpolation of those delayed sources.
        transfer = sparse.csr_matrix((weight,(delays-start*sub,self.cols)),
                                     shape=(width*sub,len(self.area)))
        grouped = (transfer@self.shapes).reshape(width,sub,-1)
        h = np.zeros((width+24,self.shapes.shape[1]))
        for j,col in enumerate(cardinal(sub).T):
            h[j:j+width] += col@grouped
        return start-12,h

    def free_space(self, mic):
        """Unscreened integral for comparison against a native direct probe."""
        start, m = self.ray(np.asarray(mic), False, free=True, sub=256)
        return np.pad(m, ((start, 0), (0, 0))), 1

    def edge_ray(self, p, *, sub=2):
        """First-order screen pressure per unit modal acceleration.

        Each edge is illuminated by the upper side, even for a ray
        leaving the screen toward a receiver image below the baffle.
        """
        outline = self.screen.outline()
        sources = np.column_stack((self.x, self.y, self.z))
        if np.any(outline[:, 2] <= self.centre[2]) or np.any(self.clearance >= 0):
            raise ValueError("Expected a screen above the radiating surface")
        step = self.c/(sub*self.rate)
        width = np.linalg.norm(np.ptp(np.vstack((sources, outline)), axis=0))
        last = width + np.linalg.norm(outline-p, axis=1).max()
        size = int(np.ceil(last/(sub*step))) + 1
        bins = np.zeros((size*sub, self.shapes.shape[1]))
        for lo in range(0, len(sources), 384):
            s = slice(lo, lo+384)
            index, rows = diffracted(sources[s], p, outline, self.screen.normal, step)
            weight = self.area[s]*(self.rho/(2*np.pi))
            bins[index:index+rows.shape[1]] += rows.T @ (weight[:, None]*self.shapes[s])
        if np.any(bins[:12*sub]):
            raise ValueError("Flight shorter than the fractional-delay stencil")
        h = np.zeros((size+24, bins.shape[1]))
        grouped = bins.reshape(size, sub, -1)
        for j, col in enumerate(cardinal(sub).T):
            h[j:j+size] += col@grouped
        return 0, h[12:]

    def response(self, mic, dimensions, origin, order, walls, gas, *, edge_cells=(), floor=None):
        result = np.zeros((2048, self.shapes.shape[1]))
        count = 0

        def arrivals():
            paths = image_paths(dimensions, origin, mic, self.centre, order, walls, gas, self.screen, floor)
            for p, refl, h in paths:
                ray = self.ray(p, refl, sub=32 if np.linalg.norm(p-self.centre) < 15 else 8)
                if ray is not None:
                    yield *ray, h
            if not edge_cells:
                return
            path = self.screen.outline()
            lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
            mid = np.average(.5*(path[:-1]+path[1:]), axis=0, weights=lengths)
            cells, sites = receiver_images(dimensions, origin, np.asarray(origin)+mic, order)
            for cell, p in zip(cells, sites, strict=True):
                if tuple(cell) in edge_cells:
                    # As for image paths, only the wall angle and air
                    # absorption use a central ray. Include both legs.
                    d = p-mid
                    if floor is None:
                        d *= 1 + np.linalg.norm(mid-self.centre)/np.linalg.norm(d)
                        h = cavity_paths(cell[None], d[None], walls, gas)[0]
                    else:
                        # The leg from the edge decides where the ray lands.
                        # Leave out the air loss of the short leg before it.
                        h = patched_floor_paths(cell[None], np.asarray(origin)+mid, d[None],
                                                dimensions, walls, gas, *floor)[0]
                    yield *self.edge_ray(p), h

        for offset, m, h in arrivals():
            size = len(m)+len(h)-1
            n = fft.next_fast_len(size,real=True)
            transfer = fft.rfft(m,n,axis=0)*fft.rfft(h,n)[:,None]
            if offset+size>len(result):
                result = np.pad(result,((0,offset+size-len(result)+4096),(0,0)))
            result[offset:offset+size] += fft.irfft(transfer,n,axis=0)[:size]
            count += 1
        nonzero = np.flatnonzero(np.any(result != 0, axis=1))
        length = nonzero[-1]+1 if len(nonzero) else 1
        return result[:length], count


def observe(velocity, kernels, rate):
    """Return pressure in Pa from signed modal velocity, using overlap-save.

    The symmetric differentiator has the native probe's numerical delay
    of 80 samples. All channels share that delay and the source transform.
    """
    h = np.arange(-64,65)
    deriv = np.zeros(len(h))
    nz = h != 0
    deriv[nz] = rate * (-1.)**h[nz] / h[nz]
    deriv *= np.kaiser(len(h),9.)
    support = max(map(len,kernels))+len(h)+16
    n = 2**max(14,int(np.ceil(np.log2(2*support))))
    block = n - support
    w = fft.rfft(np.pad(deriv,(16,0)),n).astype(np.complex64)
    transfers = [fft.rfft(k.astype(np.float32),n,axis=0)*w[:,None] for k in kernels]
    out = np.empty((len(velocity),len(kernels)),np.float32)
    y = np.zeros((n,velocity.shape[1]),np.float32)
    for i in range(0,len(out),block):
        j = min(i+block,len(out))
        y.fill(0)
        lo = max(0,i-support)
        y[support+lo-i:support+j-i] = velocity[lo:j]
        f = fft.rfft(y,axis=0)
        for k,g in enumerate(transfers):
            spectrum = np.einsum("ij,ij->i",f,g)
            out[i:j,k] = fft.irfft(spectrum,n)[support:support+j-i]
    return out
