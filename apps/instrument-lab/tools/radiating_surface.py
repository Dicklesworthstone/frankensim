"""Reduced exterior potential for a vibrating boundary in a homogeneous fluid.

All coordinates in metres, velocity flux integrated over outward-facing patches.
The unknown is minus the velocity potential. Interior poles generate harmonic
functions that decay at infinity. Green's identity gives their exterior energy
from a surface integral. Diagonalising against the surface Gram matrix gives
the static exterior Dirichlet-to-Neumann map H on this trace space.

Use the first-order outgoing approximation (H + d_t/c) u = v_n. This is exact
for the breathing mode of a sphere. For other shapes it interpolates between
potential flow and normal plane-wave impedance. It does not solve diffraction
at every frequency. Each impedance rho s / (lambda + s/c) is positive real.
"""
import numpy as np
from scipy import linalg, signal, special
from scipy.spatial.distance import cdist


def half_space_inertance(points, shares, density, wavenumber):
    """Resolved part of a baffled aperture's static end mass, kg/m⁴.

    The Neumann half-space Green function is twice the free-space
    inverse Laplacian at the plane. Integrate its Fourier symbol 2/k²
    over the ball |k| <= K. Angular integration leaves
    rho/pi² integral_0^K sinc(k r) dk for two planar point fluxes.
    The diagonal has the finite limit rho K/pi². Shares are signed
    volume flow per unit generalized flow, including mutual terms.
    """
    points, shares = np.asarray(points), np.asarray(shares)
    if not (np.isfinite(density) and density > 0 and np.isfinite(wavenumber) and wavenumber >= 0
            and shares.ndim == 1 and shares.size and points.shape == (shares.size, 2)
            and np.isfinite(points).all() and np.isfinite(shares).all()):
        raise ValueError("Invalid aperture geometry or fluid")
    r = cdist(points, points)
    integral = np.divide(special.sici(r*wavenumber)[0], r,
                         out=np.full_like(r, wavenumber), where=r > 0)
    return density/np.pi**2 * shares @ integral @ shares


class Exterior:
    def __init__(self, xyz, normals, poles, speed):
        area = np.linalg.norm(normals, axis=1)
        if not (speed > 0 and len(poles) and np.all(area > 0)):
            raise ValueError("Expected a positive wave speed, poles and nonempty patches")
        self.speed = speed
        self.normals = normals
        delta = xyz[:, None, :] - poles
        r = np.linalg.norm(delta, axis=2)
        if not np.all(r > 0):
            raise ValueError("An interior pole lies on the boundary")
        trace = 1/r
        derivative = np.einsum("ijk,ik->ij", delta, normals)/r**3
        energy = trace.T @ derivative
        gram = trace.T @ (area[:, None]*trace)
        self.values, basis = linalg.eigh((energy+energy.T)/2, gram)
        if not np.all(self.values > 0):
            raise ValueError("Unresolved exterior energy. Move poles farther inside.")
        self.trace = trace @ basis

    def added_mass(self, omega, flux, density):
        """Diagonal inertance at each mode's own frequency, per unit dry mass."""
        k = omega/self.speed
        h = self.values[:, None]
        return density*np.sum((self.trace.T @ flux)**2*h/(h*h+k*k), axis=0)

    def mass_form(self, omega, flux, density):
        """Polarize the energy of the common exterior potential.

        Each column is a unit modal velocity at its own frequency.
        Freeze those spatial responses for one real Ritz solve. The
        Gram form preserves cross inertia even for degenerate modes.
        This is an approximation away from equal frequencies.
        """
        h = self.values[:, None]
        field = (self.trace.T @ flux)*np.sqrt(density*h)/(h+1j*omega/self.speed)
        return (field.conj().T @ field).real

    def far_field(self, omega, projection, direction, coupling, delays, step):
        """Double layer in the exp(+i omega t) convention, common delay removed by caller."""
        source = delays(projection, self.normals @ direction, self.trace)
        phase = np.exp(-1j*step*np.outer(np.arange(len(source)), omega))
        ik = 1j*omega/self.speed
        return np.sum((source.T @ phase)*coupling * (ik/(self.values[:, None]+ik)), axis=0)

    def impulse(self, samples, gain, direction, inverse_radius, flux, delays, rate):
        """Retarded pressure double layer, before the modal acceleration solve.

        d_n G = (n dot ray)(1/r + s/c)G. Divide by (lambda + s/c)
        into an instantaneous term and one decaying state per spatial trace.
        Trapezoidal integration keeps the decay passive at any sample rate.
        """
        projected = np.sum(self.normals*direction, axis=1)*gain
        instant = delays(samples, projected, self.trace)
        near = delays(samples, projected*inverse_radius, self.trace)
        h = self.values
        poles = (2*rate-self.speed*h)/(2*rate+self.speed*h)
        tail = int(np.ceil(np.log(1e-10)/np.log(np.max(abs(poles)))))
        if tail > rate:
            raise ValueError("Exterior decay exceeds one second")
        response = np.pad(instant, ((0, tail), (0, 0)))
        for j, pole in enumerate(poles):
            drive = np.pad(near[:, j]-h[j]*instant[:, j], (0, tail))
            b = self.speed/(2*rate+self.speed*h[j])
            response[:, j] += signal.lfilter([b, b], [1., -pole], drive)
        return response @ (self.trace.T @ flux)
