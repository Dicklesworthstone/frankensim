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
from scipy import linalg, signal, sparse, special
from enclosed_fluid import AIR
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def disk_rings(centre, radius, area_fractions, weights, circumferential):
    """Area quadrature on a circular piston in the xy plane.

    The integration coordinate is enclosed area divided by total area.
    The caller supplies its radial nodes and weights so equal-area rings
    and Gaussian integration use the same angular geometry.
    """
    centre = np.asarray(centre)
    fractions, weights = np.asarray(area_fractions), np.asarray(weights)
    if not (centre.shape == (3,) and np.isfinite(centre).all()
            and np.isfinite(radius) and radius > 0 and circumferential >= 3
            and fractions.ndim == 1 and fractions.size and fractions.shape == weights.shape
            and np.all((0 <= fractions) & (fractions <= 1))
            and np.all(weights >= 0) and np.isclose(weights.sum(), 1)):
        raise ValueError("Invalid aperture quadrature")
    theta = np.pi*np.arange(circumferential)/(circumferential/2)
    directions = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    xy = centre[:2] + np.sqrt(fractions)[:, None, None]*radius*directions
    shares = np.repeat(weights/len(theta), len(theta))
    return np.column_stack((xy.reshape(-1, 2), np.full(len(shares), centre[2]))), shares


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


def components(source):
    """Material, gauge, coordinates, directors and boundary flags in shell-assembly.v1."""
    rows = iter(source.decode().splitlines())
    for line in rows:
        row = line.split()
        if row and row[0] == "component":
            regions, count, faces = map(int, row[4:7])
            for _ in range(regions):
                next(rows)
            nodes = np.array([next(rows).split()[1:] for _ in range(count)], float)
            tri = np.array([next(rows).split()[1:4] for _ in range(faces)], int)
            yield row[1], row[2], float(row[3]), nodes, tri, row[7] == "1"


def geometry(source):
    for name, _, _, nodes, tri, outside in components(source):
        yield name, nodes, tri, outside


def patches(nodes, tri):
    """Nodal quadrature of the outward area vector on each linear triangle."""
    a, b, c = nodes[tri, :3].transpose(1, 0, 2)
    share = np.cross(b-a, c-a)/6
    sign = np.sign(np.sum(share*nodes[tri[:, 0], 3:], axis=1))
    normal = np.zeros_like(nodes[:, :3])
    for indices in tri.T:
        np.add.at(normal, indices, sign[:, None]*share)
    return normal


def patch_fluxes(geometry, flux):
    """Pair outward mesh components with the matching flux rows in order.

    A following aperture quadrature can occupy the rest of the array.
    Interior parts have no radiating degrees of freedom in this table.
    """
    offset = 0
    for name, nodes, triangles, outside in geometry:
        if outside:
            end = offset+len(nodes)
            if end > len(flux):
                raise ValueError("Incomplete boundary flux")
            yield name, nodes, triangles, flux[offset:end]
            offset = end


def normal_modes(parts, *, repeated=False):
    """Reconstruct normal speed per modal speed at coincident mesh nodes.

    A local port represents the integrated volume flow. Sum the signed
    flux and oriented area vectors across a material seam before dividing.
    Return distinct sites in traversal order, or the original indexing
    for a renderer that needs both sides. Disconnected surfaces that
    happen to touch should be passed as separate groups.
    """
    rows = np.vstack([np.column_stack((nodes[:, :3], patches(nodes, triangles), flux))
                      for nodes, triangles, flux in parts])
    _, first, index = np.unique(rows[:, :3], axis=0, return_index=True, return_inverse=True)
    index = index.ravel()
    totals = np.zeros((len(first), rows.shape[1]-3))
    np.add.at(totals, index, rows[:, 3:])
    area = np.linalg.norm(totals[:, :3], axis=1)
    if not np.all(area > 0) or not np.isfinite(totals).all():
        raise ValueError("Degenerate boundary patch")
    return (totals[:, 3:]/area[:, None])[index if repeated else np.argsort(first)]


def integrated_flows(groups, apertures, flux, neck):
    """Integrate surface and opening flows over a shared modal basis."""
    fields = {}
    count = 0
    for label, part in groups:
        fields.setdefault(label, np.zeros(flux.shape[1]))
        fields[label] += part.sum(axis=0)
        count += len(part)
    vents = []
    for points, weights in apertures:
        centre = np.average(points, axis=0, weights=weights)
        flow = flux[count:count+len(points)].sum(axis=0)
        vents.append((centre, flow))
        count += len(points)
    if count != len(flux):
        raise ValueError("Boundary quadrature does not match the modes")
    np.testing.assert_allclose(np.sum([f for _, f in vents], axis=0), neck, atol=1e-12)
    np.testing.assert_allclose(sum(fields.values())+neck, flux.sum(axis=0), atol=1e-12)
    return fields, vents


def radiated_power(mean_square, resistance, damping):
    """Diagonal outgoing power in W per mode and its angular distribution.

    Resistance has one row per equal-solid-angle direction. Mean square
    refers to the modal speeds for those same mass-normalized modes.
    """
    mean = resistance.mean(axis=0)
    if (mean_square.ndim != 2 or mean_square.shape[1] != len(mean) or damping.shape != mean.shape
            or not np.all(resistance >= 0) or not np.all(mean <= damping)
            or not np.isfinite(mean_square).all() or not np.all(mean_square >= 0)):
        raise ValueError("Directional radiation outside modal loss budget")
    return mean_square*mean, resistance/np.maximum(mean, 1e-30)


def delays(samples, gain, flux):
    """Sum signed source areas into fractional travel-time bins per mode."""
    i = np.floor(samples).astype(int)
    t = samples-i
    matrix = sparse.coo_matrix((np.r_[gain*(1-t), gain*t],
                                (np.r_[i, i+1], np.tile(np.arange(len(i)), 2))))
    return matrix.tocsr() @ flux


def radiation_loss(omega, xyz, flux, rays=128, surface=None, observation=None, *,
                   fluid=AIR, rate=48_000):
    """Outgoing power over a Fibonacci sphere, per unit modal velocity squared.

    The far field of each unit-mass mode is the spatial Fourier transform
    of its signed normal volume shape. Diagonal radiation resistance is
    included in the mechanical solve. Sum the single and double layers
    coherently before measuring power. Cross damping is omitted.
    """
    if rays < 1 or rate <= 0 or (surface is not None and surface.speed != fluid.speed):
        raise ValueError("Invalid radiation sampling or mismatched exterior wave speed")
    C, RHO = fluid.speed, fluid.density
    total = np.zeros(len(omega))
    if observation is not None:
        directions = observation["directions"] = np.empty((rays, 3))
        power = observation["resistance"] = np.empty((rays, len(omega)))
    offset = np.linalg.norm(xyz, axis=1).max()
    if surface is not None:
        coupling = surface.trace.T @ flux
    for i in range(rays):
        z = (2*i+1)/rays-1
        t = np.pi*(3-np.sqrt(5))*i
        r = np.sqrt(1-z*z)
        direction = np.array([r*np.sin(t), r*np.cos(t), z])
        projection = xyz @ direction
        # A common time shift rotates every phasor by the same angle.
        dt = 1/(2*rate)
        h = delays((offset-projection)/(C*dt), np.ones(len(xyz)), flux)
        far = (h*np.exp(-1j*dt*np.outer(np.arange(len(h)), omega))).sum(axis=0)
        if surface is not None:
            far += surface.far_field(omega, (offset-projection)/(C*dt), direction, coupling, delays, dt)
        total += abs(far)**2
        if observation is not None:
            directions[i] = direction
            power[i] = RHO*omega**2*abs(far)**2/(4*np.pi*C)
    return RHO*omega**2*total/(4*np.pi*C*rays)


class Exterior:
    @classmethod
    def from_interior(cls, xyz, normals, interior, speed, clearance):
        """Retain only interior poles clear of every boundary sample."""
        if not np.isfinite(clearance) or clearance <= 0:
            raise ValueError("A positive interior clearance is required")
        poles = interior[cKDTree(xyz).query(interior)[0] > clearance]
        return cls(xyz, normals, poles, speed)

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

    def coupled_inertia(self, omega, flux, density, skin, *, reference=None):
        """Add wall and wall–vent inertia, excluding the prepaid vent end.

        Boundary rows starting at skin contain the opening flows. Subtract
        only their self term from the full potential energy. Supplying an
        initial mass matrix assembles directly into that reference. Without
        it the result is a correction, which need not be positive by itself.
        """
        if not (0 <= skin <= len(flux) and flux.shape == (len(self.trace), len(omega))
                and np.isfinite(density) and density > 0):
            raise ValueError("Invalid exterior mass projection")
        total = self.mass_form(omega, flux, density)
        if reference is not None:
            if reference.shape != total.shape:
                raise ValueError("Unaligned reference mass")
            total = reference+total
        vents = flux.copy()
        vents[:skin] = 0
        return total-self.mass_form(omega, vents, density)

    def far_field(self, omega, projection, direction, coupling, delays, step):
        """Double layer in the exp(+i omega t) convention, common delay removed by caller."""
        source = delays(projection, self.normals @ direction, self.trace)
        phase = np.exp(-1j*step*np.outer(np.arange(len(source)), omega))
        ik = 1j*omega/self.speed
        return np.sum((source.T @ phase)*coupling * (ik/(self.values[:, None]+ik)), axis=0)

    def pressure_per_acceleration(self, omega, flux, xyz, receivers, density):
        """Complex one-way pressure at each receiver, in Pa per unit modal acceleration.

        Single and double layers share their spatial trace across receivers.
        The flight time from the coordinate origin to each probe is excluded.
        """
        boundary=self.trace.T@flux/(self.values[:,None]+1j*omega/self.speed)
        for ray in receivers:
            delta=ray-xyz
            dist=np.linalg.norm(delta,axis=1)
            if not np.all(dist>0):
                raise ValueError("A pressure probe lies on the radiating boundary")
            cosine=np.sum(delta*self.normals,axis=1)/dist
            phase=np.exp(-1j*(dist[:,None]-np.linalg.norm(ray))*omega/self.speed)/dist[:,None]
            layer=cosine[:,None]*(1/dist[:,None]+1j*omega/self.speed)*phase
            field=np.sum(phase*flux,axis=0)+np.sum((self.trace.T@layer)*boundary,axis=0)
            yield field*density/(4*np.pi)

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
