"""Offline connection of elastic frames to mass-normalized modes of any host.

Small displacements in SI. All matrices use [translation, rotation] at each
node, with dual forces and moments. No dependence on excitation or receivers.
"""
import subprocess

import numpy as np
from scipy.linalg import eigh
from elastic_alloy import properties


def offset_ports(grid, spacing, shapes, contacts):
    """Bilinear normal displacement and x-slope times a signed lever arm.

    On a flat rectangular mesh, (x,y,arm) is in metres. Return rows
    conjugate to the normal and eccentric load. Their transpose distributes
    the same loads to the modes, preserving work on a translating or tilting
    surface. Require all four supports even at a cell edge.
    """
    cells = {tuple(point): i for i, point in enumerate(grid)}
    if not (len(cells) == len(grid) == len(shapes) and np.isfinite(spacing) and spacing > 0):
        raise ValueError("Invalid grid for eccentric supports")
    result = []
    for x, y, arm in contacts:
        if not np.isfinite([x,y,arm]).all():
            raise ValueError("Nonfinite support position or arm")
        x, y, arm = x/spacing, y/spacing, arm/spacing
        a, b = x%1, y%1
        try:
            nodes = [cells[int(np.floor(x))+i, int(np.floor(y))+j] for j in (0,1) for i in (0,1)]
        except KeyError as missing:
            raise ValueError("Support outside connected cells") from missing
        weights = np.kron([1-b, b], [[1-a, a], [-arm, arm]])
        result.append(weights @ shapes[nodes])
    return np.asarray(result)


def longitudinal_section(tag):
    """Reduce an orthotropic card to E1, G12, density and loss at its reference rate."""
    get = properties(tag)
    young = get("young_modulus_1", "Pa")
    shear = get("shear_modulus_12", "Pa")
    density = get("density", "kg/m^3")
    rate = get("constant_loss_reference_omega", "rad/s")
    viscous = get("plane_stress_viscosity_11", "Pa*s")
    if min(young, shear, density, rate) <= 0 or viscous < 0:
        raise ValueError("Invalid longitudinal section or loss reference")
    return young, shear, density, viscous*rate/young


def recoil_projection(mass, slots):
    """Lift relative motion at zero total momentum on the free axes.

    The selected coordinates move the whole assembly. Internal motion
    induces a common velocity v satisfying Mrr v + Mri u = 0. No extra
    support, angular springs or artificial inertia enter the reduction.
    """
    internal = np.delete(np.arange(len(mass)), slots)
    lift = np.eye(len(mass))[:, internal]
    lift[slots] = -np.linalg.solve(mass[np.ix_(slots, slots)], mass[np.ix_(slots, internal)])
    return lift


def arm(offset):
    """Map a small rigid motion to a displaced point. Its transpose returns a wrench."""
    x, y, z = offset
    a = np.eye(6)
    a[:3, 3:] = [[0,z,-y],[-z,0,x],[y,-x,0]]
    return a


def patch_frame(points, area, origin):
    """Area-weighted rigid fit to a surface trace, retaining all six motions."""
    rigid = np.vstack([arm(p-origin)[:3] for p in points])
    if len(points) < 3 or not np.all(area > 0):
        raise ValueError("Expected a surface patch with positive tributary areas")
    weighted = rigid.T*area.repeat(3)
    return np.linalg.solve(weighted @ rigid, weighted)


def half_space(radius, shear, density, poisson):
    """Normal stiffness and radiation dashpot for a rigid circular contact.

    Lysmer's elastic half-space approximation. Fixed footprint, no sliding,
    no loss of contact. Returns N/m and N s/m.
    """
    if not (radius > 0 and shear > 0 and density > 0 and -1 < poisson <= .5):
        raise ValueError("Invalid elastic support")
    return (4*shear*radius/(1-poisson),
            3.4*radius**2*np.sqrt(density*shear)/(1-poisson))


def supported_patches(xyz, flux, contacts, shear, density, poisson):
    """Project circular footing loads onto a host's signed volume modes.

    Each fixed footprint supplies (centre in m, radius in m). Its integrated
    flux divided by the nominal area is work conjugate to total normal force.
    This is the locally flat approximation for a machine foot, a bearing
    seat or a compliant mount. The stiffness and dashpot act in parallel.
    """
    if len(flux) != len(xyz):
        raise ValueError("Each boundary point needs a flux row")
    for centre, radius in contacts:
        stiffness, damping = half_space(radius, shear, density, poisson)
        inside = np.linalg.norm(xyz-centre, axis=1) < radius
        trace = flux[inside].sum(axis=0)
        if not np.any(trace) or not np.isfinite(trace).all():
            raise ValueError("No resolved motion on the support patch")
        yield trace/(np.pi*radius**2), stiffness, damping


def wave_supports(xyz, flux, contacts, density, poisson):
    """Footings on different materials specified by local shear wave speeds.

    Each (centre in m, radius in m, bulk shear speed in m/s) samples a
    homogeneous isotropic half-space. The shear-wave equation gives
    G = rho c_s^2. The same local modulus governs both force responses.
    Useful for a machine on soil, a resilient floor or a bearing on rubber.
    """
    if not (np.isfinite(density) and density > 0):
        raise ValueError("Expected a positive support density in kg/m^3")
    for centre, radius, speed in contacts:
        if not (np.isfinite(speed) and speed > 0):
            raise ValueError("Expected a positive shear speed in m/s")
        shear = density*speed*speed
        yield from supported_patches(xyz, flux, [(centre, radius)], shear, density, poisson)


def section_directions(start, end, station, spans):
    """In-plane tangents along a row of guides at physical stations.

    Interpolate each straight span between its anchors. Bisect adjacent
    directions in the cross-section, extending the last change of angle
    to the end guides. The row must run in increasing local x.
    """
    start, end = np.asarray(start), np.asarray(end)
    station, spans = np.broadcast_arrays(station, spans)
    if not (start.shape == end.shape == (station.size, 2) and spans.ndim == 1
            and np.all(np.isfinite(spans)) and np.all(spans > 0)
            and np.all(station >= 0) and np.all(station <= spans)):
        raise ValueError("A station must lie on each nonempty span")
    points = start+(end-start)*(station/spans)[:, None]
    dx, dy = np.diff(points, axis=0).T
    if not len(dx) or not np.all(dx > 0):
        raise ValueError("Expected distinct ordered guides")
    a = np.arctan2(dy, dx)
    angles = (np.r_[3*a[0]-a[1], a[:-1]+a[1:], 3*a[-1]-a[-2]]/2
              if len(a) > 1 else np.repeat(a, 2))
    return np.column_stack((np.cos(angles), np.sin(angles)))


def transverse_ports(motion, indices, axes, rotation, *, observe=False):
    """Host motion at each attachment in its local tangent and normal.

    Rows of the returned matrix are modes. Its transpose gives velocities
    and the matrix itself maps point forces into generalized forces. Optional
    passive XYZ observations undergo the same later changes of basis.
    """
    if len(indices) != len(axes) or not np.allclose(np.linalg.norm(axes, axis=1), 1.):
        raise ValueError("Expected a unit direction for each attachment")
    normal = np.column_stack((-axes[:, 1], axes[:, 0]))
    ports = rotation @ np.column_stack([
        np.einsum("mij,ij->mi", motion[:, indices, :2], direction)
        for direction in (axes, normal)])
    if observe:
        ports = np.column_stack((ports, rotation @ motion.reshape(len(motion), -1)))
    return ports


def rectangular_torsion(width, depth, *, series=True):
    """Saint-Venant torsion constant in m^4 for scalar or array geometry.

    The section series is the default. The short engineering approximation
    retains the original reduction of legacy bonded panels.
    """
    a, b = np.minimum(width, depth), np.maximum(width, depth)
    if not (np.all(a > 0) and np.all(np.isfinite(b))):
        raise ValueError("Invalid rectangular section")
    ratio = a/b
    if not series:
        return b*a**3/3*(1-.63*ratio*(1-ratio**4/12))
    odd = np.arange(1, 64, 2)
    terms = (np.tanh(odd*np.pi*np.asarray(b)[...,None]/(2*np.asarray(a)[...,None]))/odd**5).sum(axis=-1)
    return b*a**3/3*(1-192*a/(np.pi**5*b)*terms)


def rectangle(width, depth):
    """Section perpendicular to local x. Width along y, depth along z.

    Saint-Venant series for an isotropic rectangle. Shear correction 5/6.
    """
    twist = rectangular_torsion(width, depth)
    area = width*depth
    return area, area*depth**2/12, area*width**2/12, twist, 5*area/6, 5*area/6


class Frame:
    """Beam graph with eccentric joints and any number of distributed host ties."""
    def __init__(self):
        self.nodes = []
        self.ties = {}
        self.members = []

    def node(self, position, motion=None):
        i = len(self.nodes)
        self.nodes.append(np.asarray(position))
        if motion is not None:
            self.ties[i] = motion
        return i

    def patch_node(self, pieces, x, z, rotation):
        """Constrain a frame node to area-weighted host motion at (x, mean y, z)."""
        points, area, modes = map(np.concatenate, zip(*pieces, strict=True))
        centre = np.array([x, np.average(points[:, 1], weights=area), z])
        fit = patch_frame(points, area, centre)
        return self.node(centre, fit @ modes.reshape(3*len(points), -1) @ rotation.T)

    def member(self, i, j, axis_z, section, material, offset=(0.,0.,0.)):
        young, shear, density, eta = material
        if eta < 0:
            raise ValueError("Negative structural loss")
        row = (*(self.nodes[i]+offset), *(self.nodes[j]+offset), *axis_z,
               young, shear, density, *section)
        self.members.append((row, [i,j], arm(offset), eta))

    def bonded_strip(self, centres, normals, patches, width, depth, material):
        """Bond a continuous stiffener to a sequence of host surface patches.

        Each patch supplies points, areas and [point, xyz, mode] translations.
        Fit the twist *at the centroid*, so the material offset enters inertia
        and strain identically. Normals specify the local width direction.
        Return displaced volume. The ends are free of additional end loads.
        """
        volume = 0.
        previous = None
        section = rectangle(width, depth)
        for centre, normal, (points, area, motion) in zip(centres, normals, patches, strict=True):
            fit = patch_frame(points, area, centre)
            node = self.node(centre, fit @ motion.reshape(3*len(points), -1))
            if previous is not None:
                prev, last_normal = previous
                tangent = centre - self.nodes[prev]
                axis = np.cross(tangent, normal + last_normal)
                self.member(prev, node, axis/np.linalg.norm(axis), section, material)
                volume += section[0]*np.linalg.norm(tangent)
            previous = node, normal
        return volume

    def bonded_edge(self, centres, normals, edge, stations, support, rotation,
                    width, depth, material):
        """Attach a stiffener to adjacent rows of a periodic shell grid.

        The chosen columns of edge set the contact depth. Three adjacent
        stations determine a least-squares rigid patch at each centre.
        """
        points, area, motion = support
        def trace(i):
            at = edge.take([i-1, i, i+1], axis=0, mode="wrap").ravel()
            return points[at], area[at], motion[:, at].transpose(1, 2, 0)
        first = len(self.nodes)
        volume = self.bonded_strip(centres, normals, map(trace, stations), width, depth, material)
        for i in range(first, len(self.nodes)):
            self.ties[i] = self.ties[i] @ rotation.T
        return volume

    def matrices(self, executable):
        """Use the native fs-plate kinetic and strain energy integrals."""
        rows = "".join(" ".join(map(str, r))+"\n" for r,*_ in self.members)
        raw = subprocess.run([executable], input=rows.encode(), stdout=subprocess.PIPE,
                             timeout=30, check=True).stdout
        elements = np.frombuffer(raw, "<f8").reshape(len(self.members),2,12,12)
        k,m,d = np.zeros((3, 6*len(self.nodes), 6*len(self.nodes)))
        for (_, ends, a, loss), (ke,me) in zip(self.members, elements):
            ix = np.ravel([np.arange(6)+6*i for i in ends])
            t = np.kron(np.eye(2), a)
            block = np.ix_(ix,ix)
            k[block] += t.T @ ke @ t
            m[block] += t.T @ me @ t
            d[block] += loss*(t.T @ ke @ t)
        return k,m,d

    def reduce(self, executable, w, loss, cutoff, *, momentum=None):
        """Eliminate only kinematic constraints. Keep internal inertia and strain.

        T maps host and free coordinates to every frame node. Use the same
        congruence for all energy forms. Project hysteretic loss onto each
        new mode, omitting off-diagonal damping in time integration.
        For a free host, momentum maps its velocities to linear and
        angular momentum. Its final six columns are the rigid inertia
        at the common origin, with translations before rotations.
        """
        k,m,d = self.matrices(executable)
        n = len(w)
        size = n + 6*(len(self.nodes)-len(self.ties))
        t = np.zeros((len(k), size))
        j = n
        for i in range(len(self.nodes)):
            if i in self.ties:
                t[6*i:6*i+6,:n] = self.ties[i]
            else:
                t[6*i:6*i+6,j:j+6] = np.eye(6)
                j += 6
        host = n
        if momentum is not None:
            host = n-6
            if host < 0 or momentum.shape != (6, n) or np.any(w[host:]):
                raise ValueError("Expected six free directions at the end of the host basis")
            for i, p in enumerate(self.nodes):
                block = t[6*i:6*i+6, host:n]
                if i in self.ties and not np.allclose(block, arm(p), rtol=0., atol=1e-9):
                    raise ValueError("Attachment does not carry rigid motion")
                block[:] = arm(p)
        stiffness = t.T @ k @ t
        mass = t.T @ m @ t
        diag = np.diag_indices(n)
        stiffness[diag] += w*w
        mass[np.diag_indices(host)] += 1.
        if momentum is None:
            values, modes = eigh(stiffness, mass, driver="gvd")
        else:
            # Complete the host inertia. Each joint moves with the common
            # axes as well as with the flexible host and relative frame.
            slots = np.arange(n-6, n)
            mass[slots, :n] += momentum
            mass[:n-6, slots] += momentum[:, :n-6].T
            lift = recoil_projection(mass, slots)
            values, modes = eigh(lift.T @ stiffness @ lift, lift.T @ mass @ lift, driver="gvd")
            modes = lift @ modes
        if not np.all(values > 0):
            raise ValueError("Unrestrained attachment or nonpositive host stiffness")
        keep = values <= (2*np.pi*cutoff)**2
        omega = np.sqrt(values[keep])
        projection = modes[:n,keep]
        motion = t @ modes[:,keep]
        energy = (w*loss) @ (projection**2) + np.sum(motion*(d @ motion),axis=0)
        return omega, energy/omega, projection
