"""Mass-normalized modes of a thin enclosure with one shared vent flow.

Offline reduction for a vented equipment case, a pressure vessel or a
perforated duct plenum. The traced openings can be disjoint. Their flow
fractions are fixed by the supplied conductances, so they share a single
inertial coordinate. Separate vent dynamics require a different basis.
Coordinates are local Cartesian metres, angular frequencies are rad/s.
"""
import struct

import numpy as np
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.linalg import eigh

from elastic_alloy import plate_thickness
from elastic_attachment import arm
from enclosed_fluid import AIR, couple_air, standing_waves, uniform_compression, wall_forms
from radiating_surface import (Exterior, components, geometry, half_space_inertance, patches,
                               radiation_loss)


def openings(wall, conductance, span, step):
    """Projected flow quadrature for cutouts in a triangulated wall.

    Weld coincident vertices, then select boundary loops by local z span.
    Conductances are positive and in order of increasing mean x. Scan-line
    pairs integrate the x-z projection even when a strip crosses several
    lobes. Each result gives XYZ sites, flow shares and the wetted length,
    projected area and total fraction for viscous loss at this opening.
    """
    k = np.asarray(conductance, dtype=float)
    lo, hi = span
    if not (k.ndim == 1 and len(k) and np.all(k > 0) and np.isfinite(k.sum())
            and 0 <= lo < hi and 0 < step < np.inf):
        raise ValueError("Invalid opening weights, span or strip width")
    pos, edges = [], []
    for nodes, tri in wall:
        if not (tri.ndim == 2 and tri.shape[1] == 3
                and np.all((0 <= tri) & (tri < len(nodes)))):
            raise ValueError("Invalid surface triangle")
        edges.append(tri+sum(map(len, pos)))
        pos.append(nodes[:, :3])
    xyz, index = np.unique(np.vstack(pos), axis=0, return_inverse=True)
    tri = index.ravel()[np.vstack(edges)]
    sides = np.stack((tri, np.roll(tri, 1, axis=1)), axis=2).reshape(-1, 2)
    unique, count = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    i, j = unique[count == 1].T
    if np.any(count > 2) or np.any(np.unique(np.r_[i, j], return_counts=True)[1] != 2):
        raise ValueError("Expected disjoint closed loops on a manifold wall")
    graph = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(xyz),)*2)
    _, labels = sparse.csgraph.connected_components(graph, directed=False)
    loops = {k: xyz[labels == k] for k in np.unique(labels[i])}
    holes = sorted((k for k, p in loops.items() if lo < np.ptp(p[:, 2]) < hi),
                   key=lambda k: loops[k][:, 0].mean())
    if len(holes) != len(k):
        raise ValueError("Each selected boundary loop needs exactly one conductance")
    for label, share in zip(holes, k/k.sum(), strict=True):
        hole = loops[label]
        mask = labels[i] == label
        a, b = xyz[i[mask]], xyz[j[mask]]
        perimeter = np.linalg.norm(a-b, axis=1).sum()
        points, widths = [], []
        for z in np.arange(hole[:, 2].min()+step/2, hole[:, 2].max(), step):
            hit = (a[:, 2] > z) != (b[:, 2] > z)
            d = b[hit]-a[hit]
            cuts = a[hit]+d*((z-a[hit, 2])/d[:, 2])[:, None]
            for left, right in cuts[cuts[:, 0].argsort()].reshape(-1, 2, 3):
                points.append((left+right)/2)
                widths.append(right[0]-left[0])
        total = sum(widths)
        if not (total > 0 and np.isfinite(total)):
            raise ValueError("Unresolved opening. Refine the strip spacing")
        yield np.array(points), share*np.array(widths)/total, (perimeter, step*total, share)


# A sharp edge: discharge out and in, and the stroke, in hydraulic diameters,
# that the fluid moves one way before a jet has formed.
SHARP_EDGE = .61, .61, .60


def fluid_plug(throats, depth, density, resistance, shapes, jet=SHARP_EDGE):
    """The fluid in a wall's openings as one plug that loses energy at the edges.

    Area, hydraulic diameter 4A/P of all openings together, depth, density,
    resistance to small swings [Pa s/m^3] and the jet's three numbers, then the
    plug's share in each mode of the wall. `throats` are the last items that
    `openings` yields. The law itself is fs-airflow's reversing opening.
    """
    wetted, area = np.sum([throat[:2] for throat in throats], axis=0)
    if not (wetted > 0 and area > 0 and depth > 0 and density > 0 and resistance >= 0):
        raise ValueError("Invalid opening")
    return np.r_[area, 4*area/wetted, depth, density, resistance, jet, shapes]


def interior(ring, lower_skin, upper_skin, step, partitions=(), order=5):
    """Volume quadrature inside a prismatic rim and two sampled height maps.

    The rim is an x-z polygon. The bounding y coordinates are interpolated
    from XYZ nodes, closing the vents for the rigid pressure eigenproblem.
    Optional (x_min, x_max, z_min, z_max) rectangles split cells along
    mounting footprints. Material displacement is applied by the caller.
    """
    if not (0 < step < np.inf and order >= 1
            and all(l < r and u < v for l, r, u, v in partitions)):
        raise ValueError("Invalid interior quadrature or partition")
    xz, weights = [], []
    a, b = ring, np.roll(ring, 1, axis=0)
    z0,z1 = ring[:,1].min(),ring[:,1].max()
    cuts = [z for _, _, u, v in partitions for z in (u, v) if z0 < z < z1]
    edges = np.unique(np.r_[np.arange(z0,z1,step),cuts,z1])
    for lower,upper in zip(edges,edges[1:]):
        z = (lower+upper)/2
        cross = (a[:, 1] > z) != (b[:, 1] > z)
        x, y = a[cross].T
        dx, dy = (b[cross]-a[cross]).T
        for lo, hi in np.sort(x+(z-y)*dx/dy).reshape(-1, 2):
            cuts = sorted({p for l, r, u, v in partitions if u < z < v
                           for p in (l, r) if lo < p < hi})
            for start,stop in zip([lo,*cuts],[*cuts,hi]):
                n = int(np.ceil((stop-start)/step))
                xz.extend((start+(i+.5)*(stop-start)/n, z) for i in range(n))
                weights.extend([(upper-lower)*(stop-start)/n]*n)
    xz = np.array(xz)
    if not len(xz):
        raise ValueError("Unresolved interior")

    def height(p):
        return LinearNDInterpolator(p[:, [0, 2]], p[:, 1])(xz)

    top, back = height(lower_skin), height(upper_skin)
    if not np.all(back > top):
        raise ValueError("Invalid interior section")
    t, w = np.polynomial.legendre.leggauss(order)
    y = (top+back)[:, None]/2 + np.outer(back-top, t)/2
    points = np.column_stack((xz[:, 0].repeat(len(t)), y.ravel(), xz[:, 1].repeat(len(t))))
    return points, np.outer((back-top)*weights, w/2).ravel()


MOST_MODES = 4096  # a bound on memory, not on physics


def basis(path, source):
    """Read the native shell export and bind its modal rows to the exact mesh."""
    with path.open("rb") as f:
        magic, size, n, vertices = struct.unpack("<8sQQQ", f.read(32))
        if magic != b"FSHELL01" or size != len(source) or f.read(size) != source or not 1 <= n <= MOST_MODES:
            raise ValueError("The supplied shell and exported geometry disagree")
        wet = np.fromfile(f, "<f8", (n+1)*(n+3)).reshape(n+1, n+3)
        if vertices != sum(len(n) for _,n,_,_ in geometry(source)) or not np.all(np.diff(wet[:, 0]) > 0):
            raise ValueError("Inconsistent mode export")
        offset = f.tell()
        if path.stat().st_size != offset+24*n*vertices:
            raise ValueError("Incorrect shell basis length")
    return wet, np.memmap(path, "<f8", mode="r", offset=offset)


def join(bands):
    """Merge overlapping spectral slices of the same shell around ONE air spring.

    The native rotation U has one row per wet mode and a last column for
    the unit-mass air plug. Uᵀ diag(ω²) U = diag(dry ω², 0) + g gᵀ.
    Its plug column determines g including sign, with no modal identification
    from a frequency response. Keep one dry vector per overlapping mode.
    """
    dry = spring = np.empty(0)
    pieces = []
    area = isolated = None
    for wet, vectors in bands:
        w, loss, neck = wet[:, :3].T
        scale = np.linalg.norm(neck)
        if not np.isfinite(scale) or scale <= 0 or not np.all(w > 0):
            raise ValueError("Expected a resolved vent and positive frequencies")
        plug = neck/scale
        u = np.column_stack((wet[:, 3:], plug))
        k = (u.T*w**2) @ u
        g = k[:, -1]/np.sqrt(k[-1, -1])
        values = np.diag(k)[:-1]-g[:-1]**2
        if (not np.allclose(u.T @ u, np.eye(len(u)), atol=1e-9)
                or not np.allclose(k-np.outer(g, g), np.diag(np.r_[values, 0.]), atol=1e-5)
                or not np.all(np.diff(values) > 0)):
            raise ValueError("Expected an orthogonal shell basis with one compression spring")
        skip = 0
        if area is not None:
            skip = np.searchsorted(values, dry[-1]*(1+1e-8))
            if (not 0 < skip < min(len(values), len(dry))
                    or not np.allclose(values[:skip], dry[-skip:], rtol=1e-8)
                    or not np.allclose([scale, g[-1]], [area, isolated], rtol=1e-9)):
                raise ValueError("Shell slices need matching overlap and cavity")
        else:
            area, isolated = scale, g[-1]
        pieces.append((len(dry), skip, vectors, u, w*loss))
        dry = np.r_[dry, values[skip:]]
        spring = np.r_[spring, g[skip:-1]]
    if area is None:
        raise ValueError("At least one spectral band is required")
    if len(dry) > MOST_MODES:
        raise ValueError("Too many shell modes")
    spring = np.r_[spring, isolated]
    eigen, rotation = np.linalg.eigh(np.diag(np.r_[dry, 0.])+np.outer(spring, spring))
    omega = np.sqrt(eigen)
    # Project the exported diagonal solid losses. Keep the low slice's
    # coupling to the plug. Higher slices contribute only structural terms.
    # Cross-band structural damping is omitted, as in the diagonal time step.
    loss = np.zeros_like(omega)
    for start, skip, _, u, stiffness_loss in pieces:
        stop = start+len(u)-1-skip
        projection = u[:, skip:-1] @ rotation[start:stop]
        if start == 0:
            projection += np.outer(u[:, -1], rotation[-1])
        loss += stiffness_loss @ (projection**2)
    modes = np.column_stack((omega, loss/omega, area*rotation[-1], rotation[:-1].T))
    return modes, pieces


def combine(paths, output, source):
    """Write the joined modes in the native component-major vertex ordering."""
    modes, pieces = join([basis(path, source) for path in paths])
    vertices = sum(len(nodes) for _, nodes, _, _ in geometry(source))
    with output.open("xb") as out:
        out.write(struct.pack("<8sQQQ", b"FSHELL01", len(source), len(modes)-1, vertices))
        out.write(source)
        modes.astype("<f8").tofile(out)
        offset = 0
        for _, nodes, _, _ in geometry(source):
            width = len(nodes)*3
            for _, skip, raw, u, _ in pieces:
                n = len(u)-1
                raw[offset*n+skip*width:(offset+width)*n].tofile(out)
            offset += width


def areal_mass(source, density):
    """Mass per area of every triangle of a shell assembly [kg/m²], by part.

    density maps each material label of the table to kg/m³.
    """
    thickness = plate_thickness(source)
    return {name: density[tag]*thickness(name, tri) for name, tag, _, _, tri, _ in components(source)}


def mobile_sections(nodes, tri, dry, areal_mass):
    """Unit rigid displacements and consistent linear triangle momentum.

    Use translational inertia only, as the modal export has no directors'
    rotation histories. Integrate r_i times the interpolated motion with
    the P1 triangle rule (diagonal 1/6, off-diagonal 1/12 of its mass).
    """
    points = nodes[:, :3]
    a, b, c = points[tri].transpose(1, 0, 2)
    mass = .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)*areal_mass
    if mass.shape != (len(tri),) or not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("Expected a positive shell mass per triangle")
    rigid = np.array([arm(p)[:3] for p in points])
    weighted = np.zeros_like(rigid)
    total = rigid[tri].sum(axis=1)
    for ids in tri.T:
        np.add.at(weighted, ids, (rigid[ids]+total)*(mass/12)[:, None, None])
    motion = np.concatenate((dry, rigid.transpose(2, 0, 1)))
    return motion, weighted.reshape(-1, 6).T @ motion.reshape(len(motion), -1).T


def project(wet, vectors, parts, vents, interior_rule, *, volume, depth, ports_at,
            fixtures=None, elements=None, cutoff=None, upper_hz=None, fastening=0., fluid=AIR):
    """Reduce a shell, optional frame and fluid to one mass-normalized system.

    parts yields (label, position and director, triangles, exterior flag).
    ports_at maps a part's translations and basis rotation to work ports
    and a reference point, or returns None. Each column may be a load or
    a passive receiver. fixtures supplies attachments and normal supports.
    Optional fixtures.areal_mass maps each label to kg/m² (scalar or
    one value per triangle) for a free shell carrying the attachments.
    upper_hz limits the modes kept with a frame. By default they reach as
    far as the host's own basis, since no part is resolved above it.
    fastening is the energy the assembled structure loses per second in its
    joints and mountings [1/s], see fastening_loss.
    cutoff in rad/m selects the resolved interior end correction. The
    exported compression spring already carries the unresolved end mass.
    """
    # Each row is a retained mode, each column after the plug flow
    # addresses a dry shape in vectors. Replacing the material can
    # project away rotations with no translational inertia.
    if wet.ndim != 2 or not (2 <= len(wet) <= wet.shape[1]-2 and volume > 0 and depth >= 0):
        raise ValueError("Invalid modal basis or cavity")
    n = wet.shape[1]-3
    if fixtures is not None and not (elements and (upper_hz is None or upper_hz > 0)):
        raise ValueError("The frame needs an element integrator and a reduction band")
    # Complete a free host before adding the frame. The six columns
    # carry no stiffness, damping or plug flow. They participate in
    # all work ports and are eliminated only after the mass is assembled.
    loading = getattr(fixtures, "areal_mass", None)
    if loading is not None:
        wet = np.pad(wet, ((0, 6), (0, 6)))
        wet[-6:, -6:] = np.eye(6)
        inertia = np.zeros((6, n+6))
    omega, solid, neck = wet[:, :3].T
    rotation = wet[:, 3:]
    xyz, flux, walls = [], [], []
    translation = np.zeros(rotation.shape[1])
    ports = None
    offset = 0
    for name, nodes, tri, exterior in parts:
        end = offset+3*n*len(nodes)
        dry = vectors[offset:end].reshape(n, len(nodes), 3)
        offset = end
        if loading is not None:
            dry, local = mobile_sections(nodes, tri, dry, loading[name])
            inertia += local
        translation += np.einsum("mij,mij->m", dry, dry)
        if exterior:
            walls.append(tri+sum(map(len,xyz)))
            xyz.append(nodes[:, :3])
            normals = patches(nodes,tri)
            if fixtures is not None:
                fixtures.collect(name, nodes, normals, dry)
            normal = np.einsum("mij,ij->im", dry, normals)
            flux.append(normal @ rotation.T)
        probe = ports_at(name, nodes, dry, rotation)
        if probe is not None:
            if ports is None:
                ports, origin = probe
            else:
                if not np.array_equal(probe[1], origin):
                    raise ValueError("All port groups must use a common origin")
                ports = np.column_stack((ports, probe[0]))
    if ports is None or offset != len(vectors):
        raise ValueError("Missing load ports or incompatible vertex count")
    throats, plane = [], []
    for points, share, throat in vents:
        xyz.append(points)
        flux.append(share[:, None]*neck)
        plane.append(np.column_stack((points[:, [0, 2]], share)))
        throats.append(throat)
    if not throats or not np.isclose(sum(t[2] for t in throats), 1.):
        raise ValueError("Opening fractions must sum to one")
    plane = np.vstack(plane)
    matched = cutoff is not None
    resolved = half_space_inertance(plane[:, :2], plane[:, 2], fluid.density, cutoff) if matched else 0.
    # Rotation-only coordinates have no translational work port or flow.
    # Keep an isolated plug even if the structural motion vanishes.
    if not (translation.max() > 0 and neck @ neck > 0):
        raise ValueError("Expected structural motion and a vent flow")
    participation = rotation**2 @ (translation/translation.max()) + neck**2/(neck @ neck)
    keep = participation > np.finfo(float).eps
    xyz = np.vstack(xyz)
    points, weights = interior_rule
    if not (np.all(weights > 0) and abs(weights.sum()/volume-1) <= .02):
        raise ValueError("Interior quadrature disagrees with shell volume")
    original = volume
    if fixtures is not None:
        frame, displaced, blocked = fixtures.assemble(rotation[keep], points)
        # Keep separately integrated contributions in assembly order.
        for displacement in np.atleast_1d(displaced):
            if not 0 <= displacement < volume:
                raise ValueError("Invalid displaced volume")
            volume -= displacement
        points, weights = points[~blocked], weights[~blocked]
    acoustic, shapes = standing_waves(points, weights, xyz, matched=matched,
                                     limit=cutoff, fluid=fluid)
    omega, solid, ports = omega[keep], solid[keep], ports[keep]
    flux, neck = np.vstack(flux)[:, keep], neck[keep]
    cavity, supports = None, []
    opening = np.linalg.norm(neck)
    if fixtures is not None or matched:
        uniform = uniform_compression(omega, neck)
        if fixtures is not None:
            momentum = inertia @ rotation[keep].T if loading is not None else None
            band = omega.max()/(2*np.pi) if upper_hz is None else upper_hz
            omega, solid, transform = frame.reduce(elements, omega, solid, band, momentum=momentum)
            ports, flux, neck = transform.T @ ports, flux @ transform, neck @ transform
            supports = list(fixtures.supports(xyz, flux))
        else:
            transform = np.eye(len(omega))
        wall_shape = np.vstack((np.ones(len(xyz)), shapes))
        mass, shear = wall_forms(xyz, np.vstack(walls), wall_shape)
        cavity = uniform @ transform, original/volume, mass, shear, depth, throats
    solid = solid+fastening_loss(fastening, neck/opening)
    omega, solid, ports, flux, neck = couple_air(
        omega, solid, ports, flux, neck, acoustic, shapes, volume, supports, cavity,
        resolved, fluid=fluid)
    return omega, solid, ports, xyz-origin, flux, neck


def exterior(xyz, parts, vents, normal, poles, clearance, *, spacing=None, fluid=AIR):
    """Seal the cutouts with projected area patches in the flux row order.

    With a spacing the poles lie one clearance below the skin instead of at
    the given interior points, and waves may leave at any angle.
    """
    area = []
    for nodes, tri in parts:
        if not area:
            origin = nodes[0, :3]-xyz[0]
        area.append(patches(nodes, tri))
    skin = sum(map(len, area))
    if not skin or not np.isclose(np.linalg.norm(normal), 1.):
        raise ValueError("Expected a shell and a unit opening normal")
    for _, share, (_, opening, fraction) in vents:
        area.append(share[:, None]/fraction*opening*normal)
    normals = np.vstack(area)
    if normals.shape != xyz.shape:
        raise ValueError("Mismatched exterior coverage")
    if spacing is not None:
        return Exterior.from_skin(xyz, normals, fluid.speed, clearance, spacing), skin
    return Exterior.from_interior(xyz, normals, poles-origin, fluid.speed, clearance), skin


def fastening_loss(rate, plug):
    """Energy each mode loses per second [1/s] in the fastenings of a built-up structure.

    Rayleigh's mass-proportional term. Joints, clamps and mountings take one
    share of the kinetic energy per second at every frequency, beside the loss
    factors of the materials. `plug` is the air plug's part in each mode of
    unit mass. That part has no fastening. Terms between modes are omitted,
    as in the diagonal time step.
    """
    if not (np.isfinite(rate) and rate >= 0):
        raise ValueError("The rate of loss must be finite and not negative")
    return rate*(1-np.square(plug))


def load_exterior(surface, skin, w, loss, ports, xyz, flux, neck, *, matched,
                  observation=None, fluid=AIR, rate=48000):
    """Return coupled modal rates, losses, ports and volume flows.

    The resolved model includes wall–opening cross inertia. The diagonal
    approximation keeps independent wall masses. Both transform motion,
    loads and dissipative terms in the same basis before outgoing work.
    """
    if matched:
        extra = surface.coupled_inertia(w, flux, fluid.density, skin)
        values, rotation = eigh(np.diag(w*w), np.eye(len(w))+extra, driver="gvd")
        w, ports = np.sqrt(values), rotation.T @ ports
        flux, neck = flux @ rotation, neck @ rotation
        damping = loss @ (rotation**2)
    else:
        wall = flux.copy()
        wall[skin:] = 0
        mass = 1+surface.added_mass(w, wall, fluid.density)
        scale = 1/np.sqrt(mass)
        w, ports = w*scale, ports*scale[:, None]
        flux, neck = flux*scale, neck*scale
        damping = loss/mass
    damping += radiation_loss(w, xyz, flux, surface=surface, observation=observation,
                              fluid=fluid, rate=rate)
    return w, damping, ports, flux, neck
