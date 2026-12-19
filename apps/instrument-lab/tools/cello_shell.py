"""Offline projection of fs-couple's signed structural and air modes onto receivers."""
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal, sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.linalg import eigh
from scipy.spatial import cKDTree

from cello_receiver import SHELL, C, RHO, RATE
from elastic_attachment import Frame, arm, half_space, patch_frame, rectangle
from radiating_surface import Exterior, half_space_inertance
from cello_alloy import substitute

TABLE = SHELL / "shell-assembly-h12.5-outline-r24-bem.tsv"
BLOCKS = ((1,.185,.090),(-1,.551,.085))
AIR_VISCOSITY = 1.813e-5
CAVITY_LIMIT = 2*np.pi*2000/C  # rad/m, shared by pressure and aperture projections


@dataclass(frozen=True)
class ShellMesh:
    table: Path
    conductance: Path
    rib_nodes: int
    hole_span: tuple[float, float]
    step: float
    pole_step: float
    clearance: float
    contacts: np.ndarray | None = None  # (string, bridge/nut, XYZ) in metres
    cavity_limit: float = CAVITY_LIMIT  # rad/m, also used for plug mass matching


DEFAULT = ShellMesh(TABLE, SHELL/"top-plate-fhole-conductance-outline-r24.tsv",
                    25, (.10, .16), .007, .04, .036)


def geometry(source):
    rows = iter(source.decode().splitlines())
    for line in rows:
        row = line.split()
        if row[0] == "component":
            regions, count, faces = map(int, row[4:7])
            for _ in range(regions):
                next(rows)
            nodes = np.array([next(rows).split()[1:] for _ in range(count)], float)
            tri = np.array([next(rows).split()[1:4] for _ in range(faces)], int)
            yield row[1], nodes, tri, row[7] == "1"


def patches(nodes, tri):
    """Nodal quadrature of the outward area vector on each linear triangle."""
    a, b, c = nodes[tri, :3].transpose(1, 0, 2)
    share = np.cross(b-a, c-a)/6
    sign = np.sign(np.sum(share*nodes[tri[:, 0], 3:], axis=1))
    normal = np.zeros_like(nodes[:, :3])
    for indices in tri.T:
        np.add.at(normal, indices, sign[:, None]*share)
    return normal


def apertures(top, throats=None, mesh=DEFAULT):
    # Find the two interior boundary loops of the welded top, excluding
    # the overhanging rim. The one air plug shares flow in proportion to
    # isolated conductance. Distribute each share across its open area.
    pos, edges = [], []
    for nodes, tri in top:
        edges.append(tri+sum(map(len, pos)))
        pos.append(nodes[:, :3])
    xyz, index = np.unique(np.vstack(pos), axis=0, return_inverse=True)
    tri = index.ravel()[np.vstack(edges)]
    sides = np.stack((tri, np.roll(tri, 1, axis=1)), axis=2).reshape(-1, 2)
    unique, count = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    i, j = unique[count == 1].T
    graph = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(xyz),)*2)
    _, labels = sparse.csgraph.connected_components(graph, directed=False)
    loops = {k: xyz[labels == k] for k in np.unique(labels[i])}
    lo, hi = mesh.hole_span
    holes = sorted((k for k, p in loops.items() if lo < np.ptp(p[:, 2]) < hi),
                   key=lambda k: loops[k][:, 0].mean())
    if len(holes) != 2:
        raise ValueError("Expected two f-holes in the assembled top")
    data = mesh.conductance
    k = np.array([float(r.split()[9]) for r in data.read_text().splitlines() if "-at-pair-bore" in r])
    # Cut the opening into horizontal strips, using boundary crossings to
    # retain the separate eyes and wings of the traced holes.
    for label, share in zip(holes, k/k.sum(), strict=True):
        hole = loops[label]
        mask = labels[i] == label
        a, b = xyz[i[mask]], xyz[j[mask]]
        if throats is not None:
            # Projected opening and developed side length of the traced
            # bore. Outward edge winding is immaterial for either measure.
            perimeter = np.linalg.norm(a-b,axis=1).sum()
        points, widths = [], []
        for z in np.arange(hole[:, 2].min()+.001, hole[:, 2].max(), .002):
            hit = (a[:, 2] > z) != (b[:, 2] > z)
            d = b[hit]-a[hit]
            cuts = a[hit]+d*((z-a[hit, 2])/d[:, 2])[:, None]
            for left, right in cuts[cuts[:, 0].argsort()].reshape(-1, 2, 3):
                points.append((left+right)/2)
                widths.append(right[0]-left[0])
        if throats is not None:
            throats.append((perimeter,.002*sum(widths),share))
        yield np.array(points), share*np.array(widths)/sum(widths)


def basis(path, mesh=DEFAULT):
    with path.open("rb") as f:
        magic, size, n, vertices = struct.unpack("<8sQQQ", f.read(32))
        source = mesh.table.read_bytes()
        if magic != b"FSHELL01" or size != len(source) or f.read(size) != source or not 1 <= n <= 1024:
            raise ValueError("This basis does not belong to the studio shell")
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
    for wet, vectors in bands:
        w, loss, neck = wet[:, :3].T
        scale = np.linalg.norm(neck)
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
        if pieces:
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
    if len(dry) > 1024:
        raise ValueError("Too many shell modes")
    spring = np.r_[spring, isolated]
    eigen, rotation = np.linalg.eigh(np.diag(np.r_[dry, 0.])+np.outer(spring, spring))
    omega = np.sqrt(eigen)
    # Project the exported diagonal solid losses. Keep the low slice's
    # coupling to the plug. Higher slices contribute only structural terms.
    # Cross-slice wood damping is omitted, as in the diagonal time step.
    loss = np.zeros_like(omega)
    for start, skip, _, u, stiffness_loss in pieces:
        stop = start+len(u)-1-skip
        projection = u[:, skip:-1] @ rotation[start:stop]
        if start == 0:
            projection += np.outer(u[:, -1], rotation[-1])
        loss += stiffness_loss @ (projection**2)
    modes = np.column_stack((omega, loss/omega, area*rotation[-1], rotation[:-1].T))
    return modes, pieces


def combine(paths, output):
    modes, pieces = join([basis(path) for path in paths])
    source = TABLE.read_bytes()
    with output.open("xb") as out:
        out.write(struct.pack("<8sQQQ", b"FSHELL01", len(source), len(modes)-1, 17733))
        out.write(source)
        modes.astype("<f8").tofile(out)
        offset = 0
        for _, nodes, _, _ in geometry(source):
            width = len(nodes)*3
            for _, skip, raw, u, _ in pieces:
                n = len(u)-1
                raw[offset*n+skip*width:(offset+width)*n].tofile(out)
            offset += width


def bridge_nodes(nodes, mesh=DEFAULT):
    if mesh.contacts is None:
        rows = (SHELL/"cello-quartet.assembly").read_text().splitlines()
        notch = np.array(sorted([list(map(float, r.split()[1:])) for r in rows
                                 if r.startswith("bridge ")]))
    else:
        notch = mesh.contacts[:, 0, :2]
    d = np.linalg.norm(nodes[None, :, :2]-notch[:, None, :], axis=2)
    at = d.argmin(axis=1)
    if len(set(at)) != 4 or d.min(axis=1).max() > .0021:
        raise ValueError("Invalid bridge contacts")
    return at


# Shell Y points towards the back. Set the D speaking length on the
# assembled instrument, then cut one transverse nut for all four strings.
def nut_slots():
    x = np.linspace(-.011, .011, 4)
    return np.column_stack((x, .018 + .062 - np.sqrt(.062**2 - x*x)))


def setup(mesh=DEFAULT):
    nodes = next(n for name,n,_,_ in geometry(mesh.table.read_bytes()) if name == "bridge")
    bridge = nodes[bridge_nodes(nodes, mesh),:3]
    if mesh.contacts is not None:
        return mesh.contacts[:, 1], bridge
    slots = nut_slots()
    transverse = ((slots-bridge[:,:2])**2).sum(axis=1)
    station = bridge[2,2]+np.sqrt(.690**2-transverse[2])
    return np.column_stack((slots,np.full(4,station))), bridge


def bow_axes(notches, distance, lengths, mesh=DEFAULT):
    """Transverse polarization at the hair, in C G D A order (shell X,Y)."""
    # Use the displayed nut geometry. Interior tangents bisect adjacent
    # double-stop planes. Extrapolate the turn at each outer string.
    nuts = nut_slots() if mesh.contacts is None else mesh.contacts[:, 1, :2]
    points = notches+(nuts-notches)*(distance/lengths)[:, None]
    dx, dy = np.diff(points, axis=0).T
    a, b, c = np.arctan2(dy, dx)
    angles = np.array([3*a-b, a+b, b+c, 3*c-b])/2
    return np.column_stack((np.cos(angles), np.sin(angles)))


def cavity_points(source, step=.007, blocks=(), rib_nodes=25):
    """Integrate between the inner faces inside the ribs. Seal the holes
    for the rigid eigenproblem. Their volume flux enters at the boundary.
    """
    plates = {"top": [], "back": []}
    thickness = {s[1]: float(s[3]) for s in map(str.split, source.decode().splitlines())
                 if s and s[0] == "component"}
    for name, nodes, _, _ in geometry(source):
        skin = nodes[:, :3] - .5*thickness[name]*nodes[:, 3:]
        group = name.split("-")[0]
        if group in plates:
            plates[group].append(skin)
        elif name == "rib":
            ring = skin.reshape(-1, rib_nodes, 3).mean(axis=1)[:, [0, 2]]
    # Clip each strip to the actual C bouts, including re-entrant corners.
    xz, weights = [], []
    a, b = ring, np.roll(ring, 1, axis=0)
    z0,z1 = ring[:,1].min(),ring[:,1].max()
    cuts = [sign*(end-.030) for sign,end,_ in blocks]
    edges = np.unique(np.r_[np.arange(z0,z1,step),cuts,z1])
    for lower,upper in zip(edges,edges[1:]):
        z = (lower+upper)/2
        cross = (a[:, 1] > z) != (b[:, 1] > z)
        x, y = a[cross].T
        dx, dy = (b[cross]-a[cross]).T
        for lo, hi in np.sort(x+(z-y)*dx/dy).reshape(-1, 2):
            cuts = [p for sign,end,width in blocks if sign*z>end-.030
                    for p in (-width/2,width/2) if lo<p<hi]
            for start,stop in zip([lo,*cuts],[*cuts,hi]):
                n = int(np.ceil((stop-start)/step))
                xz.extend((start+(i+.5)*(stop-start)/n, z) for i in range(n))
                weights.extend([(upper-lower)*(stop-start)/n]*n)
    xz = np.array(xz)
    def height(parts):
        p = np.vstack(parts)
        return LinearNDInterpolator(p[:, [0, 2]], p[:, 1])(xz)
    top, back = map(height, plates.values())
    if not np.all(back > top):
        raise ValueError("Invalid interior section")
    t, w = np.polynomial.legendre.leggauss(5)
    y = (top+back)[:, None]/2 + np.outer(back-top, t)/2
    points = np.column_stack((xz[:, 0].repeat(len(t)), y.ravel(), xz[:, 1].repeat(len(t))))
    return points, np.outer((back-top)*weights, w/2).ravel()


def standing_waves(points, weights, boundary, *, matched=False, limit=CAVITY_LIMIT):
    """Rigid Neumann pressure modes by Rayleigh-Ritz on the irregular air domain."""
    lo, hi = points.min(0), points.max(0)
    degree, height, limit = (20,5,limit) if matched else (10,4,2*np.pi*1250/C)
    orders = [(i,j,k) for i in range(degree+1) for j in range(height)
              for k in range(degree+1) if 1.5*i+2*j+k <= degree]
    def basis_at(xyz, derivative=-1):
        scaled = (2*xyz-lo-hi)/(hi-lo)
        products = np.ones((len(orders), len(xyz)))
        for axis, indices in enumerate(zip(*orders)):
            n = max(indices)
            values = np.polynomial.legendre.legvander(scaled[:, axis], n)
            if axis == derivative:
                diff = np.polynomial.legendre.legder(np.eye(n+1))
                values = values[:, :-1] @ diff * (2/(hi-lo)[axis])
            products *= values[:, indices].T
        return products
    def gram(axis):
        f = basis_at(points, axis)*np.sqrt(weights/weights.sum())
        return f @ f.T
    values, vectors = eigh(sum(gram(i) for i in range(3)), gram(-1))
    # The constant mode is already represented by the shell's air
    # spring. Keep only spatial waves resolved by the basis.
    select = (values > 1e-5) & (values <= limit**2)
    return C*np.sqrt(values[select]), vectors[:, select].T @ basis_at(boundary)


def wall_forms(xyz, faces, shapes):
    """Boundary mass and tangential gradient forms of the pressure basis.

    Linear shape functions on each shell triangle. A constant field stores
    heat at the wall but has identically zero tangential shear.
    """
    a,b,c = faces.T
    e,f = xyz[b]-xyz[a], xyz[c]-xyz[a]
    area = np.linalg.norm(np.cross(e,f),axis=1)/2
    if not np.all(area>0):
        raise ValueError("Degenerate wall face")
    u,v,z = shapes[:,a],shapes[:,b],shapes[:,c]
    mass = sum((p*(area/12)) @ p.T for p in (u,v,z,u+v+z))
    dv,dz = v-u,z-u
    shear = np.zeros_like(mass)
    for es,fs in zip(e.T,f.T):
        gradient = (dv*fs-dz*es)/(2*np.sqrt(area))
        shear += gradient @ gradient.T
    return mass,shear


def wall_loss(omega, pressure, mass, shear, volume):
    """First-order diagonal perturbation from fs-feec's Wentzell wall form.

    pressure maps mass-normalized coordinates to the compression modes
    in sqrt(J). Stationary smooth walls, isothermal thin-layer limit.
    """
    viscous = np.sqrt(2*AIR_VISCOSITY/(RHO*omega))
    thermal = np.sqrt(2*.0257/(RHO*1005.*omega))
    square = lambda form: np.sum(pressure*(form @ pressure),axis=0)
    return (.4*thermal*square(mass) + viscous*(C/omega)**2*square(shear))/(2*omega*volume)


def uniform_compression(w, neck):
    # In the original wet basis the plug has zero structural stiffness.
    # K e = g (g.T e) for plug direction e, hence g including its sign.
    return w*w*neck/np.linalg.norm(w*neck)


def bore_loss(omega, neck, depth, throats):
    """Oscillating Stokes layer on each bore. The sidewall speed jump
    is the local plug speed, flow share times volume velocity over area.
    """
    drag = np.sqrt(RHO*AIR_VISCOSITY*omega/2)
    return drag*neck**2*depth*sum(p*(share/area)**2 for p,area,share in throats)


def couple_air(w, solid, ports, flux, neck, acoustic, shapes, volume, supports=(), cavity=None,
               resolved_end=0.):
    # Potential energy of each nonuniform compression is half the square
    # of (rho*c²/V)^.5 * wall displacement integral + omega_air*q_air.
    # The transpose applies the very same pressure to the shell and plug.
    links = C*np.sqrt(RHO/volume)*(shapes @ flux)
    g = np.column_stack((links, np.diag(acoustic)))
    k = np.diag(np.r_[w**2, np.zeros(len(acoustic))])+g.T @ g
    if cavity is not None:
        uniform,ratio,mass,shear,depth,throats = cavity
        k[:len(w),:len(w)] += (ratio-1)*np.outer(uniform,uniform)
    for trace, stiffness, _ in supports:
        k[:len(w),:len(w)] += stiffness*np.outer(trace,trace)
    # The aperture solve included two infinite half-spaces. Replace
    # just the resolved part of its INNER end by the actual cavity
    # waves. Unresolved flow, bore and outer end stay in the plug.
    if not 0 <= resolved_end*(neck @ neck) < 1:
        raise ValueError("Resolved air exhausts the available plug inertia")
    if resolved_end:
        inertia = np.eye(len(k))
        inertia[:len(w),:len(w)] -= resolved_end*np.outer(neck,neck)
        values, vectors = eigh(k,inertia,driver="gvd")
    else:
        values, vectors = np.linalg.eigh(k)
    if not np.all(values > 0):
        raise ValueError("Nonpositive coupled stiffness")
    omega = np.sqrt(values)
    rotation = vectors[:len(w)]
    loss = (w*solid) @ (rotation**2) / omega
    for trace, _, damping in supports:
        loss += damping*(trace @ rotation)**2
    if cavity is not None:
        pressure = np.vstack((np.sqrt(ratio)*(uniform @ rotation), g @ vectors))
        rate = wall_loss(omega, pressure, mass, shear, volume)
        rate += bore_loss(omega, neck @ rotation, depth, throats)
        if np.any((rate < 0) | (rate > .05*omega)):
            raise ValueError("Wall load outside weak perturbation range")
        # Equal resistive and reactive parts. Retain the first-order
        # negative frequency shift as well as the added loss rate.
        omega = omega-rate/2
        loss += rate
    return omega, loss, rotation.T @ ports, flux @ rotation, neck @ rotation


def timber(tag):
    pack = SHELL.parents[2]/"matdb"/"seed-v1"/tag/"properties.tsv"
    s = {r[3]:float(r[4]) for r in map(str.split,pack.read_text().splitlines())
         if r[0] == "scalar"}
    e = s["young_modulus_1"]
    eta = s["plane_stress_viscosity_11"]*s["constant_loss_reference_omega"]/e
    return e, s["shear_modulus_12"], s["density"], eta


def fittings(skins, rotation, spacing=.0125, metal=None):
    """Upper and lower blocks, laminated neck, overhanging fingerboard and scroll.

    Axes are those of the structural mesh (+Y inward, +Z toward the scroll).
    Dimensions follow Jóhannsson's full-size table, with the section and loss
    assumptions documented in data/instruments/phrases/bwv1010.md.
    """
    if metal is not None:
        spruce = maple = ebony = (metal.young, metal.shear, metal.density, metal.loss)
    else:
        maple = timber("violin-maple-sycamore-sonderegger2013-shell-laemmlein")
        spruce = timber("violin-spruce-norway-viala2020-shell")
        ebony = (14.1e9, maple[1], 1210., maple[3])
    frame = Frame()
    for sign, end, width in BLOCKS:
        ends = []
        for plate in ("top","back"):
            patches_at_end = skins[plate,sign]
            points, area, modes = [np.concatenate(part) for part in zip(*patches_at_end)]
            centre = np.array([0.,np.average(points[:,1],weights=area),sign*(end-.015)])
            fit = patch_frame(points, area, centre)
            result = fit @ modes.reshape(3*len(points),-1) @ rotation.T
            ends.append(frame.node(centre,result))
        frame.member(*ends,(0,0,1),rectangle(width,.03),spruce)
        if sign == 1:
            root = ends[0]
    # The heel fixes the start of the neck to the upper block. Work in
    # a common reference line on the glue surface. Eccentric mass and
    # stiffness both see the arm to the centroid of each layer.
    # Neck overstand measured at the upper edge. The centre of the
    # board is 11.5 mm thick at the nut, with 1 mm string clearance.
    slots, _ = setup()
    heel = np.array([0.,-.019,.190398])
    axis = np.array([0.,.018+.001+.0115,slots[0,2]])-heel
    length_to_nut = np.linalg.norm(axis)
    up = axis/length_to_nut
    depth = np.array([0.,up[2],-up[1]])
    junction = frame.node(heel,arm(heel-frame.nodes[root]) @ frame.ties[root])
    def stations(length):
        return np.linspace(0.,length,int(np.ceil(abs(length)/spacing))+1)[1:]
    for length in (length_to_nut-.580,length_to_nut):
        prev = junction
        last = 0.
        for s in stations(length):
            mid = (s+last)/2
            width = .031+(length_to_nut-mid)*(.063-.031)/.58
            node = frame.node(heel+up*s)
            h = .010
            frame.member(prev,node,depth,rectangle(width,h),ebony,-depth*h/2)
            if s > 0:
                thick = .019-.002*mid/length_to_nut
                frame.member(prev,node,depth,rectangle(.78*width,thick),maple,depth*thick/2)
            last,prev = s,node
    # Equivalent solid sections for the hollow pegbox and carved scroll.
    nut = frame.nodes[prev]
    for s in [*stations(.135), *(.135+stations(.069))]:
        node = frame.node(nut+[0.,.32*s,.9474*s])
        section = rectangle(.024,.026) if s<=.135 else rectangle(.044,.043)
        frame.member(prev,node,depth,section,maple)
        prev = node
    return frame


def linings(frame, rib, rotation, metal):
    """Two strips on each inside rim, interrupted by the end blocks."""
    points, normal, area, displacement = rib
    material = (timber("violin-spruce-norway-viala2020-shell") if metal is None
                else (metal.young, metal.shear, metal.density, metal.loss))
    width, depth = .0025, .016
    volume = 0.
    # The r24 mesh stores successive generators from top to back.
    grid = np.arange(len(points)).reshape(-1,25)
    for edge in (grid, grid[:,::-1]):
        p = points[edge[:,0]]
        into = points[edge[:,3]] - p
        outward = normal[edge[:,0]]
        centre = (p + .5*depth*into/np.linalg.norm(into,axis=1)[:,None]
                  - (.0017+width)*.5*outward)
        for side in (-1,1):
            ids = np.flatnonzero(side*centre[:,0] > 0.)
            for sign, end, span in BLOCKS:
                ids = ids[(abs(centre[ids,0]) >= span/2) | (sign*centre[ids,2] < end-.030)]
            # Start immediately after the wraparound gap in the contour.
            ids = np.roll(ids, -np.argmax((ids-np.roll(ids,1)) % len(edge)))
            def trace(i):
                at = edge.take([i-1,i,i+1], axis=0, mode="wrap")[:,:4].ravel()
                return points[at], area[at], displacement[:,at].transpose(1,2,0)
            first = len(frame.nodes)
            volume += frame.bonded_strip(centre[ids], outward[ids], map(trace,ids),
                                         width, depth, material)
            for i in range(first,len(frame.nodes)):
                frame.ties[i] = frame.ties[i] @ rotation.T
    return volume


def player_supports(xyz, flux):
    # Assumed seating and clothing contact. Take a circular patch on
    # each lower rib and the upper back. Its integrated normal motion
    # divided by area is the velocity conjugate to total contact force.
    for centre, radius in [([-.214,.061,-.355],.030),
                           ([.214,.061,-.355],.030),
                           ([.0,.135,.105],.035)]:
        distance = np.linalg.norm(xyz-centre,axis=1)
        total = flux[distance < radius].sum(axis=0)
        if not np.any(total):
            raise ValueError("Missing support patch")
        yield total/(np.pi*radius**2), *half_space(radius,1000.,1000.,.49)


def project(path, distance, lengths, elements=None, metal=None, *, lined=False, matched=False,
            mesh=DEFAULT, fixtures=None, observation=None, section_update=None):
    """Return omega, solid loss, eight work-conjugate ports and signed volume shapes."""
    if mesh is not DEFAULT and (lined or (elements and fixtures is None)):
        raise ValueError("The accessory frame requires its own specimen geometry")
    if fixtures is not None and (not elements or getattr(fixtures, "metal", None) != metal or lined):
        raise ValueError("A specimen frame needs its own sections and a beam integrator")
    wet, vectors = basis(path, mesh)
    source = mesh.table.read_bytes()
    n = len(wet)-1
    if section_update is not None:
        if metal is not None:
            raise ValueError("A material replacement must supply its own section properties")
        wet = section_update(wet, vectors, source)
    if metal is not None:
        if elements is None:
            raise ValueError("Material substitution requires the full frame")
        wet = substitute(wet, vectors, geometry(source), source, metal)
    omega, solid, neck = wet[:, :3].T
    rotation = wet[:, 3:]
    xyz, flux, top, walls = [], [], [], []
    translation = np.zeros(n)
    skins = {(name,sign): [] for name in ("top","back") for sign in (1,-1)}
    offset = 0
    for name, nodes, tri, exterior in geometry(source):
        end = offset+3*n*len(nodes)
        dry = vectors[offset:end].reshape(n, len(nodes), 3)
        offset = end
        translation += np.einsum("mij,mij->m", dry, dry)
        if name.startswith("top-"):
            top.append((nodes, tri))
        if exterior:
            walls.append(tri+sum(map(len,xyz)))
            xyz.append(nodes[:, :3])
            normals = patches(nodes,tri)
            if fixtures is not None:
                fixtures.collect(name, nodes, normals, dry)
            normal = np.einsum("mij,ij->im", dry, normals)
            flux.append(normal @ rotation.T)
            plate = name.split("-")[0]
            if lined and elements and name == "rib":
                rib = nodes[:,:3], nodes[:,3:], np.linalg.norm(normals,axis=1), dry
            if elements and fixtures is None and plate in ("top","back"):
                for sign,bound,width in BLOCKS:
                    mask = ((abs(nodes[:,0]) < width/2) & (sign*nodes[:,2] <= bound)
                            & (sign*nodes[:,2] > bound-.03))
                    if mask.any():
                        area = np.linalg.norm(normals[mask],axis=1)
                        skins[plate,sign].append((nodes[mask,:3],area,dry[:,mask].transpose(1,2,0)))
        if name == "bridge":
            at = bridge_nodes(nodes, mesh)
            axes = bow_axes(nodes[at, :2], distance, lengths, mesh)
            # Shell +y is into the instrument. Use the same local frame
            # for the loads and the work-conjugate feedback velocities.
            inward = np.column_stack((-axes[:, 1], axes[:, 0]))
            ports = rotation @ np.column_stack([
                np.einsum("mij,ij->mi", dry[:, at, :2], direction)
                for direction in (axes, inward)])
            if observation is not None:
                # Passive observers are rows of the same shape functions.
                # Carry them through every change of basis, then separate
                # them from the work ports before constructing the solver.
                ports = np.column_stack((ports, rotation @ dry.reshape(n, -1)))
            lines = source.decode().splitlines()
            feet = [list(map(int, rowsplit.split()[1:])) for r, rowsplit in
                    zip(lines, lines[2:])
                    if r.startswith("tie") and r.split()[2] == "bridge"]
            origin = nodes[np.concatenate(feet), :3].mean(axis=0)
    if offset != len(vectors):
        raise ValueError("Unexpected shell vertex count")
    throats = []
    openings = []
    for points, share in apertures(top, throats, mesh):
        xyz.append(points)
        flux.append(share[:, None]*neck)
        openings.append(np.column_stack((points[:, [0, 2]], share)))
    plane = np.vstack(openings)
    resolved_end = half_space_inertance(plane[:, :2], plane[:, 2], RHO, mesh.cavity_limit) if matched else 0.
    # The six-DOF shell also has rotation-only modes. They have no
    # translational work port, no volume flow and no physical wood loss.
    # Test squared participation at floating-point precision, including
    # the air coordinate so that an isolated plug always survives.
    participation = rotation**2 @ (translation/translation.max()) + neck**2/(neck @ neck)
    keep = participation > np.finfo(float).eps
    if not keep.all():
        print("Discarded rotation-only modes:", (~keep).sum(),
              "max excluded port displacement:", abs(ports[~keep]).max())
    xyz = np.vstack(xyz)
    volume, _, depth = next(map(float,s.split()[1:]) for s in source.decode().splitlines()
                            if s.startswith("cavity\t"))
    blocks = BLOCKS if elements and fixtures is None else ()
    points, weights = cavity_points(source, mesh.step, blocks, mesh.rib_nodes)
    if abs(weights.sum()/volume-1) > .02:
        raise ValueError("Interior quadrature disagrees with shell volume")
    cavity = None
    original = volume
    if blocks:
        blocked = np.zeros(len(points),dtype=bool)
        for sign,end,width in blocks:
            blocked |= (sign*points[:,2] > end-.030) & (abs(points[:,0]) < width/2)
        volume -= weights[blocked].sum()
        points, weights = points[~blocked], weights[~blocked]
    if fixtures is not None:
        frame, displaced, blocked = fixtures.assemble(rotation[keep], points)
        volume -= displaced
        points, weights = points[~blocked], weights[~blocked]
    acoustic, shapes = standing_waves(points, weights, xyz, matched=matched, limit=mesh.cavity_limit)
    omega,solid,ports,flux,neck = omega[keep],solid[keep],ports[keep],np.vstack(flux)[:,keep],neck[keep]
    if elements:
        uniform = uniform_compression(omega,neck)
        if fixtures is None:
            frame = fittings(skins,rotation[keep],metal=metal)
        if lined:
            volume -= linings(frame,rib,rotation[keep],metal)
        omega,solid,transform = frame.reduce(elements,omega,solid,5000.)
        ports,flux,neck = transform.T @ ports, flux @ transform, neck @ transform
    if elements or matched:
        if not elements:
            uniform = uniform_compression(omega, neck)
            transform = np.eye(len(omega))
        wall_shape = np.vstack((np.ones(len(xyz)),shapes))
        mass,shear = wall_forms(xyz,np.vstack(walls),wall_shape)
        cavity = uniform @ transform, original/volume, mass, shear, depth, throats
    supports = []
    if fixtures is not None:
        supports = list(fixtures.supports(xyz, flux))
    elif elements:
        supports = list(player_supports(xyz,flux))
    omega, solid, ports, flux, neck = couple_air(
        omega, solid, ports, flux, neck, acoustic, shapes, volume, supports, cavity, resolved_end)
    return omega, solid, ports, xyz-origin, flux, neck


def delays(samples, gain, flux):
    """Sum signed source areas into fractional travel-time bins per mode."""
    i = np.floor(samples).astype(int)
    t = samples-i
    matrix = sparse.coo_matrix((np.r_[gain*(1-t), gain*t],
                                (np.r_[i, i+1], np.tile(np.arange(len(i)), 2))))
    return matrix.tocsr() @ flux


def exterior(xyz, mesh=DEFAULT):
    """Close the shell with the two projected aperture patches for Green's identity."""
    source = mesh.table.read_bytes()
    top, area, throats = [], [], []
    for name, nodes, tri, outside in geometry(source):
        if outside:
            area.append(patches(nodes, tri))
            if len(area) == 1:
                origin = nodes[0, :3]-xyz[0]
        if name.startswith("top-"):
            top.append((nodes, tri))
    skin = sum(map(len, area))
    for _, share in apertures(top, throats, mesh):
        _, opening, fraction = throats[-1]
        area.append(share[:, None]/fraction*opening*[0., -1., 0.])
    # Keep the singularities several mesh intervals behind the surface.
    points, _ = cavity_points(source, step=mesh.pole_step, rib_nodes=mesh.rib_nodes)
    points -= origin
    poles = points[cKDTree(xyz).query(points)[0] > mesh.clearance]
    return Exterior(xyz, np.vstack(area), poles, C), skin


def radiation_loss(omega, xyz, flux, rays=128, surface=None, observation=None):
    """Outgoing power over a Fibonacci sphere, per unit modal velocity squared.

    The far field of each unit-mass mode is the spatial Fourier transform
    of its signed normal volume shape. Diagonal radiation resistance is
    included in the mechanical solve. Sum the single and double layers
    coherently before measuring power. Cross damping is omitted.
    """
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
        dt = 1/(2*RATE)
        h = delays((offset-projection)/(C*dt), np.ones(len(xyz)), flux)
        far = (h*np.exp(-1j*dt*np.outer(np.arange(len(h)), omega))).sum(axis=0)
        if surface is not None:
            far += surface.far_field(omega, (offset-projection)/(C*dt), direction, coupling, delays, dt)
        total += abs(far)**2
        if observation is not None:
            directions[i] = direction
            power[i] = RHO*omega**2*abs(far)**2/(4*np.pi*C)
    return RHO*omega**2*total/(4*np.pi*C*rays)


def modes(path, wires, elements=None, metal=None, *, lined=False, matched=False, mesh=DEFAULT,
          fixtures=None, observation=None, section_update=None):
    w, loss, ports, xyz, flux, neck = project(path, wires[:, 6], wires[:, 0], elements, metal,
                                              lined=lined, matched=matched, mesh=mesh,
                                              fixtures=fixtures, observation=observation,
                                              section_update=section_update)
    surface, skin = exterior(xyz, mesh)
    if matched:
        # The plug already pays for its exterior end. Keep the wall and
        # wall–aperture cross terms only. Require positive total inertia.
        plug = flux.copy()
        plug[:skin] = 0
        extra = surface.mass_form(w, flux, RHO)-surface.mass_form(w, plug, RHO)
        values, rotation = eigh(np.diag(w*w), np.eye(len(w))+extra, driver="gvd")
        w, ports = np.sqrt(values), rotation.T @ ports
        flux, neck = flux @ rotation, neck @ rotation
        damping = loss @ (rotation**2)
    else:
        wall = flux.copy()
        wall[skin:] = 0
        mass = 1+surface.added_mass(w, wall, RHO)
        scale = 1/np.sqrt(mass)
        w, ports = w*scale, ports*scale[:, None]
        flux, neck = flux*scale, neck*scale
        damping = loss/mass
    damping += radiation_loss(w, xyz, flux, surface=surface, observation=observation)
    if observation is not None:
        observation["bridge"] = ports[:, 8:].reshape(len(w), -1, 3).copy()
        ports = ports[:, :8]
    body = np.column_stack((w, damping, ports))
    if not np.all(np.isfinite(body)) or not np.all(damping > 0) or np.linalg.matrix_rank(ports) != 8:
        raise ValueError("Expected four independent notches in two planes")
    return body, xyz, flux, neck, surface


def kernels(body, observation, acceleration=True, *, rate=RATE):
    """Discrete unit-force Green functions from the Rust modal recurrence.

    Propagation commutes with each linear modal equation. Apply delays to
    its unit impulse before integrating to avoid a full score × modes array.
    """
    omega, loss = body[:, :2].T
    w = omega/rate
    alpha = np.sin(w)*loss/(2*omega)
    b = alpha/(loss*(1+alpha))
    a1, a2 = -2*np.cos(w)/(1+alpha), (1-alpha)/(1+alpha)
    # Each pole envelope falls to 1e-9. Bound memory even if a future
    # reduction contains very weakly damped or overdamped modes.
    if np.any((a2 <= 0) | (a2 >= 1) | (a1*a1 >= 4*a2)):
        raise ValueError("Expected underdamped shell modes")
    count = np.ceil(2*np.log(1e-9)/np.log(a2)).astype(int)+len(observation)+3
    # Metal frame modes can store energy for minutes. Keep their full
    # decay. Eight float64 port kernels at the limit occupy 528 MiB.
    if count.max() > 180*rate:
        raise ValueError("Receiver impulse exceeds 180 seconds")
    result = np.zeros((body.shape[1]-2, count.max()))
    for i, n in enumerate(count):
        src = np.zeros(n)
        src[:len(observation)] = observation[:, i]
        velocity = signal.lfilter([b[i], 0., -b[i]], [1., a1[i], a2[i]], src)
        value = rate*np.diff(velocity, prepend=0.) if acceleration else velocity
        result[:, :n] += body[i, 2:, None]*value
    return result


def response(forces, kernel):
    result = np.zeros(len(forces))
    for force, impulse in zip(forces.T, kernel, strict=True):
        result += signal.oaconvolve(force, impulse)[:len(force)]
    return result


def propagation(model, point, far=False, *, rate=RATE):
    """Retarded surface and aperture terms, one column per shell mode."""
    _, xyz, flux, _, *surface = model
    # A distant ray is referenced to a one-metre plane perpendicular
    # to the direction. The image carries its own 1/R factor.
    distance = 1-xyz @ point if far else np.linalg.norm(xyz-point, axis=1)
    radius = np.ones(len(xyz)) if far else distance
    # The adjacent velocity difference observes acceleration half a sample
    # behind the clock, so subtract that half-step from the travel time.
    samples, gain = distance*rate/C-.5, RHO/(4*np.pi*radius)
    h = delays(samples, gain, flux)
    if surface:
        direction = point if far else (point-xyz)/distance[:, None]
        combined = surface[0].impulse(samples, gain, direction, 0. if far else 1/distance,
                                      flux, delays, rate)
        combined[:len(h)] += h
        h = combined
    return h


def receiver(model, point, far=False):
    return kernels(model[0], propagation(model, point, far))


def microphone(model, forces, angle):
    return response(forces, receiver(model, [np.sin(angle), -np.cos(angle), 0.]))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Join overlapping shell solves, in increasing order")
    parser.add_argument("output", type=Path)
    parser.add_argument("bands", type=Path, nargs="+")
    args = parser.parse_args()
    combine(args.bands, args.output)

