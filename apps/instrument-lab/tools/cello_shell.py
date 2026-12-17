"""Offline projection of fs-couple's signed structural and air modes onto receivers."""
import struct

import numpy as np
from scipy import signal, sparse

from cello_receiver import SHELL, C, RHO, RATE

TABLE = SHELL / "shell-assembly-h12.5-outline-r24-bem.tsv"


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


def apertures(top):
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
    holes = sorted((k for k, p in loops.items() if .10 < np.ptp(p[:, 2]) < .16),
                   key=lambda k: loops[k][:, 0].mean())
    if len(holes) != 2:
        raise ValueError("Expected two f-holes in the assembled top")
    data = SHELL/"top-plate-fhole-conductance-outline-r24.tsv"
    k = np.array([float(r.split()[9]) for r in data.read_text().splitlines() if "-at-pair-bore" in r])
    # Cut the opening into horizontal strips, using boundary crossings to
    # retain the separate eyes and wings of the traced holes.
    for label, share in zip(holes, k/k.sum(), strict=True):
        hole = loops[label]
        mask = labels[i] == label
        a, b = xyz[i[mask]], xyz[j[mask]]
        points, widths = [], []
        for z in np.arange(hole[:, 2].min()+.001, hole[:, 2].max(), .002):
            hit = (a[:, 2] > z) != (b[:, 2] > z)
            d = b[hit]-a[hit]
            cuts = a[hit]+d*((z-a[hit, 2])/d[:, 2])[:, None]
            for left, right in cuts[cuts[:, 0].argsort()].reshape(-1, 2, 3):
                points.append((left+right)/2)
                widths.append(right[0]-left[0])
        yield np.array(points), share*np.array(widths)/sum(widths)


def basis(path):
    with path.open("rb") as f:
        magic, size, n, vertices = struct.unpack("<8sQQQ", f.read(32))
        source = TABLE.read_bytes()
        if magic != b"FSHELL01" or size != len(source) or f.read(size) != source or not 1 <= n <= 1024:
            raise ValueError("This basis does not belong to the studio shell")
        wet = np.fromfile(f, "<f8", (n+1)*(n+3)).reshape(n+1, n+3)
        if vertices != 17733 or not np.all(np.diff(wet[:, 0]) > 0):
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


def bow_axes(notches, distance, lengths):
    """Transverse polarization at the hair, in C G D A order (shell X,Y)."""
    # Use the displayed nut geometry. Interior tangents bisect adjacent
    # double-stop planes. Extrapolate the turn at each outer string.
    nuts = np.column_stack((notches[:, 0]*.52, np.full(4, -.042)))
    points = notches+(nuts-notches)*(distance/lengths)[:, None]
    dx, dy = np.diff(points, axis=0).T
    a, b, c = np.arctan2(dy, dx)
    angles = np.array([3*a-b, a+b, b+c, 3*c-b])/2
    return np.column_stack((np.cos(angles), np.sin(angles)))


def project(path, distance, lengths):
    """Return omega, solid loss, four work-conjugate ports and signed volume shapes."""
    wet, vectors = basis(path)
    source = TABLE.read_bytes()
    omega, solid, neck = wet[:, :3].T
    rotation = wet[:, 3:]
    xyz, flux, top = [], [], []
    n = len(wet)-1
    translation = np.zeros(n)
    offset = 0
    for name, nodes, tri, exterior in geometry(source):
        end = offset+3*n*len(nodes)
        dry = vectors[offset:end].reshape(n, len(nodes), 3)
        offset = end
        translation += np.einsum("mij,mij->m", dry, dry)
        if name.startswith("top-"):
            top.append((nodes, tri))
        if exterior:
            xyz.append(nodes[:, :3])
            normal = np.einsum("mij,ij->im", dry, patches(nodes, tri))
            flux.append(normal @ rotation.T)
        if name == "bridge":
            rows = (SHELL/"cello-quartet.assembly").read_text().splitlines()
            notch = np.array(sorted([list(map(float, r.split()[1:])) for r in rows
                                     if r.startswith("bridge ")]))
            d = np.linalg.norm(nodes[None, :, :2]-notch[:, None, :], axis=2)
            at = d.argmin(axis=1)
            if len(set(at)) != 4 or d.min(axis=1).max() > .0021:
                raise ValueError("Invalid bridge contacts")
            axes = bow_axes(nodes[at, :2], distance, lengths)
            ports = rotation @ np.einsum("mij,ij->mi", dry[:, at, :2], axes)
            lines = source.decode().splitlines()
            feet = [list(map(int, rowsplit.split()[1:])) for r, rowsplit in
                    zip(lines, lines[2:])
                    if r.startswith("tie") and r.split()[2] == "bridge"]
            origin = nodes[np.ravel(feet), :3].mean(axis=0)
    if offset != len(vectors):
        raise ValueError("Unexpected shell vertex count")
    for points, share in apertures(top):
        xyz.append(points)
        flux.append(share[:, None]*neck)
    # The six-DOF shell also has rotation-only modes. They have no
    # translational work port, no volume flow and no physical wood loss.
    # Test squared participation at floating-point precision, including
    # the air coordinate so that an isolated plug always survives.
    participation = rotation**2 @ (translation/translation.max()) + neck**2/(neck @ neck)
    keep = participation > np.finfo(float).eps
    if not keep.all():
        print("Discarded rotation-only modes:", (~keep).sum(),
              "max excluded port displacement:", abs(ports[~keep]).max())
    return omega[keep], solid[keep], ports[keep], np.vstack(xyz)-origin, np.vstack(flux)[:, keep], neck[keep]


def delays(samples, gain, flux):
    """Sum signed source areas into fractional travel-time bins per mode."""
    i = np.floor(samples).astype(int)
    t = samples-i
    matrix = sparse.coo_matrix((np.r_[gain*(1-t), gain*t],
                                (np.r_[i, i+1], np.tile(np.arange(len(i)), 2))))
    return matrix.tocsr() @ flux


def radiation_loss(omega, xyz, flux, rays=128):
    """Outgoing power over a Fibonacci sphere, per unit modal velocity squared.

    The far field of each unit-mass mode is the spatial Fourier transform
    of its signed normal volume shape. Diagonal radiation resistance is
    included in the mechanical solve. Cross damping and added mass omitted.
    """
    total = np.zeros(len(omega))
    offset = np.linalg.norm(xyz, axis=1).max()
    for i in range(rays):
        z = (2*i+1)/rays-1
        t = np.pi*(3-np.sqrt(5))*i
        r = np.sqrt(1-z*z)
        projection = xyz @ [r*np.sin(t), r*np.cos(t), z]
        # A common time shift rotates every phasor by the same angle.
        dt = 1/(2*RATE)
        h = delays((offset-projection)/(C*dt), np.ones(len(xyz)), flux)
        far = (h*np.exp(-1j*dt*np.outer(np.arange(len(h)), omega))).sum(axis=0)
        total += abs(far)**2
    return RHO*omega**2*total/(4*np.pi*C*rays)


def modes(path, wires):
    w, loss, ports, xyz, flux, neck = project(path, wires[:, 6], wires[:, 0])
    damping = loss+radiation_loss(w, xyz, flux)
    body = np.column_stack((w, damping, ports))
    if not np.all(np.isfinite(body)) or not np.all(damping > 0) or np.linalg.matrix_rank(ports) != 4:
        raise ValueError("Expected a passive shell with four independent notches")
    return body, xyz, flux, neck


def kernels(body, observation, acceleration=True):
    """Discrete unit-force Green functions from the Rust modal recurrence.

    Propagation commutes with each linear modal equation. Apply delays to
    its unit impulse before integrating to avoid a full score × modes array.
    """
    omega, loss = body[:, :2].T
    w = omega/RATE
    alpha = np.sin(w)*loss/(2*omega)
    b = alpha/(loss*(1+alpha))
    a1, a2 = -2*np.cos(w)/(1+alpha), (1-alpha)/(1+alpha)
    # Each pole envelope falls to 1e-9. Bound memory even if a future
    # reduction contains very weakly damped or overdamped modes.
    if np.any((a2 <= 0) | (a2 >= 1) | (a1*a1 >= 4*a2)):
        raise ValueError("Expected underdamped shell modes")
    count = np.ceil(2*np.log(1e-9)/np.log(a2)).astype(int)+len(observation)+3
    if count.max() > 12*RATE:
        raise ValueError("Receiver impulse exceeds 12 seconds")
    result = np.zeros((4, count.max()))
    for i, n in enumerate(count):
        src = np.zeros(n)
        src[:len(observation)] = observation[:, i]
        velocity = signal.lfilter([b[i], 0., -b[i]], [1., a1[i], a2[i]], src)
        value = RATE*np.diff(velocity, prepend=0.) if acceleration else velocity
        result[:, :n] += body[i, 2:, None]*value
    return result


def response(forces, kernel):
    result = np.zeros(len(forces))
    for force, impulse in zip(forces.T, kernel, strict=True):
        result += signal.oaconvolve(force, impulse)[:len(force)]
    return result


def receiver(model, point, far=False):
    body, xyz, flux, _ = model
    # A distant ray is referenced to a one-metre plane perpendicular
    # to the direction. The image carries its own 1/R factor.
    distance = 1-xyz @ point if far else np.linalg.norm(xyz-point, axis=1)
    radius = np.ones(len(xyz)) if far else distance
    # The adjacent velocity difference observes acceleration half a sample
    # behind the clock, so subtract that half-step from the travel time.
    h = delays(distance*RATE/C-.5, RHO/(4*np.pi*radius), flux)
    return kernels(body, h)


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

