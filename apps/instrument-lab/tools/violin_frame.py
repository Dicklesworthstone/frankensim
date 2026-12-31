"""Il Cannone's fittings and measured bridge sections. SI at the frame boundary."""
import numpy as np

from radiating_surface import geometry
from elastic_alloy import properties
from elastic_attachment import (Frame, arm, longitudinal_section as timber, rectangle,
                                supported_patches, wave_supports)
from section_variation import vary_thickness

# Two spruce blocks. The scan separates the lower but not the upper
# block. The latter is an assumed rectangular mortise support.
BLOCKS = ((.081, .034, .014), (-.256, .031, .011))


def bridge_depth(source, y, area, nominal):
    """Mean occupied depth at each triangle centroid, conserving mesh volume."""
    height, section = np.loadtxt(source/"bridge-sections.tsv", skiprows=2, usecols=(0, 1)).T
    row, left, right = np.loadtxt(source/"bridge-silhouette.tsv", skiprows=2).T
    levels, index = np.unique(row, return_inverse=True)
    # A span across the entire outline would include the heart, kidneys
    # and the gap between the feet. Sum only runs occupied by maple.
    width = np.bincount(index, right-left)
    inside = (height >= levels.min()) & (height <= levels.max())
    depth = section[inside]/np.interp(height[inside], levels, width)
    t = np.interp(1000*y, height[inside], depth)*.001
    if not np.all(np.isfinite(t) & (t > 0)) or not np.all(area > 0):
        raise ValueError("Invalid bridge section")
    return t*(nominal*area.sum()/(area @ t))


def bridge_sections(source, nodes, tri, nominal):
    """Use the seated feet for both the shell area and the drawing."""
    points = nodes[tri, :2]
    edges = points[:, 1:]-points[:, :1]
    area = abs(np.linalg.det(edges))/2
    return edges, area, bridge_depth(source, points[:, :, 1].mean(axis=1), area, nominal)


class Fittings:
    def __init__(self, source, *, rim=True, held=True, metal=None, recoil=False, densities=None,
                 supports=None):
        self.source = source
        self.contacts = supports
        self.densities = densities
        self.areal_mass = {} if recoil else None
        self.rim, self.held = rim, held
        self.patches = {(s, z): [] for s in ("top", "back") for z, _, _ in BLOCKS}
        self.metal = metal
        if metal is None:
            self.maple = timber("violin-maple-sycamore-sonderegger2013-shell-laemmlein")
            self.spruce = timber("violin-spruce-norway-viala2020-shell")
            self.board = 14.1e9, self.maple[1], 1210., self.maple[3]
        else:
            self.maple = self.spruce = self.board = (metal.young, metal.shear, metal.density, metal.loss)
        self.volumes = {s[0]: float(s[1])*1e-9 for s in
                        (r.split() for r in (source/"part-volumes.tsv").read_text().splitlines()[2:])}

    def taper(self, wet, vectors, source):
        """Reproject changes to translational inertia, membrane energy and loss.

        Only the difference from the uniform section enters the original
        mass-normalized basis. Retain its bending and rotary terms because
        FSHELL01 exports translations alone. The cavity spring stays in K.
        """
        size = len(wet)-1
        start = 0
        for name, nodes, tri, _ in geometry(source):
            end = start+3*size*len(nodes)
            if name == "bridge":
                dry = vectors[start:end].reshape(size, len(nodes), 3).transpose(1, 2, 0)
                break
            start = end
        else:
            raise ValueError("Missing bridge")
        rows = iter(source.decode().splitlines())
        nominal = next(float(s.split()[3]) for s in rows if s.startswith("component\tbridge\t"))
        # The fibre direction of the same wood follows on the next row.
        grain = np.array(next(rows).split()[1:4], float)
        if grain[2] != 0.:
            raise ValueError("Bridge fibres outside its plane")
        edges, area, depth = bridge_sections(self.source, nodes, tri, nominal)
        dv = area*(depth-nominal)
        # The signed volume change redistributes the maple of the
        # original shell basis. The neck has a separate material card.
        get = properties("violin-maple-sycamore-sonderegger2013-shell")
        if self.areal_mass is not None:
            density = {"maple": get("density", "kg/m^3"), "spruce": self.spruce[2]}
            if self.densities is not None:
                density.update(self.densities)
            for line in source.decode().splitlines():
                if line.startswith("component\t"):
                    _, name, tag, gauge, *_ = line.split()
                    self.areal_mass[name] = density[tag]*(depth if name == "bridge" else float(gauge))
        return vary_thickness(wet, edges, (dry @ wet[:, 3:].T)[tri], dv, get, grain[:2])

    def collect(self, name, nodes, normals, modes):
        p = nodes[:, :3]
        area = np.linalg.norm(normals, axis=1)
        plate = name.split("-")[0]
        if name == "rib":
            self.ribs = (p, nodes[:, 3:], area, modes)
        if plate in ("top", "back"):
            for z, width, depth in BLOCKS:
                inside = (abs(p[:, 0]) < width/2) & (abs(p[:, 2]-z) < depth/2)
                if inside.any():
                    self.patches[plate, z].append((p[inside], area[inside],
                                                   modes[:, inside].transpose(1, 2, 0)))

    def assemble(self, rotation, points):
        frame = Frame()
        blocked = np.zeros(len(points), bool)
        displaced = 0.
        for z, width, depth in BLOCKS:
            ends = []
            for plate in ("top", "back"):
                ends.append(frame.patch_node(self.patches[plate, z], 0., z, rotation))
            length = np.linalg.norm(frame.nodes[ends[0]]-frame.nodes[ends[1]])
            volume = self.volumes["tail-block"] if z < 0 else width*depth*length
            frame.member(*ends, (0, 0, 1), rectangle(width, volume/(length*width)), self.spruce)
            blocked |= (abs(points[:, 0]) < width/2) & (abs(points[:, 2]-z) < depth/2)
            displaced += volume
            if z > 0:
                self.neck(frame, ends[0])
        if self.rim:
            displaced += self.linings(frame, rotation)
        return frame, displaced, blocked

    def neck(self, frame, root):
        # Equivalent-area sections. The two layers share translations and
        # rotations along their glue line and have distinct eccentricities.
        # Preserve each CT volume on the discretized centre line, including
        # the heavy scroll. No extra lumped scroll or fingerboard mass.
        a, b = -.05024, .3238
        stations = np.r_[np.linspace(a, .09, 16), np.linspace(.09, .22284, 15)[1:],
                         np.linspace(.22284, b, 12)[1:]]
        neck, board = (np.loadtxt(self.source/(s+"-sections.tsv"), skiprows=2)
                       for s in ("neck", "fingerboard"))

        def section(rows, z):
            return np.array([np.interp(z*1000, rows[:, 0], col) for col in rows.T])*.001

        def line(z):
            _, _, x, _, _, _, _, y = section(board, z)
            if z > .22284:
                _, _, x, y, *_ = section(neck, z)
            return np.array([x, y, z])

        line_nodes = []
        for z in stations:
            p = line(z)
            tie = arm(p-frame.nodes[root]) @ frame.ties[root] if z == .09 else None
            line_nodes.append(frame.node(p, tie))
        for rows, name, material in [(board, "fingerboard", self.board), (neck, "neck", self.maple)]:
            pieces = []
            for i, z in enumerate(.5*(stations[1:]+stations[:-1])):
                if (name == "neck" and z < .09) or (name == "fingerboard" and z > .22284):
                    continue
                _, area, x, y, lo, hi, *_ = section(rows, z)
                p, q = line(stations[i]), line(stations[i+1])
                span = np.linalg.norm(q-p)
                offset = np.array([x, y, z])-.5*(p+q)
                pieces.append((i, hi-lo, offset, area*.001, span))
            factor = self.volumes[name]/sum(area*length for _, _, _, area, length in pieces)
            for i, width, offset, area, _ in pieces:
                frame.member(line_nodes[i], line_nodes[i+1], (0, 1, 0),
                             rectangle(width, area*factor/width), material, offset)

    def linings(self, frame, rotation):
        # Two bonded contours. Recover effective depth from the radial
        # sections and width from the segmented total volume. The separate
        # end blocks already occupy the gap in each contour.
        p, normal, area, dry = self.ribs
        ring = np.arange(len(p)).reshape(-1, 8)
        sections = np.genfromtxt(self.source/"linings-sections.tsv", skip_header=2, delimiter="\t")
        heights = np.r_[sections[:, 7]-sections[:, 6], sections[:, 13]-sections[:, 12]]
        depth = np.median(heights[heights > 0])*.001
        groups = []
        for edge in (ring, ring[:, ::-1]):
            start = p[edge[:, 0]]
            inward = p[edge[:, 2]]-start
            seam = start+.5*depth*inward/np.linalg.norm(inward, axis=1)[:, None]
            outward = normal[edge[:, 0]]
            for sign in (-1, 1):
                ids = np.flatnonzero(sign*seam[:, 0] > 0)
                for z, width, d in BLOCKS:
                    ids = ids[(abs(seam[ids, 2]-z) > d/2) | (abs(seam[ids, 0]) > width/2)]
                ids = np.roll(ids, -np.argmax((ids-np.roll(ids, 1)) % len(edge)))
                groups.append((edge, seam, outward, ids))
        width = .002
        for _ in range(5):
            rows = [(seam[ids]-(.001499+width)*.5*n[ids]) for _, seam, n, ids in groups]
            width = self.volumes["linings"]/(depth*sum(
                np.linalg.norm(np.diff(row, axis=0), axis=1).sum() for row in rows))
        volume = 0.
        for row, (edge, _, outward, ids) in zip(rows, groups, strict=True):
            volume += frame.bonded_edge(row, outward[ids], edge[:, :3], ids,
                                        (p, area, dry), rotation, width, depth, self.spruce)
        return volume

    def supports(self, xyz, flux):
        if not self.held:
            return
        if self.contacts is None:
            # Keep the matched material studies on the original support.
            footprints = [([-.040, -.014, -.229], .016), ([.022, .030, -.216], .024)]
            yield from supported_patches(xyz, flux, footprints, 1000., 1000., .49)
            return
        sites = (self.contacts["jaw"], self.contacts["shoulder"])
        patches = ((s["centre_m"], s["radius_m"], s["speed_m_s"]) for s in sites)
        yield from wave_supports(xyz, flux, patches, self.contacts["density_kg_m3"],
                                 self.contacts["poisson"])
