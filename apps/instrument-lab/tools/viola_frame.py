"""Attachment geometry for the viola shell, in metres, +Y toward the back."""
import numpy as np

from elastic_attachment import (Frame, arm, corner_fill, inside, longitudinal_section,
                                rectangle, solid, wave_supports)
from elastic_alloy import properties
from perforated_shell import areal_mass
from radiating_surface import geometry
from cello_shell import WOODS
from viola import NUT, BRIDGE, BOARD, RADIUS

# Jóhannsson, Medium. The z positions follow the ends of this shell's rib ring.
ENDS = ((.092, .050, .018), (-.293, .045, .018))
HEEL = .101
NUT_Z = NUT[2, 2]
# Centreline of the board glue surface, with separate crown, edge and
# string clearance. The taper is the distance measured along the board.
AXIS = BRIDGE.mean(axis=0)-NUT.mean(axis=0)
AXIS /= np.linalg.norm(AXIS)
TIP = NUT_Z+BOARD*AXIS[2]


def board(z):
    t = (z-NUT_Z)/(TIP-NUT_Z)
    width = .0245+t*(.045-.0245)
    crown = RADIUS-np.sqrt(RADIUS**2-(.5*width)**2)
    y = (z-NUT_Z)*AXIS[1]/AXIS[2]+.0005+.004*t
    return width, y, crown


def neck(frame, root, maple, ebony):
    """Equivalent-area beam sections at the glue line. Scroll and pegs
    beyond the nut are a stepped maple section. No static preload solve.
    """
    stations = np.r_[np.linspace(TIP, HEEL, 15), np.linspace(HEEL, NUT_Z, 17)[1:],
                     NUT_Z+np.arange(1, 13)*.01]
    line = []
    for z in stations:
        _, y, crown = board(min(z, NUT_Z))
        p = np.array([0., y+.006+crown+.23*max(0., z-NUT_Z), z])
        tie = arm(p-frame.nodes[root]) @ frame.ties[root] if z == HEEL else None
        line.append(frame.node(p, tie))

    for i, z in enumerate(.5*(stations[1:]+stations[:-1])):
        def add(width, depth, wood, lever):
            frame.member(line[i], line[i+1], (0, 1, 0), rectangle(width, depth),
                         wood, (0., lever, 0.))

        if z < NUT_Z:
            width, _, crown = board(z)
            depth = .006+2*crown/3
            add(width, depth, ebony, -.5*depth)
            if z > HEEL:
                # Rounded grip and deepening mortise under the board.
                depth = .019+.001*(z-HEEL)/(NUT_Z-HEEL)+.021*max(0., 1-(z-HEEL)/.024)
                add(width, np.pi/4*depth, maple, .42*depth)
        elif z < NUT_Z+.075:
            add(.022, .015, maple, .009)
        else:
            add(.030, .021, maple, .004)


class Fittings:
    """Positions, material references and attachments only. Frame.reduce
    performs the common recoil and beam solve for wood and metal alike.
    """
    def __init__(self, mesh, metal):
        self.metal = metal
        if metal is None:
            self.spruce = longitudinal_section(WOODS["spruce"])
            self.maple = longitudinal_section(WOODS["maple"])
            self.board = (14.1e9, self.maple[1], 1210., self.maple[3])
        else:
            self.spruce = self.maple = self.board = (metal.young, metal.shear, metal.density, metal.loss)
        src = mesh.table.read_bytes()
        self.areal_mass = areal_mass(src, dict(spruce=self.spruce[2], maple=self.maple[2]))
        self.layers = mesh.rib_nodes
        ribs = next(nodes for name, nodes, _, _ in geometry(src) if name == "rib")
        ring = ribs[:, :3].reshape(-1, self.layers, 3).mean(axis=1)[:, [0, 2]]
        waist = -.085
        self.corners = [corner_fill(ring, lambda x, z: (side*x > 0) & (end*(z-waist) > 0), width)
                        for side in (-1, 1) for end, width in [(1, .022), (-1, .024)]]
        self.seats = {(skin, i): [] for skin in ("top", "back") for i in range(6)}

    def seats_at(self, p):
        x, z = p[:, 0], p[:, 2]
        for centre, width, length in ENDS:
            yield (abs(x) <= width/2) & (abs(z-centre) <= length/2)
        for outline in self.corners:
            yield inside(outline, p[:, [0, 2]])

    def collect(self, name, nodes, normals, dry):
        side = name.split("-")[0]
        p = nodes[:, :3]
        area = np.linalg.norm(normals, axis=1)
        if side in ("top", "back"):
            for i, mask in enumerate(self.seats_at(p)):
                if mask.any():
                    self.seats[side, i].append((p[mask], area[mask], dry[:, mask].transpose(1, 2, 0)))
        if name == "rib":
            self.ribs = p, nodes[:, 3:], area, dry

    def assemble(self, rotation, points):
        frame = Frame()
        blocks = [((0., z), [0., 1.], rectangle(width, length)) for z, width, length in ENDS]
        blocks.extend(map(solid, self.corners))
        displaced = 0.
        for i, ((x, z), axis, section) in enumerate(blocks):
            u, v = (frame.patch_node(self.seats[plate, i], x, z, rotation)
                    for plate in ("top", "back"))
            frame.member(u, v, (axis[0], 0., axis[1]), section, self.spruce)
            displaced += section[0]*np.linalg.norm(frame.nodes[u]-frame.nodes[v])
            if i == 0:
                neck(frame, u, self.maple, self.board)
        p, normals, area, dry = self.ribs
        indices = np.arange(len(p)).reshape(-1, self.layers)
        width, height = .002, .008
        for edge in (indices, indices[:, ::-1]):
            q = p[edge[:, 0]]
            across = p[edge[:, 2]]-q
            outward = normals[edge[:, 0]]
            # Centroid is half a rib thickness plus one half lining width within.
            centre = q+.5*height*across/np.linalg.norm(across, axis=1)[:, None]-.0015*outward
            free = ~np.logical_or.reduce(list(self.seats_at(centre)))
            ids = np.flatnonzero(free)
            ids = np.roll(ids, -np.argmax((ids-np.roll(ids, 1)) % len(edge)))
            for run in np.split(ids, np.flatnonzero(np.diff(ids) % len(edge) != 1)+1):
                if len(run) >= 2:
                    displaced += frame.bonded_edge(centre[run], outward[run], edge[:, :3],
                                                    run, (p, area, dry), rotation,
                                                    width, height, self.spruce)
        return frame, displaced, np.logical_or.reduce(list(self.seats_at(points)))

    @staticmethod
    def supports(xyz, flux):
        # Jaw and shoulder on the lower bout. Shear wave speeds from the
        # human tissue proxies in descriptions/violin/cannone-live.json.
        pads = [([-.039, -.012, -.261], .016, 2.45), ([.026, .046, -.249], .024, 3.20)]
        yield from wave_supports(xyz, flux, pads, 1000., .49)
