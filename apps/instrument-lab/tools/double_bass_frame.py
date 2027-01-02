"""Member layout for the 1130 mm bass. Positions in the shell's XYZ frame.

The attached beams, mass, recoil and reduction belong to fs-plate and
elastic_attachment. Construction choices are in the recital notes.
"""
import numpy as np

from double_bass import (NUT, NUT_WIDTH, NUT_Y, BRIDGE, BOARD, RADIUS, SCALE, SPEC, TIP_WIDTH,
                         instrument)
from double_bass_bridge import RADIUS as CROWN, crest
from cello_shell import WOODS
from elastic_attachment import (Frame, arm, corner_fill, inside, longitudinal_section,
                                rectangle, solid, wave_supports)
from perforated_shell import areal_mass
from radiating_surface import geometry

BLOCKS = ((.251, .150, .052), (-.804, .120, .050))
HEEL = .285
ZERO = NUT[0, 2]
AXIS = (BRIDGE-NUT).mean(axis=0)
AXIS /= np.linalg.norm(AXIS)
END = ZERO + BOARD*AXIS[2]
PIN = (.096, -.999)
MECHANISMS = (.034, .079, .124, .169)
# A single board dressed to the wound set. Retain that cut on the alloy
# experiment, including the extra clearance of its finer bass wire.
GAUGE = np.polynomial.Polynomial.fit(NUT[:,0]/NUT[-1,0], instrument()[1], 3)


def surface(z, x):
    """Rule each line of the fingerboard along its own nut-to-crown ray."""
    t = (z-ZERO)/(BRIDGE[0,2]-ZERO)
    nut, foot = NUT[-1,0], BRIDGE[-1,0]
    across = x/((1-t)*nut+t*foot)
    start = NUT_Y+RADIUS-np.sqrt(RADIUS**2-(across*nut)**2)
    end = -.001*crest(across*foot*1000)
    # The input rays are centre lines. Offset by the wire radius normal
    # to the ruled sheet. A plain vertical offset lets the low winding
    # cut into the sloping board. Give the nut a little extra relief.
    left = across*nut**2/np.sqrt(RADIUS**2-(across*nut)**2)
    right = across*foot**2/np.sqrt((.001*CROWN)**2-(across*foot)**2)+foot*3/85
    dx = ((1-t)*left+t*right)/((1-t)*nut+t*foot)
    dz = (end-start-dx*across*(foot-nut))/(BRIDGE[0,2]-ZERO)
    relief = GAUGE(across)*np.sqrt(1.+dx*dx+dz*dz)+.00030*np.exp(-SCALE*t/.036)
    return (1-t)*start+t*end+relief+SPEC["clearance_slope"]*SCALE*t/abs(AXIS[2])


def board(z):
    """Width, height at the centre of the playing surface, height of the flat."""
    t = (z-ZERO)/(END-ZERO)
    width = NUT_WIDTH + t*(TIP_WIDTH-NUT_WIDTH)
    face = surface(z, 0.)
    sides = surface(z, np.array([-.5,.5])*width)
    return width, face, sides.mean()+.011


def section(z):
    width, face, flat = board(z)
    offsets = surface(z, np.linspace(-width/2,width/2,49))-face
    return [z,width,face,flat,offsets.round(9).tolist()]


def head(z):
    """Line through the stepped box and volute."""
    s = z-ZERO
    return np.array([0., board(ZERO)[2]+.018+.38*s+.035*max(0., (s-.17)/.106), z])


class Fittings:
    def __init__(self, mesh, metal):
        self.metal = metal
        self.maple = longitudinal_section(WOODS["maple"])
        self.spruce = longitudinal_section(WOODS["spruce"])
        self.ebony = 14.1e9, self.maple[1], 1210., self.maple[3]
        self.brass = 100e9, 37e9, 8520., .001
        self.steel = 200e9, 77e9, 7850., .001
        if metal is not None:
            alloy = metal.young, metal.shear, metal.density, metal.loss
            self.maple = self.spruce = self.ebony = self.brass = self.steel = alloy
        src = mesh.table.read_bytes()
        self.areal_mass = areal_mass(src, dict(spruce=self.spruce[2], maple=self.maple[2]))
        self.layers = mesh.rib_nodes
        rib = next(n for name, n, _, _ in geometry(src) if name == "rib")
        perimeter = rib[:, :3].reshape(-1, self.layers, 3).mean(axis=1)[:, [0, 2]]
        # Stay on the inward turns either side of each C bout.
        self.corners = []
        for side in (-1, 1):
            for end, width in [(1, .068), (-1, .079)]:
                def select(x, z):
                    return (side*x > .105) & (end*(z+.245) > 0.) & (abs(z+.245) < .252)
                self.corners.append(corner_fill(perimeter, select, width, reach=.027))
        self.seats = {(p, k): [] for p in ("top", "back") for k in range(6)}

    def masks(self, xyz):
        x, _, z = xyz.T
        for at, width, length in BLOCKS:
            yield (abs(x) <= width/2) & (abs(z-at) <= length/2)
        for corner in self.corners:
            yield inside(corner, xyz[:, [0, 2]])

    def collect(self, name, nodes, normals, dry):
        p = nodes[:, :3]
        area = np.linalg.norm(normals, axis=1)
        side = name.partition("-")[0]
        if side in ("top", "back"):
            for i, select in enumerate(self.masks(p)):
                if select.any():
                    self.seats[side, i].append((p[select], area[select],
                                                dry[:, select].transpose(1, 2, 0)))
        elif name == "rib":
            self.rim = p, nodes[:, 3:], area, dry

    def neck(self, frame, root):
        zs = np.r_[np.linspace(END, HEEL, 18), np.linspace(HEEL, ZERO, 16)[1:],
                   ZERO+np.array([.012, *MECHANISMS, .193, .220, .25, .276])]
        ids = []
        for z in zs:
            p = np.array([0., board(z)[2], z]) if z <= ZERO else head(z)
            tie = arm(p-frame.nodes[root]) @ frame.ties[root] if z == HEEL else None
            ids.append(frame.node(p, tie))
        for a, b, z in zip(ids[:-1], ids[1:], .5*(zs[1:]+zs[:-1]), strict=True):
            def piece(width, depth, wood, y, x=0.):
                frame.member(a, b, (0, 1, 0), rectangle(width, depth), wood, (x, y, 0))
            if z < ZERO:
                width, face, flat = board(z)
                depth = .011+2*(flat-face-.011)/3
                piece(width, depth, self.ebony, -.5*depth)
                if z >= HEEL:
                    grip = .040+.010*(ZERO-z)/(ZERO-HEEL)+.052*max(0., 1-(z-HEEL)/.066)
                    piece(.91*width, .83*grip, self.maple, .42*grip)
            elif z < ZERO+.193:
                # Two cheeks, a thin back and a pair of geared plates.
                width = .065-.015*(z-ZERO)/.193
                for side in (-1, 1):
                    piece(.010, .049, self.maple, -.006, side*(width-.010)/2)
                    piece(.003, .028, self.brass, -.003, side*(width+.003)/2)
                piece(width-.020, .010, self.maple, .013)
                if z < ZERO+.012:
                    piece(.047, .015, self.ebony, -.026)
            else:
                piece(.056, .060, self.maple, 0.)
        for i, s in enumerate(MECHANISMS):
            a = ids[np.argmin(abs(zs-ZERO-s))]
            # Cross shaft and the gear, button and worm on its own side.
            direction = 1. if i % 2 else -1.
            for reach, w, h in ((-.028, .011, .011), (.028, .011, .011), (.049, .016, .014)):
                r = frame.nodes[a] + np.array([direction*reach, 0., 0.])
                j = frame.node(r)
                frame.member(a if reach < .04 else j-1, j, (0, 0, 1), rectangle(w, h), self.brass)

    def pin(self, frame, seats):
        p = np.array([0., PIN[0], -.825])
        # The socket takes the motion of both ends of the lower block.
        tie = sum(arm(p-frame.nodes[i]) @ frame.ties[i] for i in seats)/2
        j = frame.node(p, tie)
        for i, z in enumerate(np.linspace(p[2], PIN[1], 9)[1:]):
            k = frame.node([0., p[1], z])
            width = .027 if i == 0 else .009
            frame.member(j, k, (0, 1, 0), rectangle(width, width), self.steel)
            j = k

    def assemble(self, rotation, points):
        frame = Frame()
        displaced = 0.
        blocks = [((0., z), (0., 1.), rectangle(w, h)) for z, w, h in BLOCKS]
        for i, ((x, z), axis, section) in enumerate([*blocks, *map(solid, self.corners)]):
            a, b = [frame.patch_node(self.seats[side, i], x, z, rotation)
                    for side in ("top", "back")]
            frame.member(a, b, (axis[0], 0., axis[1]), section, self.spruce)
            displaced += section[0]*np.linalg.norm(frame.nodes[a]-frame.nodes[b])
            if i == 0:
                self.neck(frame, a)
            if i == 1:
                self.pin(frame, (a, b))

        p, normals, area, dry = self.rim
        stations = np.arange(len(p)).reshape(-1, self.layers)
        for edge in (stations, stations[:, ::-1]):
            face = p[edge[:, 0]]
            n = normals[edge[:, 0]]
            across = p[edge[:, 1]]-face
            centre = face+.0125*across/np.linalg.norm(across, axis=1)[:, None]-.0035*n
            free = ~np.logical_or.reduce(list(self.masks(centre)))
            for first in np.where(free & ~np.roll(free, 1))[0]:
                run = (first+np.arange(len(edge))) % len(edge)
                run = run[:np.argmax(~free[run])]
                if len(run) > 1:
                    displaced += frame.bonded_edge(centre[run], n[run], edge[:, :2], run,
                                                    (p, area, dry), rotation, .0045, .025, self.spruce)
        return frame, displaced, np.logical_or.reduce(list(self.masks(points)))

    @staticmethod
    def supports(xyz, flux):
        # Soft contact of the lower rib on the player's hip. The foot
        # compliance is represented at the socket through the bottom rib.
        pads = [([.210, .16, -.625], .072, 3.2)]
        yield from wave_supports(xyz, flux, pads, 1000., .49)
        yield from wave_supports(xyz, flux, [([0., PIN[0], -.831], .033, 34.)], 1100., .46)
