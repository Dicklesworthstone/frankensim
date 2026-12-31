"""Specimen geometry, assembly contacts and loading for the bowed shell studies."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cello_receiver import SHELL, C, RHO, RATE
from modal_response import kernels, microphone, propagation, receiver, response
from elastic_attachment import (Frame, arm, corner_fill, half_space, inside,
                                longitudinal_section as timber, rectangle,
                                section_directions, solid, supported_patches,
                                transverse_ports)
import perforated_shell as enclosure
from radiating_surface import (Exterior, components, delays, geometry, half_space_inertance,
                               patches, radiation_loss)
from enclosed_fluid import (AIR, CAVITY_LIMIT, bore_loss, couple_air, standing_waves,
                            uniform_compression, wall_forms, wall_loss)
from elastic_alloy import properties, substitute

TABLE = SHELL / "shell-assembly-h12.5-outline-r24-corners-bridge-bem.tsv"
# The cards of the woods that the table names.
WOODS = {"spruce": "violin-spruce-norway-viala2020-shell",
         "maple": "violin-maple-sycamore-sonderegger2013-shell-laemmlein",
         "bridgemaple": "maple-bridge-rodgers-masino1990-shell"}
BLOCKS = ((1,.185,.090),(-1,.551,.085))
CORNERS = ((1, .030), (-1, .040))  # upper and lower corner blocks, width of the inner face
AIR_VISCOSITY = AIR.viscosity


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
    upper_hz: float | None = 5000.  # band kept with a frame. None: as far as the shell's basis
    fastening: float = 0.  # energy lost per second in joints and mountings [1/s]
    oblique: bool = False  # poles one clearance below the skin, waves leaving at any angle


# Fitted, not measured on this cello: the loss factors of one measured cello
# from 60 to 450 Hz (Euphonics 9.4, fig. 5, muted strings taken off) less those
# of this body's wood, air and sound, as one rate. Those bands ask for 19, 11
# and 46 /s. Check on data left out of the fit: with it the body's loss factor
# at 400 Hz is .025. Bissinger (JASA 124, 1764, 2008) finds .024 on 17 violins.
FASTENING = 19.

DEFAULT = ShellMesh(TABLE, SHELL/"top-plate-fhole-conductance-outline-r24.tsv",
                    25, (.10, .16), .007, .04, .036, upper_hz=None,
                    fastening=FASTENING)


def vent_layout(top, mesh):
    # Two traced cutouts share the plug in proportion to their isolated
    # conductances. The z span separates the holes from the outer rim.
    rows = mesh.conductance.read_text().splitlines()
    k = [float(r.split()[9]) for r in rows if "-at-pair-bore" in r]
    if len(k) != 2:
        raise ValueError("Expected the two f-hole conductances")
    return enclosure.openings(top, k, mesh.hole_span, .002)


def apertures(top, throats=None, mesh=DEFAULT):
    for points, shares, throat in vent_layout(top, mesh):
        if throats is not None:
            throats.append(throat)
        yield points, shares


# Loss of the air that swings through the f-holes (`perforated_shell.fluid_plug`).
# At small swings a cello's air resonance has Q 17 (Firth, STL-QPSR 15(4), 1974,
# table III-A-II, cello 2; nine violins 7 to 25, Appl. Sci. 11, 11297, 2021). This
# body without a loss at the edge has 45. SWINGING is the resistance that gives 17,
# fitted to that measurement: the rest of the loss, seams included, has no
# separate source here.
SWINGING = 240.              # Pa s/m³


def opening(neck, mesh=DEFAULT, rho=1.2041474):
    """The two f-holes as one air plug for the solver's `--opening`: size, losses, then its share in each mode."""
    parts = geometry(mesh.table.read_bytes())
    top = [(nodes, triangles) for name, nodes, triangles, _ in parts if name.startswith("top")]
    throats = [throat for _, _, throat in vent_layout(top, mesh)]
    # The plate is 4 mm thick at the holes. Its air is already in the modes.
    return enclosure.fluid_plug(throats, .004, rho, SWINGING, neck)


def basis(path, mesh=DEFAULT):
    return enclosure.basis(path, mesh.table.read_bytes())


join = enclosure.join


def combine(paths, output):
    enclosure.combine(paths, output, TABLE.read_bytes())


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
    return section_directions(notches, nuts, distance, lengths)


def cavity_points(source, step=.007, blocks=(), rib_nodes=25):
    """The rib scan runs from top to back along each generator."""
    plates = {"top": [], "back": []}
    for name, _, thickness, nodes, _, _ in components(source):
        skin = nodes[:, :3] - .5*thickness*nodes[:, 3:]
        group = name.split("-")[0]
        if group in plates:
            plates[group].append(skin)
        elif name == "rib":
            ring = skin.reshape(-1, rib_nodes, 3).mean(axis=1)[:, [0, 2]]
    footprints = [(-width/2, width/2, end-.030, np.inf) if sign > 0
                  else (-width/2, width/2, -np.inf, .030-end)
                  for sign, end, width in blocks]
    return enclosure.interior(ring, np.vstack(plates["top"]), np.vstack(plates["back"]),
                              step, footprints)


def fittings(skins, rotation, spacing=.0125, metal=None):
    """Upper and lower blocks, laminated neck, overhanging fingerboard and scroll.

    Axes are those of the structural mesh (+Y inward, +Z toward the scroll).
    Dimensions follow Jóhannsson's full-size table, with the section and loss
    assumptions documented in data/instruments/phrases/bwv1010.md.
    """
    if metal is not None:
        spruce = maple = ebony = (metal.young, metal.shear, metal.density, metal.loss)
    else:
        maple = timber(WOODS["maple"])
        spruce = timber(WOODS["spruce"])
        ebony = (14.1e9, maple[1], 1210., maple[3])
    frame = Frame()
    for sign, end, width in BLOCKS:
        ends = []
        for plate in ("top","back"):
            ends.append(frame.patch_node(skins[plate, sign], 0., sign*(end-.015), rotation))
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


def corner_blocks(ribs, rib_nodes):
    """Plan of each corner block: what the ribs enclose at its corner up to its inner face."""
    line = ribs.reshape(-1, rib_nodes, 3).mean(axis=1)[:, [0, 2]]
    middle = line[abs(line[:, 1]-line[:, 1].mean()) < np.ptp(line[:, 1])/4]
    waist = middle[np.argmin(abs(middle[:, 0])), 1]
    return [corner_fill(line, lambda x, z, s=side, half=half: (s*x > 0) & (half*(z-waist) > 0), width)
            for half, width in CORNERS for side in (1, -1)]


def linings(frame, rib, rotation, metal, corners=()):
    """Two strips on each inside rim, interrupted by the end and corner blocks."""
    points, normal, area, displacement = rib
    material = (timber(WOODS["spruce"]) if metal is None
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
            for outline in corners:
                ids = ids[~inside(outline, centre[ids][:, [0, 2]])]
            # Start immediately after the wraparound gap in the contour.
            ids = np.roll(ids, -np.argmax((ids-np.roll(ids,1)) % len(edge)))
            for run in np.split(ids, np.flatnonzero(np.diff(ids) % len(edge) != 1)+1):
                volume += frame.bonded_edge(centre[run], outward[run], edge[:, :4], run,
                                            (points, area, displacement), rotation,
                                            width, depth, material)
    return volume


def player_supports(xyz, flux):
    # Assumed seating and clothing at two lower ribs and the upper back.
    footprints = [([-.214, .061, -.355], .030), ([.214, .061, -.355], .030),
                  ([.0, .135, .105], .035)]
    return supported_patches(xyz, flux, footprints, 1000., 1000., .49)


class Fittings:
    """Attachment footprints, inserts and support positions for the r24 shell.

    areal_mass, kg/m² by part, lets the shell recoil from what is fastened to
    it. Its own modes leave out the motions of the body as a whole.
    """
    def __init__(self, weights, metal, lined, corners=(), areal_mass=None):
        self.weights, self.metal, self.lined, self.corners = weights, metal, lined, corners
        self.areal_mass = areal_mass
        self.skins = {(name, sign): [] for name in ("top", "back") for sign in (1, -1)}
        self.seats = {(name, i): [] for name in ("top", "back") for i in range(len(corners))}

    def collect(self, name, nodes, normals, dry):
        if self.lined and name == "rib":
            self.rib = nodes[:, :3], nodes[:, 3:], np.linalg.norm(normals, axis=1), dry
        plate = name.split("-")[0]
        if plate in ("top", "back"):
            for sign, bound, width in BLOCKS:
                mask = ((abs(nodes[:, 0]) < width/2) & (sign*nodes[:, 2] <= bound)
                        & (sign*nodes[:, 2] > bound-.03))
                if mask.any():
                    area = np.linalg.norm(normals[mask], axis=1)
                    self.skins[plate, sign].append(
                        (nodes[mask, :3], area, dry[:, mask].transpose(1, 2, 0)))
            for i, outline in enumerate(self.corners):
                # The plate's mesh has nodes on the ribs' line itself.
                middle = outline.mean(axis=0)
                mask = inside(middle+1.02*(outline-middle), nodes[:, [0, 2]])
                if mask.any():
                    area = np.linalg.norm(normals[mask], axis=1)
                    self.seats[plate, i].append(
                        (nodes[mask, :3], area, dry[:, mask].transpose(1, 2, 0)))

    def assemble(self, rotation, points):
        blocked = np.zeros(len(points), dtype=bool)
        for sign, end, width in BLOCKS:
            blocked |= (sign*points[:, 2] > end-.030) & (abs(points[:, 0]) < width/2)
        for outline in self.corners:
            blocked |= inside(outline, points[:, [0, 2]])
        frame = fittings(self.skins, rotation, metal=self.metal)
        wood = (timber(WOODS["spruce"]) if self.metal is None else
                (self.metal.young, self.metal.shear, self.metal.density, self.metal.loss))
        for i, outline in enumerate(self.corners):
            (x, z), deep, section = solid(outline)
            ends = [frame.patch_node(self.seats[plate, i], x, z, rotation) for plate in ("top", "back")]
            frame.member(*ends, (deep[0], 0., deep[1]), section, wood)
        displaced = [self.weights[blocked].sum()]
        if self.lined:
            displaced.append(linings(frame, self.rib, rotation, self.metal, self.corners))
        return frame, displaced, blocked

    supports = staticmethod(player_supports)


def project(path, distance, lengths, elements=None, metal=None, *, lined=False, matched=False,
            mesh=DEFAULT, fixtures=None, observation=None, section_update=None):
    """Return omega, solid loss, eight work-conjugate ports and signed volume shapes."""
    if mesh is not DEFAULT and (lined or (elements and fixtures is None)):
        raise ValueError("The accessory frame requires its own specimen geometry")
    if fixtures is not None and (not elements or getattr(fixtures, "metal", None) != metal or lined):
        raise ValueError("A specimen frame needs its own sections and a beam integrator")
    source = mesh.table.read_bytes()
    wet, vectors = enclosure.basis(path, source)
    if section_update is not None:
        if metal is not None:
            raise ValueError("A material replacement must supply its own section properties")
        wet = section_update(wet, vectors, source)
    if metal is not None:
        if elements is None:
            raise ValueError("Material substitution requires the full frame")
        wet = substitute(wet, vectors, geometry(source), source, metal)
    parts = list(geometry(source))
    top = [(nodes, tri) for name, nodes, tri, _ in parts if name.startswith("top-")]
    volume, _, depth = next(map(float, s.split()[1:]) for s in source.decode().splitlines()
                            if s.startswith("cavity\t"))
    blocks = BLOCKS if elements and fixtures is None else ()
    rule = cavity_points(source, mesh.step, blocks, mesh.rib_nodes)
    if blocks:
        ribs = next(nodes for name, nodes, _, _ in parts if name == "rib")
        density = {tag: metal.density if metal is not None else properties(card)("density", "kg/m^3")
                   for tag, card in WOODS.items()}
        fixtures = Fittings(rule[1], metal, lined, corner_blocks(ribs[:, :3], mesh.rib_nodes),
                            enclosure.areal_mass(source, density))

    def ports_at(name, nodes, dry, rotation):
        if name != "bridge":
            return None
        at = bridge_nodes(nodes, mesh)
        axes = bow_axes(nodes[at, :2], distance, lengths, mesh)
        ports = transverse_ports(dry, at, axes, rotation, observe=observation is not None)
        lines = source.decode().splitlines()
        feet = [list(map(int, tie.split()[1:])) for r, tie in zip(lines, lines[2:])
                if r.startswith("tie") and r.split()[2] == name]
        return ports, nodes[np.concatenate(feet), :3].mean(axis=0)

    return enclosure.project(wet, vectors, parts, vent_layout(top, mesh), rule,
                             volume=volume, depth=depth, ports_at=ports_at, fixtures=fixtures,
                             elements=elements, upper_hz=mesh.upper_hz, cutoff=mesh.cavity_limit if matched else None,
                             # One piece of cast gold has no glued joints.
                             fastening=0. if metal is not None else mesh.fastening)


def exterior(xyz, mesh=DEFAULT):
    """The two aperture normals point out of the belly, towards negative Y."""
    source = mesh.table.read_bytes()
    parts = list(geometry(source))
    outside = [(nodes, tri) for _, nodes, tri, face in parts if face]
    top = [(nodes, tri) for name, nodes, tri, _ in parts if name.startswith("top-")]
    points = spacing = None
    if mesh.oblique:
        spacing = mesh.pole_step
    else:
        points, _ = cavity_points(source, step=mesh.pole_step, rib_nodes=mesh.rib_nodes)
    return enclosure.exterior(xyz, outside, vent_layout(top, mesh), [0., -1., 0.],
                              points, mesh.clearance, spacing=spacing)


def modes(path, wires, elements=None, metal=None, *, lined=False, matched=False, mesh=DEFAULT,
          fixtures=None, observation=None, section_update=None):
    w, loss, ports, xyz, flux, neck = project(path, wires[:, 6], wires[:, 0], elements, metal,
                                              lined=lined, matched=matched, mesh=mesh,
                                              fixtures=fixtures, observation=observation,
                                              section_update=section_update)
    surface, skin = exterior(xyz, mesh)
    w, damping, ports, flux, neck = enclosure.load_exterior(
        surface, skin, w, loss, ports, xyz, flux, neck,
        matched=matched, observation=observation, rate=RATE)
    if observation is not None:
        observation["bridge"] = ports[:, 8:].reshape(len(w), -1, 3).copy()
        ports = ports[:, :8]
    body = np.column_stack((w, damping, ports))
    if not np.all(np.isfinite(body)) or not np.all(damping > 0) or np.linalg.matrix_rank(ports) != 8:
        raise ValueError("Expected four independent notches in two planes")
    return body, xyz, flux, neck, surface


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Join overlapping shell solves, in increasing order")
    parser.add_argument("output", type=Path)
    parser.add_argument("bands", type=Path, nargs="+")
    args = parser.parse_args()
    combine(args.bands, args.output)

