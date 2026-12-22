"""Describe a lighter build on the Guarneri outline for the Concert player.

J. Waddle, The Strad, May 2010, pp. 58–59, figs. 4 and 6. CT of the
1704 Betts supplies two densities, thickness extrema and a back mass.
The original midsurfaces, zoning, notch positions and fitted bridge
sections stay in place. All other dimensions describe the Guarneri.
"""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from radiating_surface import components


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT/"data/matdb/seed-v1"
SPRUCE = "spruce-norway-merhar2025-shell"
MAPLE = "violin-maple-sycamore-sonderegger2013-shell"
DENSITY = {"bs-spruce": 429, "bs-maple": 545, "spruce": 475}
BAND = 6200


def graduation(parts):
    """Map the thickness range while preserving each plate's zonal ordering."""
    changed = {}
    volume = 0.
    for plate, low, high in (("top", 2.1, 3.4), ("back", 2.2, 4.0)):
        names = [name for name in parts if name.startswith(plate+"-")]
        area = []
        for name in names:
            _, nodes, tri = parts[name]
            a, b, c = nodes[tri, :3].transpose(1, 0, 2)
            area.append(np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2)
        area = np.array(area)
        gauge = np.array([parts[name][0] for name in names])
        rank = (gauge-gauge.min())/np.ptp(gauge)

        def depth(exponent):
            return .001*(low+(high-low)*rank**exponent)

        thickness = depth(1.)
        if plate == "back":
            # One free shape exponent constrained by the CT mass in kg.
            left, right = .01, 30.
            for _ in range(64):
                exponent = .5*(left+right)
                thickness = depth(exponent)
                mass = (area@thickness)*DENSITY["bs-maple"]
                if mass > .0943:
                    left = exponent
                else:
                    right = exponent
            if abs(mass-.0943) > 1e-9:
                raise ValueError("Back mass outside the available graduation")
        changed.update(zip(names, thickness, strict=True))
        # Only the inner half of each change displaces air.
        volume += (gauge-thickness)@area/2
    return changed, volume


def table(source):
    """Reseat glued edges on the two skins before solving the shell."""
    parts = {name: (gauge, nodes, faces)
             for name, _, gauge, nodes, faces, _ in components(source)}
    thickness, volume = graduation(parts)
    rows = source.decode().splitlines()
    move = {}
    for j, row in enumerate(rows):
        if not row.startswith("tie\t"):
            continue
        _, plate, part, side, *_ = row.split()
        if int(side) == 0:
            continue
        start, end = (np.array(line.split()[1:], int) for line in rows[j+1:j+3])
        gauge, nodes, _ = parts[plate]
        if part not in move:
            move[part] = np.zeros_like(parts[part][1][:, :3])
        move[part][end] = int(side)*.5*(thickness[plate]-gauge)*nodes[start, 3:]
    # The h6 mesh stores these sections in generator order. Slide
    # both ends of the bar together, preserving its depth.
    for part, count in (("rib", 8), ("soundpost", 10), ("bass-bar", 4)):
        section = move[part].reshape(-1, count, 3)
        far = section[:, 0] if part == "bass-bar" else section[:, -1]
        section[:] = np.linspace(section[:, 0], far, count, axis=1)
    # Fade the foot correction over the bottom 4 mm, below the notches.
    foot = move["bridge"]
    points = parts["bridge"][1][:, :3]
    ends = np.flatnonzero(np.linalg.norm(foot, axis=1))
    rest = np.flatnonzero(np.linalg.norm(foot, axis=1) == 0.)
    near = ends[np.linalg.norm(points[rest, None]-points[ends], axis=2).argmin(axis=1)]
    foot[rest] = foot[near]*(1.-np.clip((points[near, 1]-points[rest, 1])/.004, 0., 1.))[:, None]
    result = []
    for row in rows:
        fields = row.split("\t")
        if fields[0] == "meta":
            continue  # Description of the unmodified scan only.
        if fields[0] == "component":
            part, index = fields[1], 0
            if part in thickness:
                fields[2] = "bs-"+fields[2]
                fields[3] = f"{thickness[part]:.12f}"
        elif fields[0] == "node" and part in move:
            point = np.array(fields[1:4], float)+move[part][index]
            fields[1:4] = [f"{x:.12f}" for x in point]
            index += 1
        elif fields[0] == "cavity":
            fields[1] = f"{float(fields[1])+volume:.12f}"
        result.append("\t".join(fields))
    return ("\n".join(result)+"\n").encode()


def seating(plates):
    """Retain attachment coordinates in SI for the viewer and strain probe."""
    from violin import G, MESH, digest
    from violin_frame import bridge_sections
    nodes = {}
    taper = None
    for name, _, gauge, xyz, tri, _ in components(plates.read_bytes()):
        if name in ("rib", "soundpost", "bridge", "bass-bar"):
            nodes[name] = xyz[:, :3].ravel().tolist()
        if name == "bridge":
            _, area, depth = bridge_sections(G, xyz, tri, gauge)
            # Average over incident faces. Each linear vertex contributes
            # one third of a triangle's area, so this keeps the volume.
            def incident(values):
                return np.bincount(tri.ravel(), np.repeat(values, 3), minlength=len(xyz))

            support = incident(area)
            if not np.all(support > 0.):
                raise ValueError("Detached bridge vertex")
            taper = incident(area*depth)/support
    if taper is None:
        raise ValueError("Missing bridge in graduated assembly")
    return dict(scan=digest(MESH.table), nodes=nodes, bridgeDepth=taper.tolist())


def prepare(directory):
    """Use ordinary material packs, changing density on the plates alone."""
    from violin import MESH
    xtask = ROOT/"target/debug/xtask"
    if not xtask.is_file():
        raise FileNotFoundError(f"Build the workspace xtask first ({xtask})")
    directory.mkdir()
    with (directory/"plates.tsv").open("xb") as out:
        out.write(table(MESH.table.read_bytes()))

    def pack(name, folder):
        subprocess.run([xtask, "matdb-pack", "--manifest", folder/"manifest.tsv",
                        "--out", directory/(name+".fsmatpk")], check=True, timeout=60)

    for wood, base in (("spruce", SPRUCE), ("maple", MAPLE)):
        src = SOURCE/base
        pack(wood, src)
        name = "bs-"+wood
        dest = directory/name
        dest.mkdir()
        for file in ("manifest.tsv", "properties.tsv"):
            with (dest/file).open("x") as out:
                for line in (src/file).read_text().splitlines():
                    if line.startswith("pack_id\t"):
                        line = "pack_id\t"+name
                    if line.startswith("citation\t"):
                        line += " Plate density from J. Waddle, The Betts Stradivari, The Strad, May 2010, fig. 4."
                    if line.startswith("scalar\tdensity\t"):
                        print("observation", "plate-ct", "1704 Betts "+wood+" plate",
                              "Waddle (2010), fig. 4. CT density in kg/m3.",
                              f"Independent transfer of moduli and loss from {base}.",
                              sep="\t", file=out)
                        line = f"scalar\tdensity\tplate-ct\tdensity\t{DENSITY[name]}\tkg/m^3\tconstant"
                    print(line, file=out)
        pack(name, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory for the seated shell and its four material packs")
    prepare(parser.parse_args().out)
