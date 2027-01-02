"""Fit a carved 3/4 bridge without altering the archived November specimen.

All template coordinates are mm, x towards the high string and h out of
the table. Nine *existing* foot nodes seat the new piece. See the build
notes in martin-sonata.md for what is known and what is our own cut.
"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree

ORIGINAL = (Path(__file__).resolve().parents[3] /
            "data/instruments/geometry/double-bass-johannsson-shell/bass-h19-s2d.tsv")
SLOTS = np.linspace(-42.5, 42.5, 4)
LEVEL = 194.
RADIUS = 95.


def crest(x):
    # Lower the treble side by 3 mm over the four courses.
    return LEVEL-RADIUS+np.sqrt(RADIUS**2-x*x)-3*x/85.


def segment(begin, a, b, end, pitch=3.):
    p = np.array([begin, a, b, end])
    length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    t = np.linspace(0., 1., max(2, round(length/pitch))+1)[1:]
    return np.array([(1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3]).T@p


def half(side, foot):
    """From the shoulder to the centre of the lower arch, around the kidney."""
    # Work outwards from the arch, using the exact local foot elevation.
    y = foot[0, 1]
    z = foot[-1, 1]
    return [
        [(57, crest(side*57))],
        segment((57, crest(side*57)), (51, 150), (53, 134), (63, 114)),
        segment((63, 114), (57, 107), (58, 99), (59, 92)),
        segment((59, 92), (54, 96), (49, 99), (48, 102), 2.3),
        segment((48, 102), (56, 113), (51, 132), (41, 130), 2.3),
        segment((41, 130), (29, 128), (30, 110), (42, 100), 2.3),
        segment((42, 100), (48, 95), (55, 92), (60, 84)),
        segment((60, 84), (63, 83), (70, 84), (72, 79)),
        segment((72, 79), (63, 77), (66, y+24), (66, y+16)),
        segment((66, y+16), (66, y+10), (72, y+8), (foot[0, 0], y+9)),
        foot,
        [(foot[-1, 0], z+9)],
        segment((foot[-1, 0], z+9), (48, z+8), (49, z+12), (49, z+16)),
        segment((49, z+16), (49, 84), (32, 101), (0, 101)),
    ]


def heart():
    lobes = np.vstack((
        segment((0, 144), (.6, 157), (16, 156), (16, 145), 2.),
        segment((16, 145), (16, 137), (6, 127), (0, 121), 2.),
        segment((0, 121), (-6, 127), (-16, 137), (-16, 145), 2.),
        segment((-16, 145), (-16, 156), (-.6, 157), (0, 144), 2.)))
    return lobes


def border(feet):
    wings = []
    for side, foot in zip((-1, 1), feet, strict=True):
        flip = np.array([side, 1])
        outside_first = foot[np.argsort(-abs(foot[:,0]))]
        wings.append(np.vstack(half(side, outside_first*flip))*flip)
    knots = np.r_[-57., SLOTS, 57.]
    x = np.concatenate([np.linspace(a,b,round((b-a)/3),endpoint=False)
                        for a,b in zip(knots,knots[1:])])[1:]
    return np.vstack((wings[0][::-1], np.column_stack((x,crest(x))), wings[1][:-1]))


def interior(points, edges):
    """Even/odd membership for the closed boundary and the pierced heart."""
    x,y = points.T
    inside = np.zeros(len(points),bool)
    for ((a,b),(c,d)) in edges:
        if b!=d:
            inside ^= ((y>b)!=(y>d)) & (x<a+(y-b)*(c-a)/(d-b))
    return inside


def cut(feet):
    outline, hole = border(feet), heart()
    nodes = np.vstack((outline,hole))
    edges = np.vstack([np.column_stack((ids, np.roll(ids,-1))) for ids in
                       (np.arange(len(outline)), len(outline)+np.arange(len(hole)))])
    # A triangular lattice. Leave the circumscribing disks of boundary
    # edges empty to keep those seams in the Delaunay tessellation.
    pitch = 4.9
    r,c = np.mgrid[0:50, -16:17]
    grid = pitch*np.column_stack((c.ravel()+.5*(r.ravel()%2), r.ravel()*np.sqrt(.75)))
    grid = grid[interior(grid,nodes[edges]) & (cKDTree(nodes).query(grid)[0]>.58*pitch)]
    for a,b in nodes[edges]:
        grid = grid[((grid-a)*(grid-b)).sum(axis=1)>0]
    for _ in range(5):
        all_pts = np.vstack((nodes, grid))
        mesh = Delaunay(all_pts)
        tri = mesh.simplices
        tri = tri[interior(all_pts[tri].mean(axis=1), nodes[edges])]
        sides = np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
        pairs, count = np.unique(np.sort(sides,axis=1), axis=0, return_counts=True)
        exterior = {tuple(pair) for pair in pairs[count==1]}
        missing = [i for i,e in enumerate(edges) if tuple(sorted(e)) not in exterior]
        if not missing:
            if (len(exterior)!=len(edges) or len(np.unique(tri))!=len(all_pts)
                    or len(all_pts)-len(pairs)+len(tri)!=0 or count.max()!=2):
                raise ValueError("Expected one connected bridge with one cutout")
            return all_pts, tri[:,[0,2,1]]  # shell y points into the body
        old = edges[missing]
        middle = len(nodes)+np.arange(len(old))
        nodes = np.vstack((nodes, nodes[old].mean(axis=1)))
        edges[missing,1] = middle
        edges = np.vstack((edges, np.column_stack((middle,old[:,1]))))
    raise ValueError("Unresolved perimeter")


@dataclass(frozen=True)
class Fitted:
    source: Path = ORIGINAL

    @cache
    def read_bytes(self):
        rows = self.source.read_text().splitlines()
        j = next(i for i,r in enumerate(rows) if r.startswith("component\tbridge\t"))
        count, panels = map(int, rows[j].split()[5:7])
        old = np.array([line.split()[1:4] for line in rows[j+2:j+2+count]],float)
        chains = [i+2 for i,r in enumerate(rows) if r.startswith("tie\t") and r.split()[2]=="bridge"]
        feet = [old[list(map(int,rows[k].split()[1:]))] for k in chains]
        outward = np.array([1000.,-1000.])
        points, tri = cut([foot[:,:2]*outward for foot in feet])
        nodes = np.column_stack((points/outward, np.full(len(points),old[0,2])))
        tree = cKDTree(nodes[:,:2])
        for k, foot in zip(chains,feet,strict=True):
            error, ids = tree.query(foot[:,:2])
            if error.max()>1.e-12:
                raise ValueError("Foot left its seat")
            nodes[ids] = foot
            rows[k] = "slave\t"+" ".join(map(str,ids))

        # Taper from the ankle along each vertical, preserving full
        # bearing on the table and 5 mm at the four slots.
        x,h = points.T
        top = crest(np.clip(x,-57.,57.))
        gauge = 20.-15.*np.clip((h-51.)/(top-51.), 0., 1.)
        a,b,c = nodes[tri].transpose(1,0,2)
        da = np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
        depth = da@gauge[tri].mean(axis=1)/da.sum()
        bridge = [f"component\tbridge\tmaple\t{depth*.001:.12f}\t1\t{len(nodes)}\t{len(tri)}\t0\t0",
                  "region\t1\t0\t0"]
        bridge.extend(f"node\t{x:.12f}\t{y:.12f}\t{z:.12f}\t0\t0\t1" for x,y,z in nodes)
        bridge.extend(f"tri\t{i}\t{j}\t{k}\t0" for i,j,k in tri)
        rows[j:j+2+count+panels] = bridge
        for i,row in enumerate(rows):
            if row.startswith("meta\tbridge"):
                tag = row.split("\t")[1]
                value = {"bridge": "3/4 carved bridge, see double_bass_bridge.py",
                         "bridge_mesh": f"{len(nodes)} nodes, {len(tri)} triangles, grain along X",
                         "bridge_holes": "One pierced heart. Both kidneys are open."}[tag]
                rows[i] = f"meta\t{tag}\t{value}"
            if row.startswith("drive\t") and row.split("\t")[2]=="bridge":
                f = row.split("\t")
                f[4] = f"{-crest(float(f[3])*1000)*.001:.12f}"
                f[5] = f"{nodes[0,2]:.12f}"
                rows[i] = "\t".join(f)
        rows.append("meta\tnodal_thickness_mm_bridge\t"+" ".join(f"{d:.8f}" for d in gauge))
        return ("\n".join(rows)+"\n").encode()


if __name__=="__main__":
    import sys
    with Path(sys.argv[1]).open("xb") as f:
        f.write(Fitted().read_bytes())
