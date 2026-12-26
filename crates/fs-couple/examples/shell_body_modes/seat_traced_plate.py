"""Put a traced, tapered plate where an assembly table has a flat stand-in.

    seat_traced_plate.py BASE.tsv OUTLINE.tsv OUT.tsv --depths CROWN ARCH SOLE
                         --density KG_M3 --notches X Y [X Y ...] [--part NAME] [--edge MM] [--pack LABEL]

The outline table holds closed loops in millimetres (the first is the outer
edge, the rest are cut-outs, y up from the soles). The plate keeps the nodes by which the old one
was tied to its neighbour and the points where loads enter its crown, so the
ties, the drives and every other part of the assembly stay as they were. Its
depth runs straight between three stated ones: at the crown, over the arch
between the legs, and at the soles. The part carries its mean depth in the
component row and its depth at every node in the meta row
`nodal_thickness_mm_NAME`. With --pack the part gets a material label of its own.

In a shell table an upright plate meets the sheet below along a line. Its real
foot is a block as deep as the plate is there, far stiffer than the sheet, so
under it the sheet cannot bend. Nodes are put on the edges of each footprint,
and every sheet node under it is tied to the line as one rigid piece. No mass
is added: the block is already part of the upright plate.

numpy and triangle, as in README.md. The triangulation differs by architecture.
"""
import argparse
from pathlib import Path

import numpy as np
import triangle

SOLE = 1.       # mm of the drawn edge replaced by the old seat's own nodes
LEG = 8.        # mm above the seat where the drawn toes are held to its ends


def thin(points, tolerance, closed):
    """Douglas-Peucker."""
    line = np.vstack((points, points[:1])) if closed else points
    end = len(line)-1
    keep, work = {0, end}, [(0, end)]
    if closed:
        far = int(np.argmax(((points-points[0])**2).sum(axis=1)))
        keep, work = {0, far}, [(0, far), (far, end)]
    while work:
        i, j = work.pop()
        if j-i < 2:
            continue
        chord, off = line[j]-line[i], line[i+1:j]-line[i]
        gap = abs(off[:, 0]*chord[1]-off[:, 1]*chord[0])/max(np.hypot(*chord), 1e-9)
        k = int(gap.argmax())
        if gap[k] > tolerance:
            keep.add(i+1+k)
            work += [(i, i+1+k), (i+1+k, j)]
    return points[sorted(keep)]


def divide(loop, edge):
    points = []
    for a, b in zip(loop, np.roll(loop, -1, axis=0)):
        n = max(1, int(np.ceil(np.hypot(*(b-a))/edge)))
        points += [a+(b-a)*q/n for q in range(n)]
    return np.array(points)


def read_outline(path):
    loops = {}
    for row in map(str.split, path.read_text().splitlines()):
        if row and row[0] == "edge":
            loops.setdefault(int(row[1]), []).append(tuple(map(float, row[2:4])))
    return [np.array(loops[k]) for k in sorted(loops)]


class Assembly:
    """The text of a table, with one component and its ties exposed."""

    def __init__(self, text, part):
        self.lines, self.part = text.rstrip("\n").split("\n"), part
        rows = [r.split("\t") for r in self.lines]
        nodes = {}
        for i, r in enumerate(rows):
            if r[0] == "component":
                start = i+1+int(r[4])
                nodes[r[1]] = np.array([q[1:4] for q in rows[start:start+int(r[5])]], float)
                if r[1] == part:
                    self.at, self.end, self.row = i, start+int(r[5])+int(r[6]), r
        self.nodes = nodes[part]
        self.ties = [i for i, r in enumerate(rows) if r[0] == "tie" and r[2] == part]
        self.seats = [self.nodes[np.array(rows[i+2][1].split(), int)]*1e3 for i in self.ties]

    def replace(self, points, triangles, depth, grain, slaves, meta):
        row = [*self.row[:3], f"{depth.mean():.9f}", "1", str(len(points)), str(len(triangles)), *self.row[7:]]
        body = ["\t".join(row), "region\t"+"\t".join(f"{v:.9f}" for v in grain)]
        body += ["node\t"+"\t".join(f"{v:.9f}" for v in (*p, 0., 0., 1.)) for p in points]
        body += ["tri\t%d\t%d\t%d\t0" % tuple(t) for t in triangles]
        lines = list(self.lines)
        for i, nodes in zip(self.ties, slaves, strict=True):
            f = lines[i].split("\t")
            lines[i] = "\t".join((*f[:5], str(len(nodes))))
            lines[i+2] = "slave\t"+" ".join(map(str, nodes))
        lines[self.at:self.end] = body
        old = f"meta\t{self.part}\t", f"meta\t{self.part}_holes\t", f"meta\t{self.part}_mesh\t"
        lines = [r for r in lines if not r.startswith(old)]
        first = next(i for i, r in enumerate(lines) if r.startswith("component\t"))
        return "\n".join([*lines[:first], *meta, *lines[first:]])+"\n"


def insert(loop, point):
    """Make a point of the crown a vertex of the loop."""
    span = np.roll(loop, -1, axis=0)-loop
    along = np.clip(((point-loop)*span).sum(axis=1)/(span**2).sum(axis=1), 0, 1)
    gap = np.hypot(*(loop+along[:, None]*span-point).T)
    j = int(gap.argmin())
    if gap[j] >= 1.2:
        raise ValueError("The crown misses a notch")
    for k in (j, (j+1) % len(loop)):
        if np.hypot(*(loop[k]-point)) < .8:
            loop = loop.copy()
            loop[k] = point
            return loop
    return np.insert(loop, j+1, point, axis=0)


def seat(loops, seats, notches):
    """Drawn loops on the real seat and under the real notches, y down as in the table.

    Heights are measured from a straight line through each drawn sole and
    stretched so that the crown meets each notch. The factor varies as a
    cubic across the plate.
    """
    outer = loops[0]

    def edge(x, end):
        return end(outer[abs(outer[:, 0]-x) < .3][:, 1])

    knots, drawn = [], []
    for side, ends in ((-1, (-46., -24.)), (1, (24., 46.))):
        x = side*np.arange(28., 43.)
        line = np.polyfit(x, [edge(v, np.min) for v in x], 1)
        knots += ends
        drawn += list(np.polyval(line, ends))
    skin = np.vstack([s[:, :2] for s in seats])
    skin = skin[skin[:, 0].argsort()]

    def sole(x):
        return np.interp(x, knots, drawn)

    def ground(x):
        return np.interp(x, skin[:, 0], skin[:, 1])

    x, y = notches.T
    stretch = (ground(x)-y)/(np.array([edge(v, np.max) for v in x])-sole(x))
    cubic = np.polyfit(x, stretch, 3)
    toe = min(abs(s[:, 0]).min() for s in seats)
    heel = max(abs(s[:, 0]).max() for s in seats)
    placed = []
    for k, loop in enumerate(loops):
        height, x = loop[:, 1]-sole(loop[:, 0]), loop[:, 0].copy()
        low = height < LEG
        x[low] = np.sign(x[low])*np.clip(abs(x[low]), toe, heel)
        at = np.column_stack((x, ground(x)-height*np.polyval(cubic, np.clip(x, -24., 24.))))
        if k:
            placed.append(thin(at, .12, closed=True))
            continue
        at = at[height > SOLE]
        gaps = np.flatnonzero(np.hypot(*(np.roll(at, -1, axis=0)-at).T) > 10)
        if len(gaps) != 2:
            raise ValueError("Expected two separate soles")
        ring = []
        for run in np.split(np.roll(at, -(gaps[0]+1), axis=0), [(gaps[1]-gaps[0]) % len(at)]):
            ring.append(thin(run, .12, closed=False))
            last = run[-1]
            foot = min((s[:, :2] for s in seats), key=lambda s: abs(s[:, 0].mean()-last[0]))
            ring.append(foot if abs(foot[0, 0]-last[0]) < abs(foot[-1, 0]-last[0]) else foot[::-1])
        placed.append(np.vstack(ring))
    for n in notches:
        placed[0] = insert(placed[0], n)
    return placed, ground, stretch


def mesh(loops, edge):
    points, segments, holes = [], [], []
    for k, loop in enumerate(loops):
        q, first = divide(loop, edge), len(points)
        points += list(q)
        segments += [(first+a, first+(a+1) % len(q)) for a in range(len(q))]
        if k:
            # The middle of a chord lies inside the cut-out.
            level = q[:, 1].max()-.25*np.ptp(q[:, 1])
            r = np.roll(q, -1, axis=0)
            c = (q[:, 1] <= level) != (r[:, 1] <= level)
            across = np.sort(q[c, 0]+(level-q[c, 1])*(r[c, 0]-q[c, 0])/(r[c, 1]-q[c, 1]))
            holes.append((across[:2].mean(), level))
    plan = dict(vertices=np.array(points), segments=np.array(segments))
    if holes:
        plan["holes"] = np.array(holes)
    result = triangle.triangulate(plan, "pq28a%.4f" % (.4330127*(1.15*edge)**2))
    used, faces = np.unique(result["triangles"], return_inverse=True)
    points, faces = result["vertices"][used], faces.reshape(result["triangles"].shape)
    u, v = points[faces[:, 1]]-points[faces[:, 0]], points[faces[:, 2]]-points[faces[:, 0]]
    size = .5*(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0])
    faces[size < 0] = faces[size < 0][:, [0, 2, 1]]
    return points, faces, abs(size)


def area(p, a, b, c):
    return (p[b, 0]-p[a, 0])*(p[c, 1]-p[a, 1])-(p[b, 1]-p[a, 1])*(p[c, 0]-p[a, 0])


def inside(p, a, b, c, d):
    """Is d within the circle through a, b and c, in any order?"""
    m = np.array([[*(p[k]-p[d]), ((p[k]-p[d])**2).sum()] for k in (a, b, c)])
    return np.linalg.det(m)*np.sign(area(p, a, b, c)) > 1e-22


def flip(p, tri, region, n):
    """Exchange one diagonal opposite node n that is not Delaunay."""
    for i in [k for k, t in enumerate(tri) if n in t]:
        a, b = [k for k in tri[i] if k != n]
        other = [k for k, t in enumerate(tri) if k != i and a in t and b in t]
        if not other or region[other[0]] != region[i]:
            continue
        j = other[0]
        o = next(k for k in tri[j] if k not in (a, b))
        if inside(p, a, b, n, o) and area(p, n, o, a)*area(p, n, o, b) < 0:
            s = np.sign(area(p, *tri[i]))
            for k, new in ((i, [n, a, o]), (j, [n, o, b])):
                tri[k] = new if np.sign(area(p, *new)) == s else [new[0], new[2], new[1]]
            return True
    return False


def refine(nodes, tri, region, points, clear):
    """New nodes of a sheet (position, director) at in-plane (x, z) points.

    Points nearer than `clear` to a node or to the sheet's edge are left out.
    """
    nodes, tri, region = list(nodes), [list(t) for t in tri], list(region)
    for q in points:
        p = np.array(nodes)[:, [0, 2]]
        if np.hypot(*(p-q).T).min() < clear:
            continue
        for home, (a, b, c) in enumerate(tri):
            w = np.array([(p[j, 0]-q[0])*(p[k, 1]-q[1])-(p[j, 1]-q[1])*(p[k, 0]-q[0])
                          for j, k in ((b, c), (c, a), (a, b))])/area(p, a, b, c)
            if w.min() > -1e-9:
                break
        else:
            continue
        edges = [tuple(sorted((t[i], t[i-1]))) for t in tri for i in range(3)]
        ends = np.vstack((p, q))
        rim = [e for e in (tuple(sorted(e)) for e in ((a, b), (b, c), (c, a))) if edges.count(e) == 1]
        if any(abs(area(ends, *e, len(p))) < clear*np.hypot(*(p[e[1]]-p[e[0]])) for e in rim):
            continue
        new = w@np.array([nodes[k] for k in (a, b, c)])
        new[3:] /= np.linalg.norm(new[3:])
        n = len(nodes)
        nodes.append(new)
        tri[home] = [a, b, n]
        tri += [[b, c, n], [c, a, n]]
        region += [region[home]]*2
        p = np.array(nodes)[:, [0, 2]]
        for _ in range(200):
            if not flip(p, tri, region, n):
                break
    return np.array(nodes), np.array(tri), np.array(region)


def hand_over(lines, sheet, nodes):
    """Let `nodes` of a sheet follow a foot although a seam already ties them to a neighbour: at those pairs the neighbour now follows the sheet."""
    turned = {}
    for i, row in enumerate(lines):
        f = row.split("\t")
        if f[0] != "tie" or f[2] != sheet or f[1] == sheet:
            continue
        pairs = list(zip(*(r.split("\t")[1].split() for r in lines[i+1:i+3])))
        stay = [q for q in pairs if int(q[1]) not in nodes]
        if len(stay) == len(pairs):
            continue
        turned.setdefault(f[1], []).extend(q for q in pairs if int(q[1]) in nodes)
        assert stay, "a whole seam under one foot"
        lines[i:i+3] = ["\t".join((*f[:4], str(len(stay)), str(len(stay)))),
                        "master\t"+" ".join(q[0] for q in stay), "slave\t"+" ".join(q[1] for q in stay)]
    taken = {(r.split("\t")[2], q) for i, r in enumerate(lines) if r.startswith("tie\t") for q in lines[i+2].split("\t")[1].split()}
    for other, pairs in turned.items():
        assert not any((other, q[0]) in taken for q in pairs), "a seam node of three zones under a foot"
        yield from (f"tie\t{sheet}\t{other}\t0\t{len(pairs)}\t{len(pairs)}",
                    "master\t"+" ".join(q[1] for q in pairs), "slave\t"+" ".join(q[0] for q in pairs))


def stand(text, part, depth, clear=.0024):
    """Give the feet of an upright plate their depth (m) on the sheets below."""
    lines = text.rstrip("\n").split("\n")
    ties = []
    for head in [r for r in lines if r.startswith("tie\t") and r.split("\t")[2] == part]:
        i, below = lines.index(head), head.split("\t")[1]      # the sheets above it grow
        line = np.array(lines[i+1].split("\t")[1].split(), int)
        at = next(k for k, r in enumerate(lines) if r.startswith(f"component\t{below}\t"))
        row = lines[at].split("\t")
        regions, count, faces = map(int, row[4:7])
        first = at+1+regions
        nodes = np.array([r.split("\t")[1:7] for r in lines[first:first+count]], float)
        tri = np.array([r.split("\t")[1:5] for r in lines[first+count:first+count+faces]], int)
        foot = nodes[line][:, [0, 2]]
        rows = [np.array([x, z+k*depth/2]) for k in (-1, 1) for x, z in foot]
        nodes, tri, region = refine(nodes, tri[:, :3], tri[:, 3], rows, clear)
        p = nodes[:, [0, 2]]
        under = (abs(p[:, 1]-foot[:, 1].mean()) <= depth/2+6e-4) & \
            (p[:, 0] >= foot[:, 0].min()-6e-4) & (p[:, 0] <= foot[:, 0].max()+6e-4)
        under[line] = False
        slaves = np.flatnonzero(under)
        masters = [line[np.hypot(*(foot-p[k]).T).argmin()] for k in slaves]
        ties += hand_over(lines, below, set(slaves.tolist()))
        ties += [f"tie\t{below}\t{below}\t0\t{len(slaves)}\t{len(slaves)}",
                 "master\t"+" ".join(map(str, masters)), "slave\t"+" ".join(map(str, slaves))]
        lines[first:first+count+faces] = \
            ["node\t"+"\t".join(f"{v:.9f}" for v in n) for n in nodes] + \
            ["tri\t%d\t%d\t%d\t%d" % (*t, r) for t, r in zip(tri, region)]
        lines[at] = "\t".join((*row[:5], str(len(nodes)), str(len(tri)), *row[7:]))
    last = max(i for i, r in enumerate(lines) if r.startswith("slave\t"))
    lines[last+1:last+1] = ties
    return "\n".join(lines)+"\n"


def relabel(lines, part, pack):
    """Give one part its own material label, in its component row and in the list of packs."""
    at = next(i for i, r in enumerate(lines) if r.startswith(f"component\t{part}\t"))
    row = lines[at].split("\t")
    row[2] = pack
    lines[at] = "\t".join(row)
    at = next(i for i, r in enumerate(lines) if r.startswith("meta\tpacks\t"))
    lines[at] = "meta\tpacks\t"+", ".join(
        f"{part}={pack}" if p.startswith(part+"=") else p for p in lines[at].split("\t")[2].split(", "))


def build(base, outline, part, depths, density, notches, edge=1.4, pack=None):
    table = Assembly(base, part)
    loops = read_outline(outline)
    placed, ground, stretch = seat(loops, table.seats, notches)
    xy, faces, size = mesh(placed, edge)
    crown = np.interp(xy[:, 0], *notches.T)
    down = np.clip((xy[:, 1]-crown)/(ground(xy[:, 0])-crown), 0, 1)
    arch = down[abs(xy[:, 0]) < 3].max()
    depth = np.interp(down, (0, arch, 1), depths)
    mass = (size*depth[faces].mean(axis=1)).sum()*density*1e-6
    points = np.column_stack((xy*1e-3, np.full(len(xy), table.nodes[:, 2].mean())))
    slaves = []
    for s in table.seats:
        nodes = [int(np.argmin(((xy-p)**2).sum(axis=1))) for p in s[:, :2]]
        if max(np.hypot(*(xy[nodes]-s[:, :2]).T)) > 1e-6:
            raise ValueError("The seat lost a node")
        points[nodes] = s*1e-3
        slaves.append(nodes)
    meta = [f"meta\t{part}\ttraced outline {outline.name}, seated on the same tied nodes and under the same drives by "
            f"seat_traced_plate.py: heights stretched by {stretch.min():.3f} to {stretch.max():.3f}, grain across x, "
            f"area {size.sum()/100:.2f} cm2, depth {depths[0]:g} mm at the crown, {depths[1]:g} mm over the arch and "
            f"{depths[2]:g} mm at the soles, {mass:.2f} g at {density:g} kg/m3; each sole stands on a rigid footprint of its own depth, "
            "whose nodes the mesh rows of the sheets below do not count",
            f"meta\t{part}_mesh\t{len(xy)} vertices, {len(faces)} triangles, {len(placed)-1} cut-outs, edge {edge:g} mm",
            f"meta\tnodal_thickness_mm_{part}\t"+" ".join(f"{d:.4f}" for d in depth)]
    text = stand(table.replace(points, faces, depth*1e-3, (1., 0., 0.), slaves, meta), part, depths[2]*1e-3)
    lines = text.split("\n")
    count = [sum(r.startswith(kind+"\t") for r in lines) for kind in ("component", "node", "tri", "tie")]
    total = next(i for i, r in enumerate(lines) if r.startswith("meta\ttotals\t"))
    lines[total] = "meta\ttotals\t%d components, %d nodes, %d triangles, %d ties" % tuple(count)
    if pack is not None:
        relabel(lines, part, pack)
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("outline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", default="bridge")
    parser.add_argument("--depths", type=float, nargs=3, required=True, metavar=("CROWN", "ARCH", "SOLE"), help="mm")
    parser.add_argument("--density", type=float, required=True, help="kg/m3, from the part's material card")
    parser.add_argument("--notches", type=float, nargs="+", required=True,
                        help="x y pairs along the crown, mm, in the table's axes")
    parser.add_argument("--edge", type=float, default=1.4, help="mm")
    parser.add_argument("--pack", help="material label of the part, if not the base table's")
    args = parser.parse_args()
    text = build(args.base.read_text(), args.outline, args.part, args.depths, args.density,
                 np.array(args.notches).reshape(-1, 2), args.edge, args.pack)
    with args.output.open("x") as file:
        file.write(text)
