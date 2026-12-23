#!/usr/bin/env python3
"""Write the two heat sinks of the blind prediction as closed ASCII STL shells, in metres.

Coordinates follow the blind specification: x streamwise from the test-section inlet, y spanwise from the
channel centreline, z up from the channel floor. The base plate is 50 x 50 x 3 mm under the floor
(x 85..135 mm, y -25..25 mm, z -3..0 mm). Its fins or pins stand on it inside the 36 x 36 mm square
x 92..128 mm, y -18..18 mm, 38 mm high. Solid volume above the base is 19 200 mm3 for both, as specified.

  rf7: 7 plate fins, 36 mm long, 2.00501 mm thick, outer faces at y = +-18 mm.
  pf7: 7 x 7 in-line pins of diameter 3.623 mm. Each pin is a 16-sided prism with the circle's area, so the
       solid volume is exact and the side area is 0.65 % larger than the cylinder's.

Every facet is a triangle whose edges are shared with exactly one other facet (checked on the written text,
which is what an importer joins), normals point out (checked by the signed volume), and the enclosed volume is
compared with the analytic one. A point computed along two routes (a pin cell's ring and the strip beside the
cell block) can differ in its last digits; every point is therefore taken from a pool that merges points closer
than 1e-7 mm into the first one seen, so each point is written with one spelling.
Usage: make_heatsinks.py OUTDIR   (writes rf7.stl, pf7.stl and geometry.json)
"""
import itertools
import json
import math
import os
import sys

MM = 1e-3
BASE_X, BASE_Y, BASE_Z = (85.0, 135.0), (-25.0, 25.0), (-3.0, 0.0)
FIN_X, FIN_Y, HEIGHT = (92.0, 128.0), (-18.0, 18.0), 38.0
SOLID_ABOVE = 19200.0  # mm3, both specimens
SIDES = 16  # polygon sides per pin; a multiple of 8 puts a vertex on each cell corner ray


class Pool:
    """Returns, for each point, the first point seen within TOL mm of it in every axis (TOL far below any feature)."""
    TOL = 1e-7

    def __init__(self):
        self.cells = {}

    def __call__(self, p):
        k = tuple(math.floor(x / self.TOL) for x in p)
        for d in itertools.product((-1, 0, 1), repeat=3):
            q = self.cells.get(tuple(a + b for a, b in zip(k, d)))
            if q is not None and all(abs(a - b) <= self.TOL for a, b in zip(p, q)):
                return q
        self.cells[k] = p
        return p


def spelled(p):
    return '{:.9e} {:.9e} {:.9e}'.format(*(x * MM for x in p))


def write_stl(path, name, tris):
    with open(path, 'w', encoding='ascii') as f:
        f.write(f'solid {name}\n')
        for a, b, c in tris:
            u = [b[i] - a[i] for i in range(3)]
            v = [c[i] - a[i] for i in range(3)]
            n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
            m = math.sqrt(sum(x * x for x in n)) or 1.0
            f.write('  facet normal {:.9e} {:.9e} {:.9e}\n    outer loop\n'.format(*(x / m for x in n)))
            for p in (a, b, c):
                f.write(f'      vertex {spelled(p)}\n')
            f.write('    endloop\n  endfacet\n')
        f.write(f'endsolid {name}\n')


def check(tris, expected_volume, label):
    """Closed, consistently oriented, outward, with the expected volume (all in mm)."""
    key = spelled
    edges = {}
    for a, b, c in tris:
        for p, q in ((a, b), (b, c), (c, a)):
            edges[(key(p), key(q))] = edges.get((key(p), key(q)), 0) + 1
    bad = [e for e, n in edges.items() if n != 1 or edges.get((e[1], e[0]), 0) != 1]
    assert not bad, f'{label}: {len(bad)} edges not shared exactly once each way, e.g. {bad[:3]}'
    vol = sum((a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
               + a[2] * (b[0] * c[1] - b[1] * c[0])) for a, b, c in tris) / 6.0
    assert abs(vol - expected_volume) < 1e-6 * expected_volume, f'{label}: volume {vol} != {expected_volume}'
    area = 0.0
    for a, b, c in tris:
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        area += 0.5 * math.sqrt(sum(x * x for x in n))
    worst = min(min_angle(t) for t in tris)
    return vol, area, worst


def min_angle(t):
    def ang(p, q, r):
        u = [q[i] - p[i] for i in range(3)]
        v = [r[i] - p[i] for i in range(3)]
        cu = sum(x * y for x, y in zip(u, v)) / (math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(x * x for x in v)))
        return math.degrees(math.acos(max(-1.0, min(1.0, cu))))
    a, b, c = t
    return min(ang(a, b, c), ang(b, c, a), ang(c, a, b))


def quad(p, q, r, s):
    """Two triangles of the planar quad p-q-r-s given counter-clockwise seen from outside."""
    return [(p, q, r), (p, r, s)]


# ---------------------------------------------------------------- rf7: union of boxes on one tensor grid
def rf7():
    t = SOLID_ABOVE / (7 * HEIGHT * (FIN_X[1] - FIN_X[0]))
    pitch = (FIN_Y[1] - FIN_Y[0] - t) / 6
    fins = [(FIN_Y[0] + k * pitch, FIN_Y[0] + k * pitch + t) for k in range(7)]
    xs = [BASE_X[0], FIN_X[0], FIN_X[1], BASE_X[1]]
    ys = sorted({BASE_Y[0], BASE_Y[1], *[y for f in fins for y in f]})
    zs = [BASE_Z[0], BASE_Z[1], HEIGHT]

    def solid(i, j, k):
        if not (0 <= i < len(xs) - 1 and 0 <= j < len(ys) - 1 and 0 <= k < len(zs) - 1):
            return False
        if k == 0:
            return True
        xm, ym = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
        return FIN_X[0] < xm < FIN_X[1] and any(a < ym < b for a, b in fins)

    tris = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            for k in range(len(zs) - 1):
                if not solid(i, j, k):
                    continue
                x0, x1, y0, y1, z0, z1 = xs[i], xs[i + 1], ys[j], ys[j + 1], zs[k], zs[k + 1]
                if not solid(i - 1, j, k):
                    tris += quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0))
                if not solid(i + 1, j, k):
                    tris += quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))
                if not solid(i, j - 1, k):
                    tris += quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
                if not solid(i, j + 1, k):
                    tris += quad((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0))
                if not solid(i, j, k - 1):
                    tris += quad((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0))
                if not solid(i, j, k + 1):
                    tris += quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
    gap = pitch - t
    info = {'fin_thickness_mm': t, 'fin_pitch_mm': pitch, 'fin_gap_mm': gap,
            'fin_passage_area_mm2': 6 * gap * HEIGHT,
            'gap_hydraulic_diameter_mm': 4 * gap * HEIGHT / (2 * (gap + HEIGHT)),
            'fin_wetted_area_mm2': 7 * (2 * HEIGHT * 36 + 36 * t + 2 * HEIGHT * t)}
    return tris, info


# ---------------------------------------------------------------- pf7: pins in square cells
def pf7():
    d = math.sqrt(4 * SOLID_ABOVE / (math.pi * HEIGHT * 49))
    pitch = (FIN_Y[1] - FIN_Y[0] - d) / 6
    cx0, cy0 = FIN_X[0] + d / 2, FIN_Y[0] + d / 2
    rv = d / 2 * math.sqrt(2 * math.pi / (SIDES * math.sin(2 * math.pi / SIDES)))  # equal-area polygon
    angles = [2 * math.pi * k / SIDES for k in range(SIDES)]
    half = pitch / 2
    offs = sorted({round(half * math.tan(a), 12) for a in angles if abs(math.cos(a)) >= abs(math.sin(a)) - 1e-12
                   and math.cos(a) > 0})  # where the corner-to-corner rays cut one cell side
    centres_x = [cx0 + i * pitch for i in range(7)]
    centres_y = [cy0 + j * pitch for j in range(7)]
    # x positions of every vertex on the block's top/bottom boundary (cell sides), and likewise in y
    bx = sorted({round(c + o, 9) for c in centres_x for o in offs})
    by = sorted({round(c + o, 9) for c in centres_y for o in offs})
    zs = [0.0] + [HEIGHT * (k + 1) / 8 for k in range(8)]
    tris = []

    def ray_hit(cx, cy, a):
        c, s = math.cos(a), math.sin(a)
        r = half / max(abs(c), abs(s))
        return (cx + r * c, cy + r * s)

    for cx in centres_x:
        for cy in centres_y:
            poly = [(cx + rv * math.cos(a), cy + rv * math.sin(a)) for a in angles]
            ring = [ray_hit(cx, cy, a) for a in angles]
            for k in range(SIDES):
                n = (k + 1) % SIDES
                # top face of the base between the cell square and the pin foot (z = 0, normal +z)
                tris += quad((ring[k][0], ring[k][1], 0.0), (ring[n][0], ring[n][1], 0.0),
                             (poly[n][0], poly[n][1], 0.0), (poly[k][0], poly[k][1], 0.0))
                # pin side in 8 storeys (normal outward from the pin axis)
                for z0, z1 in zip(zs[:-1], zs[1:]):
                    tris += quad((poly[k][0], poly[k][1], z0), (poly[n][0], poly[n][1], z0),
                                 (poly[n][0], poly[n][1], z1), (poly[k][0], poly[k][1], z1))
                # pin top, fan from the axis
                tris.append(((cx, cy, HEIGHT), (poly[k][0], poly[k][1], HEIGHT), (poly[n][0], poly[n][1], HEIGHT)))
    # the base top outside the cell block: four strips and four corner squares, sharing the block's boundary points
    X0, X1, Y0, Y1 = bx[0], bx[-1], by[0], by[-1]
    ex = [BASE_X[0]] + bx + [BASE_X[1]]
    ey = [BASE_Y[0]] + by + [BASE_Y[1]]
    for a, b in zip(bx[:-1], bx[1:]):
        tris += quad((a, BASE_Y[0], 0.0), (b, BASE_Y[0], 0.0), (b, Y0, 0.0), (a, Y0, 0.0))
        tris += quad((a, Y1, 0.0), (b, Y1, 0.0), (b, BASE_Y[1], 0.0), (a, BASE_Y[1], 0.0))
    for a, b in zip(by[:-1], by[1:]):
        tris += quad((BASE_X[0], a, 0.0), (X0, a, 0.0), (X0, b, 0.0), (BASE_X[0], b, 0.0))
        tris += quad((X1, a, 0.0), (BASE_X[1], a, 0.0), (BASE_X[1], b, 0.0), (X1, b, 0.0))
    for (xa, xb) in ((BASE_X[0], X0), (X1, BASE_X[1])):
        for (ya, yb) in ((BASE_Y[0], Y0), (Y1, BASE_Y[1])):
            tris += quad((xa, ya, 0.0), (xb, ya, 0.0), (xb, yb, 0.0), (xa, yb, 0.0))
    # the four sides of the base, each a strip matching the top's boundary points
    z0, z1 = BASE_Z
    for a, b in zip(ex[:-1], ex[1:]):
        tris += quad((a, BASE_Y[0], z0), (b, BASE_Y[0], z0), (b, BASE_Y[0], z1), (a, BASE_Y[0], z1))
        tris += quad((a, BASE_Y[1], z0), (a, BASE_Y[1], z1), (b, BASE_Y[1], z1), (b, BASE_Y[1], z0))
    for a, b in zip(ey[:-1], ey[1:]):
        tris += quad((BASE_X[0], a, z0), (BASE_X[0], a, z1), (BASE_X[0], b, z1), (BASE_X[0], b, z0))
        tris += quad((BASE_X[1], a, z0), (BASE_X[1], b, z0), (BASE_X[1], b, z1), (BASE_X[1], a, z1))
    # the bottom, a tensor grid on the same boundary points (normal -z)
    for a, b in zip(ex[:-1], ex[1:]):
        for c, e in zip(ey[:-1], ey[1:]):
            tris += quad((a, c, z0), (a, e, z0), (b, e, z0), (b, c, z0))
    gap = pitch - d
    info = {'pin_diameter_mm': d, 'pin_pitch_mm': pitch, 'pin_gap_mm': gap, 'polygon_sides': SIDES,
            'polygon_vertex_radius_mm': rv,
            'minimum_free_area_mm2': 6 * gap * HEIGHT,
            'pin_side_area_mm2_polygon': 49 * SIDES * 2 * rv * math.sin(math.pi / SIDES) * HEIGHT,
            'pin_side_area_mm2_cylinder': 49 * math.pi * d * HEIGHT}
    return tris, info


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    report = {}
    base_volume = (BASE_X[1] - BASE_X[0]) * (BASE_Y[1] - BASE_Y[0]) * (BASE_Z[1] - BASE_Z[0])
    for name, make in (('rf7', rf7), ('pf7', pf7)):
        tris, info = make()
        pool = Pool()
        tris = [tuple(pool(p) for p in t) for t in tris]
        vol, area, worst = check(tris, base_volume + SOLID_ABOVE, name)
        write_stl(os.path.join(out, f'{name}.stl'), name, tris)
        info.update({'facets': len(tris), 'volume_mm3': vol, 'surface_area_mm2': area,
                     'smallest_facet_angle_deg': worst})
        report[name] = info
        print(name, json.dumps(info))
    with open(os.path.join(out, 'geometry.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write('\n')


if __name__ == '__main__':
    main()
