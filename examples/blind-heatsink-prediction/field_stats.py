#!/usr/bin/env python3
"""field_stats.py FIELD.vtu [Z_HEATED]: temperatures of the heated base underside from a frankensim field file.

Reads the ASCII VTK unstructured grid that `frankensim run` writes (point temperatures on tetrahedra) and prints
one JSON line: the hottest point temperature, and the area-weighted mean over the triangles of the mesh that lie
in the plane z = Z_HEATED (default -0.003 m, the 50 x 50 mm heated face), with that face's area for a check.
A triangle's mean is the mean of its three corner values (exact for the linear field).
"""
import json
import re
import sys

TET_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


def arrays(text):
    out = {}
    for m in re.finditer(r'<DataArray[^>]*Name="([^"]+)"[^>]*>(.*?)</DataArray>', text, re.S):
        out[m.group(1)] = m.group(2).split()
    return out


def main():
    path = sys.argv[1]
    z0 = float(sys.argv[2]) if len(sys.argv) > 2 else -0.003
    with open(path) as f:
        a = arrays(f.read())
    xyz = list(map(float, a['Points']))
    pts = [xyz[i:i + 3] for i in range(0, len(xyz), 3)]
    temp = list(map(float, a['temperature']))
    conn = list(map(int, a['connectivity']))
    offs = list(map(int, a['offsets']))
    types = list(map(int, a['types']))
    tol = 1e-9
    seen = set()
    area_sum = weighted = 0.0
    start = 0
    for end, kind in zip(offs, types):
        cell = conn[start:end]
        start = end
        if kind != 10:  # VTK_TETRA only
            continue
        for f in TET_FACES:
            tri = tuple(sorted(cell[i] for i in f))
            if tri in seen or any(abs(pts[v][2] - z0) > tol for v in tri):
                continue
            seen.add(tri)
            (x0, y0, _), (x1, y1, _), (x2, y2, _) = (pts[v] for v in tri)
            area = abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2
            area_sum += area
            weighted += area * sum(temp[v] for v in tri) / 3
    face = [temp[i] for i, p in enumerate(pts) if abs(p[2] - z0) <= tol]
    print(json.dumps({
        'field': path.rsplit('/', 1)[-1], 'points': len(pts), 'cells': len(types),
        'cell_types': sorted(set(types)), 't_max_points': max(temp), 't_min_points': min(temp),
        'heated_face_z': z0, 'heated_face_area_m2': area_sum, 'heated_face_triangles': len(seen),
        'heated_face_mean_k': weighted / area_sum if area_sum else None,
        'heated_face_max_k': max(face) if face else None, 'heated_face_min_k': min(face) if face else None,
    }))


if __name__ == '__main__':
    main()
