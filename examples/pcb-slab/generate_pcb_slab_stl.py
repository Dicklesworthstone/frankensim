#!/usr/bin/env python3
"""Generate the two-region PCB slab corpus shells: pcb-substrate.stl and pcb-spreader.stl.

A 40 x 30 mm two-layer PCB stack consisting of two closed, consistently oriented
box shells meeting on an exact coincident contact plane at z = 3.2 mm:
  - pcb-substrate.stl: z in [0.0, 3.2] mm (volume 3.840e-6 m^3, area 2.848e-3 m^2)
  - pcb-spreader.stl:  z in [3.2, 4.8] mm (volume 1.920e-6 m^3, area 2.624e-3 m^2)

Both shells subdivide their (x, y) faces on the exact same 4 x 3 grid
(10 x 10 mm tiles: x = 0/10/20/30/40 mm, y = 0/10/20/30 mm) with matching
diagonal orientation so every triangle on z = 3.2 mm has an exact opposite-normal
twin on the other solid (24 matching contact triangles, A_joint = 1.200e-3 m^2)
while keeping cell aspect ratios <= 6.25:1 for clean volumetric recovery.

Each generated shell is checked for manifold closure, exact analytic volume,
exact exterior surface area, and Euler characteristic 2.

Usage:
  python3 examples/pcb-slab/generate_pcb_slab_stl.py examples/pcb-slab/pcb-substrate.stl examples/pcb-slab/pcb-spreader.stl
"""
import sys

XS = [0.0, 0.010, 0.020, 0.030, 0.040]
YS = [0.0, 0.010, 0.020, 0.030]
Z_MID = 0.0032
Z_TOP = 0.0048


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def build_box(z0: float, z1: float):
    facets = []

    def quad(corners, outward):
        a, b, c, d = corners
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
        dot = sum(n[i] * outward[i] for i in range(3))
        assert dot != 0.0, "degenerate quad"
        if dot < 0.0:
            a, b, c, d = a, d, c, b
        facets.append((tuple(outward), a, b, c))
        facets.append((tuple(outward), a, c, d))

    # Bottom and top z-faces subdivided on the shared (XS, YS) grid.
    for x0, x1 in zip(XS, XS[1:]):
        for y0, y1 in zip(YS, YS[1:]):
            quad([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0.0, 0.0, -1.0))
            quad([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0.0, 0.0, 1.0))

    # Four perimeter walls subdivided at the same (XS, YS) grid lines.
    for x0, x1 in zip(XS, XS[1:]):
        quad([(x0, YS[0], z0), (x1, YS[0], z0), (x1, YS[0], z1), (x0, YS[0], z1)], (0.0, -1.0, 0.0))
        quad([(x0, YS[-1], z0), (x1, YS[-1], z0), (x1, YS[-1], z1), (x0, YS[-1], z1)], (0.0, 1.0, 0.0))
    for y0, y1 in zip(YS, YS[1:]):
        quad([(XS[0], y0, z0), (XS[0], y1, z0), (XS[0], y1, z1), (XS[0], y0, z1)], (-1.0, 0.0, 0.0))
        quad([(XS[-1], y0, z0), (XS[-1], y1, z0), (XS[-1], y1, z1), (XS[-1], y0, z1)], (1.0, 0.0, 0.0))

    edges = {}
    for _, a, b, c in facets:
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
    bad = [e for e, k in edges.items() if k != 1 or (e[1], e[0]) not in edges]
    assert not bad, f"non-manifold edges: {bad[:4]}"

    vol = area = 0.0
    for _, a, b, c in facets:
        vol += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
        area += 0.5 * sum(x * x for x in n) ** 0.5

    lx, ly, lz = XS[-1] - XS[0], YS[-1] - YS[0], z1 - z0
    expected_vol = lx * ly * lz
    expected_area = 2.0 * (lx * ly + lx * lz + ly * lz)
    assert abs(vol - expected_vol) < 1e-15 and vol > 0.0, (vol, expected_vol)
    assert abs(area - expected_area) < 1e-12, (area, expected_area)
    verts = {p for _, a, b, c in facets for p in (a, b, c)}
    euler = len(verts) - len(edges) // 2 + len(facets)
    assert euler == 2, f"expected Euler=2, got {euler}"
    return facets, vol, area


def write_stl(path: str, name: str, facets) -> int:
    lines = [f"solid {name}\n"]
    for nrm, a, b, c in facets:
        lines.append("  facet normal %f %f %f\n    outer loop\n" % nrm)
        for v in (a, b, c):
            lines.append("      vertex %f %f %f\n" % v)
        lines.append("    endloop\n  endfacet\n")
    lines.append(f"endsolid {name}\n")
    payload = "".join(lines).encode("ascii")
    with open(path, "wb") as f:
        f.write(payload)
    return fnv1a64(payload)


def main():
    sub_out, spr_out = sys.argv[1], sys.argv[2]
    sub_facets, sub_vol, sub_area = build_box(0.0, Z_MID)
    spr_facets, spr_vol, spr_area = build_box(Z_MID, Z_TOP)

    # Confirm exact triangle-by-triangle matching on the shared z = Z_MID plane.
    sub_joint = {frozenset((a, b, c)) for _, a, b, c in sub_facets if a[2] == b[2] == c[2] == Z_MID}
    spr_joint = {frozenset((a, b, c)) for _, a, b, c in spr_facets if a[2] == b[2] == c[2] == Z_MID}
    assert len(sub_joint) == 24 and sub_joint == spr_joint, "mismatched contact triangulation"

    sub_hash = write_stl(sub_out, "pcb_substrate", sub_facets)
    spr_hash = write_stl(spr_out, "pcb_spreader", spr_facets)
    print(
        f"substrate: facets={len(sub_facets)} volume_m3={sub_vol:.6e} area_m2={sub_area:.6e} "
        f"source_hash={sub_hash:016x} -> {sub_out}"
    )
    print(
        f"spreader:  facets={len(spr_facets)} volume_m3={spr_vol:.6e} area_m2={spr_area:.6e} "
        f"source_hash={spr_hash:016x} -> {spr_out}"
    )


if __name__ == "__main__":
    main()
