#!/usr/bin/env python3
"""Generate vented-enclosure.stl: ONE closed sphere-topology shell with a through-vent into an interior cavity.

Outer box 60 x 40 x 30 mm at the origin, wall thickness t = 5 mm, interior void
50 x 30 x 20 mm (x in [5, 55], y in [5, 35], z in [5, 25] mm), and one full-height
slot vent through the x = 60 mm wall (y in [14, 26] mm, z in [5, 25] mm), matching
crates/fs-mesh/tests/body_corpus.rs::vented_enclosure().

Every face of both the outer and inner boxes is emitted on one shared breakpoint
grid so no T-junctions occur: every directed edge appears once and has an exact
opposite twin. Because the vent joins the interior cavity to the outside, nothing
is a sealed void and every wall is a thin 5 mm solid feature between two constraint
surfaces (Euler characteristic V - E + F = 2).

The generator asserts manifold closure, consistent outward orientation, exact
analytic solid volume (72000 - 30000 - 1200 = 40800 mm^3 = 4.08e-5 m^3), exact
exterior area (10800 + 6200 - 480 + 320 = 16840 mm^2 = 1.684e-2 m^2), and Euler
characteristic 2.

Usage:
  python3 examples/vented-enclosure/generate_vented_enclosure_stl.py examples/vented-enclosure/vented-enclosure.stl
"""
import sys

BX, BY, BZ, T = 0.060, 0.040, 0.030, 0.005
VENT = (0.014, 0.026, T, BZ - T)  # (vy0, vy1, vz0, vz1) on x = BX wall

XS = sorted({0.0, T, BX - T, BX})
YS = sorted({0.0, T, VENT[0], VENT[1], BY - T, BY})
ZS = sorted({0.0, T, VENT[2], VENT[3], BZ - T, BZ})


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def clip(vals, lo, hi):
    return [x for x in vals if lo - 1e-12 <= x <= hi + 1e-12]


def build():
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

    def grid_face(axis, fixed, outward, us, vs, skip_vent):
        vy0, vy1, vz0, vz1 = VENT
        for u0, u1 in zip(us, us[1:]):
            for v0, v1 in zip(vs, vs[1:]):
                if (
                    skip_vent
                    and u0 >= vy0 - 1e-12
                    and u1 <= vy1 + 1e-12
                    and v0 >= vz0 - 1e-12
                    and v1 <= vz1 + 1e-12
                ):
                    continue
                if axis == 0:
                    at = lambda u, v: (fixed, u, v)
                elif axis == 1:
                    at = lambda u, v: (u, fixed, v)
                else:
                    at = lambda u, v: (u, v, fixed)
                quad([at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)], outward)

    # Outer box faces.
    grid_face(0, 0.0, (-1.0, 0.0, 0.0), YS, ZS, False)
    grid_face(0, BX, (1.0, 0.0, 0.0), YS, ZS, True)
    grid_face(1, 0.0, (0.0, -1.0, 0.0), XS, ZS, False)
    grid_face(1, BY, (0.0, 1.0, 0.0), XS, ZS, False)
    grid_face(2, 0.0, (0.0, 0.0, -1.0), XS, YS, False)
    grid_face(2, BZ, (0.0, 0.0, 1.0), XS, YS, False)

    # Inner cavity faces (outward normals point from solid into the cavity).
    xi, yi, zi = clip(XS, T, BX - T), clip(YS, T, BY - T), clip(ZS, T, BZ - T)
    grid_face(0, T, (1.0, 0.0, 0.0), yi, zi, False)
    grid_face(0, BX - T, (-1.0, 0.0, 0.0), yi, zi, True)
    grid_face(1, T, (0.0, 1.0, 0.0), xi, zi, False)
    grid_face(1, BY - T, (0.0, -1.0, 0.0), xi, zi, False)
    grid_face(2, T, (0.0, 0.0, 1.0), xi, yi, False)
    grid_face(2, BZ - T, (0.0, 0.0, -1.0), xi, yi, False)

    # Vent tunnel walls from x = BX - T to x = BX (normals point into the vent).
    vy0, vy1, vz0, vz1 = VENT
    quad([(BX - T, vy0, vz0), (BX, vy0, vz0), (BX, vy0, vz1), (BX - T, vy0, vz1)], (0.0, 1.0, 0.0))
    quad([(BX - T, vy1, vz0), (BX, vy1, vz0), (BX, vy1, vz1), (BX - T, vy1, vz1)], (0.0, -1.0, 0.0))
    quad([(BX - T, vy0, vz0), (BX, vy0, vz0), (BX, vy1, vz0), (BX - T, vy1, vz0)], (0.0, 0.0, 1.0))
    quad([(BX - T, vy0, vz1), (BX, vy0, vz1), (BX, vy1, vz1), (BX - T, vy1, vz1)], (0.0, 0.0, -1.0))

    # Manifold closure & orientation checks.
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

    expected_vol = BX * BY * BZ - (BX - 2 * T) * (BY - 2 * T) * (BZ - 2 * T) - (vy1 - vy0) * (vz1 - vz0) * T
    expected_area = (
        2.0 * (BX * BY + BX * BZ + BY * BZ)
        + 2.0 * ((BX - 2 * T) * (BY - 2 * T) + (BX - 2 * T) * (BZ - 2 * T) + (BY - 2 * T) * (BZ - 2 * T))
        - 2.0 * (vy1 - vy0) * (vz1 - vz0)
        + 2.0 * ((vy1 - vy0) + (vz1 - vz0)) * T
    )
    assert abs(vol - expected_vol) < 1e-15 and vol > 0.0, (vol, expected_vol)
    assert abs(area - expected_area) < 1e-12, (area, expected_area)
    verts = {p for _, a, b, c in facets for p in (a, b, c)}
    euler = len(verts) - len(edges) // 2 + len(facets)
    assert euler == 2, f"expected sphere topology Euler=2, got {euler}"
    return facets, vol, area


def main():
    out = sys.argv[1]
    facets, vol, area = build()
    lines = ["solid vented_enclosure\n"]
    for nrm, a, b, c in facets:
        lines.append("  facet normal %f %f %f\n    outer loop\n" % nrm)
        for v in (a, b, c):
            lines.append("      vertex %f %f %f\n" % v)
        lines.append("    endloop\n  endfacet\n")
    lines.append("endsolid vented_enclosure\n")
    payload = "".join(lines).encode("ascii")
    with open(out, "wb") as f:
        f.write(payload)
    print(
        f"facets={len(facets)} volume_m3={vol:.6e} area_m2={area:.6e} "
        f"source_hash={fnv1a64(payload):016x} -> {out}"
    )


if __name__ == "__main__":
    main()
