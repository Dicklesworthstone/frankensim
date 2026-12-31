"""The decks olson-hazell-plate.inp and nafems-fv52.inp, and an independent solve of each.

Both are plates of 20-node bricks. The script solves the same mesh with numpy and scipy (serendipity
bricks, stiffness on 3 x 3 x 3 Gauss points as Abaqus integrates C3D20, consistent mass on 4 x 4 x 4;
on these boxes both are exact) and prints the frequencies. Given a deck path, it also writes the deck
there. It refuses to overwrite a file.

    python3 plate_decks.py olson-hazell NX NY1 NZP NZR [deck.inp]    (shipped: 24 12 1 2)
    python3 plate_decks.py fv52 N NZ [deck.inp]                       (shipped: 4 1)

olson-hazell: Olson and Hazell's integral rib-stiffened plate (J. Sound Vib. 50 (1977) 43-61),
203 x 203 x 1.37 mm aluminium, clamped on all four edges, with one rib on one side, through the
middle along x, 6.35 mm thick and 12.7 mm deep. E = 68.7 GPa, nu = 0.3, rho = 2820 kg/m3, from Thinh,
Binh and Tu, Vietnam J. Mech. 35 (2013) 31-50, Example 1; the 1.37 mm plate from Srivastava et al.,
Shock and Vibration 11 (2004) 9-19, Table 4. Both list the five frequencies Olson and Hazell
measured: 689, 725, 961, 986 and 1376 Hz. NX bricks along x, NY1 on each side of the rib (one brick
wide), NZP through the plate and NZR down the rib.

fv52: the NAFEMS benchmark FV52 (NAFEMS R0015, Selected benchmarks for natural frequency analysis),
a simply supported "solid" square plate of 10 x 10 x 1 m, E = 200 GPa, nu = 0.3, rho = 8000 kg/m3,
held along z on the four edges of its bottom face only, as Altair's verification problem OS-V 0455
for OptiStruct states it. Three rigid motions remain, so the deck asks for the modes above 1 Hz.
N x N bricks across the plate and NZ through it.
"""
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

CORNERS = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
MIDS = [(0, -1, -1), (1, 0, -1), (0, 1, -1), (-1, 0, -1), (0, -1, 1), (1, 0, 1), (0, 1, 1), (-1, 0, 1),
        (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
NODES20 = CORNERS + MIDS


def shape(xi, eta, zeta):
    n = np.zeros(20)
    d = np.zeros((20, 3))
    for a, (p, q, r) in enumerate(NODES20):
        if a < 8:
            f = (1 + p * xi) * (1 + q * eta) * (1 + r * zeta)
            s = p * xi + q * eta + r * zeta - 2
            n[a] = f * s / 8
            d[a, 0] = (p * (1 + q * eta) * (1 + r * zeta) * s + f * p) / 8
            d[a, 1] = (q * (1 + p * xi) * (1 + r * zeta) * s + f * q) / 8
            d[a, 2] = (r * (1 + p * xi) * (1 + q * eta) * s + f * r) / 8
        elif p == 0:
            n[a] = (1 - xi * xi) * (1 + q * eta) * (1 + r * zeta) / 4
            d[a] = [-2 * xi * (1 + q * eta) * (1 + r * zeta) / 4, q * (1 - xi * xi) * (1 + r * zeta) / 4,
                    r * (1 - xi * xi) * (1 + q * eta) / 4]
        elif q == 0:
            n[a] = (1 - eta * eta) * (1 + p * xi) * (1 + r * zeta) / 4
            d[a] = [p * (1 - eta * eta) * (1 + r * zeta) / 4, -2 * eta * (1 + p * xi) * (1 + r * zeta) / 4,
                    r * (1 - eta * eta) * (1 + p * xi) / 4]
        else:
            n[a] = (1 - zeta * zeta) * (1 + p * xi) * (1 + q * eta) / 4
            d[a] = [p * (1 - zeta * zeta) * (1 + q * eta) / 4, q * (1 - zeta * zeta) * (1 + p * xi) / 4,
                    -2 * zeta * (1 + p * xi) * (1 + q * eta) / 4]
    return n, d


def element(h, material):
    """Stiffness and consistent mass of a box h = (hx, hy, hz) of material (E, nu, rho)."""
    e, nu, rho = material
    lam = e * nu / ((1 + nu) * (1 - 2 * nu))
    mu = e / (2 * (1 + nu))
    dmat = np.full((3, 3), lam) + 2 * mu * np.eye(3)
    dmat = np.block([[dmat, np.zeros((3, 3))], [np.zeros((3, 3)), mu * np.eye(3)]])
    jac = np.array(h) / 2
    det = jac.prod()
    k = np.zeros((60, 60))
    m = np.zeros((60, 60))
    g3, w3 = np.polynomial.legendre.leggauss(3)
    g4, w4 = np.polynomial.legendre.leggauss(4)
    for (gs, ws, which) in ((g3, w3, "k"), (g4, w4, "m")):
        for i, a in enumerate(gs):
            for j, b in enumerate(gs):
                for l, c in enumerate(gs):
                    w = ws[i] * ws[j] * ws[l] * det
                    n, d = shape(a, b, c)
                    if which == "k":
                        dx = d / jac
                        bm = np.zeros((6, 60))
                        bm[0, 0::3] = dx[:, 0]
                        bm[1, 1::3] = dx[:, 1]
                        bm[2, 2::3] = dx[:, 2]
                        bm[3, 0::3], bm[3, 1::3] = dx[:, 1], dx[:, 0]
                        bm[4, 1::3], bm[4, 2::3] = dx[:, 2], dx[:, 1]
                        bm[5, 0::3], bm[5, 2::3] = dx[:, 2], dx[:, 0]
                        k += w * bm.T @ dmat @ bm
                    else:
                        nn = np.outer(n, n) * rho * w
                        for c3 in range(3):
                            m[c3::3, c3::3] += nn
    return k, m


def bricks(xs, ys, zs, keep):
    """20-node bricks on the grid lines xs, ys, zs, for the cells (i, j, k) that keep accepts."""
    ids = {}
    coords = []

    def at(grid, twice):
        return grid[twice // 2] if twice % 2 == 0 else (grid[twice // 2] + grid[twice // 2 + 1]) / 2

    def node(i2, j2, k2):
        key = (i2, j2, k2)
        if key not in ids:
            ids[key] = len(coords)
            coords.append((at(xs, i2), at(ys, j2), at(zs, k2)))
        return ids[key]

    elems = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            for k in range(len(zs) - 1):
                if not keep(i, j, k):
                    continue
                conn = [node(2 * i + 1 + p, 2 * j + 1 + q, 2 * k + 1 + r) for (p, q, r) in NODES20]
                elems.append((conn, (xs[i + 1] - xs[i], ys[j + 1] - ys[j], zs[k + 1] - zs[k])))
    return np.array(coords), elems


def solve(coords, elems, material, held, modes, shift):
    """The `modes` frequencies nearest above `shift` (an eigenvalue, below all of them), with the
    degrees of freedom `held` (indices 3 * node + axis) fixed; also the free count and total mass."""
    cache = {}
    rows, cols, kv, mv = [], [], [], []
    for conn, h in elems:
        key = tuple(round(x, 12) for x in h)
        if key not in cache:
            cache[key] = element(h, material)
        ke, me = cache[key]
        dofs = np.array([[3 * a, 3 * a + 1, 3 * a + 2] for a in conn]).ravel()
        rows.append(np.repeat(dofs, 60))
        cols.append(np.tile(dofs, 60))
        kv.append(ke.ravel())
        mv.append(me.ravel())
    n = 3 * len(coords)
    r, c = np.concatenate(rows), np.concatenate(cols)
    k = sp.coo_matrix((np.concatenate(kv), (r, c)), shape=(n, n)).tocsc()
    m = sp.coo_matrix((np.concatenate(mv), (r, c)), shape=(n, n)).tocsc()
    mask = np.ones(n, bool)
    mask[held] = False
    free = np.flatnonzero(mask)
    kf, mf = k[free][:, free], m[free][:, free]
    vals = sla.eigsh(kf, k=modes, M=mf, sigma=shift, which="LM", return_eigenvectors=False)
    return np.sort(np.sqrt(np.abs(vals)) / (2 * np.pi)), len(free), m.sum() / 3


def write_deck(path, header, heading, coords, elems, material, name, held_nodes, boundary, frequency):
    e, nu, rho = material
    out = [f"** {line}" for line in header]
    out.append("*HEADING")
    out.append(heading)
    out.append("*NODE, NSET=NALL")
    for a, (p, q, r) in enumerate(coords):
        out.append(f"{a + 1}, {p:.9g}, {q:.9g}, {r:.9g}")
    out.append("*ELEMENT, TYPE=C3D20, ELSET=EALL")
    for i, (conn, _) in enumerate(elems):
        ids = [str(a + 1) for a in conn]
        out.append(f"{i + 1}, " + ", ".join(ids[:15]) + ",")
        out.append(", ".join(ids[15:]))
    out.append(f"*MATERIAL, NAME={name}")
    out.append("*ELASTIC")
    out.append(f"{e:.6g}, {nu}")
    out.append("*DENSITY")
    out.append(f"{rho:.6g}")
    out.append(f"*SOLID SECTION, ELSET=EALL, MATERIAL={name}")
    if len(held_nodes):  # a free part holds nothing and has no *BOUNDARY
        out.append("*NSET, NSET=EDGES")
        ids = [str(a + 1) for a in held_nodes]
        for s in range(0, len(ids), 16):
            out.append(", ".join(ids[s:s + 16]) + ("," if s + 16 < len(ids) else ""))
        out.append("*BOUNDARY")
        out.append(boundary)
    out.append("*STEP")
    out.append("*FREQUENCY, EIGENSOLVER=LANCZOS")
    out.append(frequency)
    out.append("*NODE FILE")
    out.append("U")
    out.append("*END STEP")
    with open(path, "x") as f:
        f.write("\n".join(out) + "\n")


def olson_hazell(nx, ny1, nzp, nzr, path):
    side, plate, rib_width, rib_depth = 0.203, 0.00137, 0.00635, 0.0127
    material = (68.7e9, 0.3, 2820.0)
    y1 = (side - rib_width) / 2
    xs = np.linspace(0, side, nx + 1)
    ys = np.concatenate([np.linspace(0, y1, ny1 + 1), [y1 + rib_width], np.linspace(y1 + rib_width, side, ny1 + 1)[1:]])
    zs = np.concatenate([np.linspace(-rib_depth, 0, nzr + 1), np.linspace(0, plate, nzp + 1)[1:]])
    coords, elems = bricks(xs, ys, zs, lambda i, j, k: k >= nzr or j == ny1)
    x, y = coords[:, 0], coords[:, 1]
    edges = np.flatnonzero((np.abs(x) < 1e-12) | (np.abs(x - side) < 1e-12) | (np.abs(y) < 1e-12)
                           | (np.abs(y - side) < 1e-12))
    held = np.concatenate([3 * edges + axis for axis in range(3)])
    t0 = time.time()
    f, nfree, mass = solve(coords, elems, material, held, 6, 0.0)
    spec = f"{nx} along x, {ny1} + 1 + {ny1} across, {nzp} through the plate, {nzr} down the rib"
    measured = [689.0, 725.0, 961.0, 986.0, 1376.0]
    rel = [f"{fi / mi - 1:+.2%}" for fi, mi in zip(f, measured)]
    print(f"{spec}: {len(elems)} elements, {len(coords)} nodes, {nfree} free dofs, mass {mass:.5f} kg, "
          f"{time.time() - t0:.1f} s")
    print("  Hz", " ".join(f"{x:.9f}" for x in f), "| vs measured", " ".join(rel))
    if path:
        header = [
            "Olson and Hazell's integral rib-stiffened plate (J. Sound Vib. 50 (1977) 43-61), clamped on all",
            "four edges: 203 x 203 x 1.37 mm aluminium with one rib on one side, 6.35 mm thick and 12.7 mm",
            "deep, through the middle along x. E = 68.7 GPa, nu = 0.3, rho = 2820 kg/m3 (Thinh, Binh and Tu,",
            "Vietnam J. Mech. 35 (2013), Example 1). Units: m, Pa, kg/m3, s; frequencies in Hz.",
            f"{len(elems)} C3D20 bricks: {spec}. Written by examples/frequency-deck/plate_decks.py.",
        ]
        write_deck(path, header, "olson-hazell rib-stiffened plate", coords, elems, material, "ALUMINIUM",
                   edges, "EDGES, ENCASTRE", "6")


def fv52(n, nz, path):
    side, thick = 10.0, 1.0
    material = (200e9, 0.3, 8000.0)
    xs = np.linspace(0, side, n + 1)
    zs = np.linspace(-thick / 2, thick / 2, nz + 1)
    coords, elems = bricks(xs, xs, zs, lambda i, j, k: True)
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    edges = np.flatnonzero((np.abs(z + thick / 2) < 1e-12)
                           & ((np.abs(x) < 1e-12) | (np.abs(x - side) < 1e-12) | (np.abs(y) < 1e-12)
                              | (np.abs(y - side) < 1e-12)))
    t0 = time.time()
    # Three rigid motions remain: shift below zero and take ten, then drop the three at zero.
    f, nfree, mass = solve(coords, elems, material, 3 * edges + 2, 10, -1.0)
    spec = f"{n} x {n} across the plate, {nz} through it"
    nafems = [45.897, 109.44, 109.44, 167.89, 193.59, 206.19, 206.19]
    print(f"{spec}: {len(elems)} elements, {len(coords)} nodes, {nfree} free dofs, mass {mass:.5f} kg, "
          f"{time.time() - t0:.1f} s")
    print("  rigid", " ".join(f"{x:.2g}" for x in f[:3]))
    print("  modes 4-10 Hz", " ".join(f"{x:.9f}" for x in f[3:]))
    print("  / NAFEMS", " ".join(f"{a / b:.4f}" for a, b in zip(f[3:], nafems)))
    if path:
        header = [
            "NAFEMS FV52 (NAFEMS R0015, Selected benchmarks for natural frequency analysis): a simply",
            "supported \"solid\" square plate, 10 x 10 x 1 m, E = 200 GPa, nu = 0.3, rho = 8000 kg/m3, held",
            "along z only, on the four edges of its bottom face (z = -0.5 m). Three rigid motions remain",
            "(along x, along y, and turning about z), so *FREQUENCY asks for the 7 modes above 1 Hz.",
            "Units: m, Pa, kg/m3, s; frequencies in Hz.",
            f"{len(elems)} C3D20 bricks: {spec}. Written by examples/frequency-deck/plate_decks.py.",
        ]
        write_deck(path, header, "nafems fv52 simply supported solid square plate", coords, elems, material,
                   "STEEL", edges, "EDGES, 3, 3", "7, 1.")


def main():
    case, args = sys.argv[1], sys.argv[2:]
    if case == "olson-hazell":
        olson_hazell(*(int(a) for a in args[:4]), args[4] if len(args) > 4 else None)
    elif case == "fv52":
        fv52(*(int(a) for a in args[:2]), args[2] if len(args) > 2 else None)
    else:
        sys.exit(f"unknown case {case}: olson-hazell or fv52")


if __name__ == "__main__":
    main()
