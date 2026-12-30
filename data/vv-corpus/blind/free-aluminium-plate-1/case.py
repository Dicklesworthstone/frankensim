"""Blind case free-aluminium-plate-1: the deck for `frankensim frequency-deck`, an independent solve of the same
elements, and the predictions with their intervals by the rule in ASSUMPTIONS.md.

    python3 case.py ladder OUT.json                    independent solves on a mesh ladder, nu = 0.30, and nu = 0.34
    python3 case.py deck NX NY NZ PATH                 write the deck (refuses to overwrite)
    python3 case.py predict LADDER.json ANSWER.txt OUT the predictions table (CSV), from frequency-deck's text answer

The plate is 0.350 x 0.400 x 0.002 m, E = 70 GPa, nu = 0.30, rho = 2700 kg/m3, free on every face (specification.md).
NX x NY bricks across it and NZ through it. The element code (20-node serendipity bricks, stiffness on 3 x 3 x 3 Gauss
points as Abaqus integrates C3D20, consistent mass) is examples/frequency-deck/plate_decks.py's, which the tests of
frequency-deck hold to that command's answers. Writes new files only.
"""
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

LIB = Path(os.environ.get("PLATE_DECKS_DIR") or Path(__file__).resolve().parents[4] / "examples" / "frequency-deck")
sys.path.insert(0, str(LIB))
import plate_decks  # noqa: E402

LX, LY, H = 0.350, 0.400, 0.002
E, NU, RHO = 70e9, 0.30, 2700.0
K = 26          # modes predicted: the first 26 elastic modes mainly normal to the plate
SOLVED = 34     # elastic modes solved, so that 26 remain if some in-plane ones fall among them
RHO_AIR = 1.3   # the source's air model
LADDER = [(14, 16, 1), (21, 24, 1), (28, 32, 1), (35, 40, 1), (42, 48, 1), (56, 64, 1), (28, 32, 2)]
PREDICT = (42, 48, 1)  # the mesh frequency-deck solves


def plate(nx, ny, nz):
    xs, ys, zs = np.linspace(0, LX, nx + 1), np.linspace(0, LY, ny + 1), np.linspace(0, H, nz + 1)
    return plate_decks.bricks(xs, ys, zs, lambda i, j, k: True)


def matrices(coords, elems, material):
    cache, rows, cols, kv, mv = {}, [], [], [], []
    for conn, h in elems:
        key = tuple(round(x, 12) for x in h)
        if key not in cache:
            cache[key] = plate_decks.element(h, material)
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
    return k, m


def signs(line):
    """Sign changes along a line of normal displacements, ignoring values near zero."""
    big = line[np.abs(line) > 1e-3 * np.abs(line).max()] if np.abs(line).max() > 0 else line[:0]
    return int(np.count_nonzero(np.diff(np.sign(big)) != 0))


def solve(nx, ny, nz, nu=NU):
    """Elastic modes of the free plate: frequency, share of kinetic energy normal to it, nodal-line counts."""
    coords, elems = plate(nx, ny, nz)
    t0 = time.time()
    k, m = matrices(coords, elems, (E, nu, RHO))
    # Six rigid motions at zero: shift below them and take six more than wanted.
    vals, vecs = sla.eigsh(k, k=SOLVED + 6, M=m, sigma=-(2 * np.pi) ** 2, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    f = np.sqrt(np.abs(vals)) / (2 * np.pi)
    rigid = int(np.count_nonzero(f < 1.0))
    if rigid != 6:
        sys.exit(f"{nx}x{ny}x{nz}: {rigid} modes below 1 Hz, not the 6 rigid motions")
    # The bottom face's corner nodes, as a grid, for nodal-line counts.
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    ix, iy = np.rint(x / LX * nx).astype(int), np.rint(y / LY * ny).astype(int)
    on_grid = (np.abs(z) < 1e-12) & (np.abs(ix * LX / nx - x) < 1e-12) & (np.abs(iy * LY / ny - y) < 1e-12)
    modes = []
    for q in range(6, len(f)):
        v = vecs[:, q]
        vz = np.zeros_like(v)
        vz[2::3] = v[2::3]
        share = float(vz @ (m @ vz) / (v @ (m @ v)))
        w = np.zeros((nx + 1, ny + 1))
        w[ix[on_grid], iy[on_grid]] = v[3 * np.flatnonzero(on_grid) + 2]
        along_x = int(np.median([signs(w[:, j]) for j in range(ny + 1)]))
        along_y = int(np.median([signs(w[i, :]) for i in range(nx + 1)]))
        modes.append({"hz": float(f[q]), "normal_share": share, "nodal_lines": [along_x, along_y]})
    return {"mesh": [nx, ny, nz], "nu": nu, "nodes": len(coords), "elements": len(elems),
            "mass_kg": float(m.sum() / 3), "seconds": round(time.time() - t0, 1), "modes": modes}


def normal(modes):
    """The first K modes mainly normal to the plate."""
    kept = [md for md in modes if md["normal_share"] > 0.5]
    if len(kept) < K:
        sys.exit(f"only {len(kept)} modes mainly normal to the plate among {len(modes)} solved")
    return kept[:K]


def ladder(out):
    runs = []
    for nx, ny, nz in LADDER:
        run = solve(nx, ny, nz)
        runs.append(run)
        f = [md["hz"] for md in normal(run["modes"])]
        print(f"{nx}x{ny}x{nz}: {run['nodes']} nodes, {run['seconds']} s, in-plane among the first "
              f"{len(run['modes'])}: {sum(md['normal_share'] <= 0.5 for md in run['modes'])}; modes 1, 13, 26: "
              f"{f[0]:.4f} {f[12]:.4f} {f[25]:.4f} Hz", flush=True)
    runs.append(solve(*PREDICT, nu=0.34))
    print(f"{PREDICT} at nu = 0.34 done", flush=True)
    with open(out, "x") as fh:
        json.dump(runs, fh, indent=1)


def deck(nx, ny, nz, path):
    coords, elems = plate(nx, ny, nz)
    header = [
        "Blind case free-aluminium-plate-1 (data/vv-corpus/blind/free-aluminium-plate-1): a flat aluminium plate,",
        "0.350 x 0.400 x 0.002 m, E = 70 GPa, nu = 0.30, rho = 2700 kg/m3, free on every face (specification.md).",
        "No *BOUNDARY: six rigid motions remain, so *FREQUENCY asks for the modes above 1 Hz, numbered from 7.",
        "Units: m, Pa, kg/m3, s; frequencies in Hz.",
        f"{len(elems)} C3D20 bricks: {nx} along the 0.350 m side, {ny} along the 0.400 m side, {nz} through it.",
        "Written by case.py in that folder.",
    ]
    plate_decks.write_deck(path, header, "free aluminium plate, blind case 1 of frequency-deck", coords, elems,
                           (E, NU, RHO), "ALUMINIUM", [], "", f"{SOLVED}, 1.")
    print(f"{path}: {len(elems)} elements, {len(coords)} nodes")


def extrapolate(fs, hs):
    """Richardson over the three meshes hs (sizes h, h/2, h/4 in any unit): the limit and the observed order."""
    (a, b, c), (h1, h2, h3) = fs, hs
    if (a - b) * (b - c) <= 0:
        return c, None  # not monotone: no extrapolation, the finest stands
    p = np.log((a - b) / (b - c)) / np.log(h1 / h2)
    return c - (b - c) / ((h2 / h3) ** p - 1), float(p)


def predict(ladder_path, deck_path, out):
    runs = json.load(open(ladder_path))
    by = {(tuple(r["mesh"]), r["nu"]): normal(r["modes"]) for r in runs}
    # frequency-deck's text answer: "  mode N: F (between LOW and HIGH); ...", F in Hz to 7 figures.
    found = re.findall(r"^  mode (\d+): ([0-9.e+-]+) \(between", open(deck_path).read(), re.M)
    elastic = [float(f) for n, f in found if int(n) > 6]
    if len(elastic) != SOLVED:
        sys.exit(f"{deck_path}: {len(elastic)} elastic modes in the answer, not {SOLVED}")
    base = by[(PREDICT, NU)]
    # frequency-deck finds all modes; keep those the independent solve calls mainly normal, matched by frequency.
    solver = []
    for md in base:
        near = min(elastic, key=lambda f: abs(f - md["hz"]))
        if abs(near - md["hz"]) > 2e-6 * md["hz"]:
            sys.exit(f"frequency-deck has no mode at {md['hz']:.6f} Hz (nearest {near:.6f}): not the same model")
        solver.append(near)
    nu34 = by[(PREDICT, 0.34)]
    ladder_fs = [by[((n, m, 1), NU)] for n, m in ((14, 16), (28, 32), (56, 64))]
    d = E * H ** 3 / (12 * (1 - NU ** 2))
    rows = []
    for q in range(K):
        f = solver[q]
        limit, order = extrapolate([lf[q]["hz"] for lf in ladder_fs], (4.0, 2.0, 1.0))
        mesh = max(0.0, 2 * (base[q]["hz"] - limit) / f)
        dnu = (nu34[q]["hz"] - base[q]["hz"]) / f
        k = (((2 * np.pi * f) ** 2) * RHO * H / d) ** 0.25
        air = RHO_AIR / (k * RHO * H)
        low = [0.05, 0.0144, 0.0194, max(0.0, -dnu), mesh, air, 0.002, 0.002]
        high = [0.05, 0.0141, 0.0075, max(0.0, dnu), 0.0, 0.0, 0.002, 0.002]
        lo = f * (1 - np.sqrt(sum(x * x for x in low))) - 0.125
        hi = f * (1 + np.sqrt(sum(x * x for x in high))) + 0.125
        rows.append({"mode": q + 1, "nodal_lines": "{}/{}".format(*base[q]["nodal_lines"]),
                     "predicted_hz": f"{f:.3f}", "low_hz": f"{lo:.3f}", "high_hz": f"{hi:.3f}",
                     "mesh_pct": f"{100 * mesh:.3f}", "nu_pct": f"{100 * dnu:+.3f}", "air_pct": f"{100 * air:.3f}",
                     "mesh_order": "" if order is None else f"{order:.2f}"})
    with open(out, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "ladder":
        ladder(args[0])
    elif cmd == "deck":
        deck(*(int(a) for a in args[:3]), args[3])
    elif cmd == "predict":
        predict(*args[:3])
    else:
        sys.exit(f"unknown command {cmd}: ladder, deck or predict")
