"""Portable development route to solve_tied_shell's FSHELL01 basis.

Use the same facets, joints and coupled reduction where Pardiso is
unavailable. A deterministic start and overlapping spectral coverage
give small residuals, without an inertia proof of completeness.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"crates/fs-couple/examples/shell_body_modes"))
import solve_tied_shell as shell


def window(k, m, low, high, count):
    shift = (2*np.pi)**2*(low**2+high**2)/2
    factor = splu((k-shift*m).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001,
                  options={"SymmetricMode": True})
    op = LinearOperator(k.shape, matvec=factor.solve, dtype=np.float64)
    while count < 175 and 2*count+6 <= k.shape[0]:
        initial = np.random.default_rng(31).standard_normal(k.shape[0])
        w, u = eigsh(k, count, M=m, OPinv=op, sigma=shift, tol=4e-11,
                     ncv=2*count+6, v0=initial)
        f = np.sqrt(w.clip(min=0))/(2*np.pi)
        if f.min() < low and f.max() > high:
            break
        count += 27
    else:
        raise ValueError("Use narrower spectral windows")
    inside = (f >= low) & (f < high)
    v = u[:, inside].copy()
    ku = k@v
    err = np.linalg.norm(ku-(m@v)*w[inside], axis=0)/np.linalg.norm(ku, axis=0)
    print(low, high, len(err), "modes, max residual", err.max(initial=0.), flush=True)
    if not (err < 1e-5).all():
        raise ValueError("Unconverged eigenpair")
    return f[inside], v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--card", action="append", required=True, metavar="NAME=PACK")
    ap.add_argument("--gas", type=float, nargs=2, required=True)
    ap.add_argument("--edges", type=float, nargs="+", required=True)
    args = ap.parse_args()
    edges = args.edges
    if not len(edges) >= 2 or edges[0] <= 0 or not np.all(np.diff(edges) > 0):
        raise ValueError("Supply increasing positive window edges in Hz")
    args.work.mkdir()
    panels, ties, _, _ = shell.read(args.table)
    cards = {s: shell.card(p) for s,p in (a.split("=") for a in args.card)}
    k, loss, m, t, offsets = shell.assemble(panels, ties, cards)
    for name, matrix in zip("LMT", (loss, m, t), strict=True):
        sparse.save_npz(args.work/f"{name}.npz", matrix, compressed=False)
    np.save(args.work/"offsets.npy", offsets)
    count, total = 42, 0
    for i, (low, high) in enumerate(zip(edges, edges[1:])):
        f, v = window(k, m, low, high, count)
        total += len(f)
        if v.shape[0]*total > 95_000_000:
            raise ValueError("Reduce the band before assembling the dense basis")
        np.savez(args.work/f"window-{i:05}.npz", f=f, v=v, edge=[low, high])
        count = len(f)+14
    shell.join(args.table, args.work, args.out, args.gas)


if __name__ == "__main__":
    main()
