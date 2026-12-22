"""Prepare the concert keyboard board from the uncondensed normal FE modes.

The input is the FSLPBRD1 surface, bridge rows, mass-normalized frequencies
and material + radiation damping (507 modes to 5350 Hz for this edition).
This is a cold Ritz projection. It never reads a performance or pressure.
Like the impulse-POD board it admits only transverse loads. Feed the output
to build-steinway.mjs through FSIM_LIVE_PIANO_BOARD.
"""
import argparse
from math import pi, tau
from pathlib import Path
from struct import Struct

import numpy as np
from scipy.linalg import eigh

HEADER = Struct("<8s5I2dI")
SCALE = Path(__file__).resolve().parents[1] / "engine-piano/data/model-d-concert.csv"


def basis(freq, load, drag, scale, rank=48, keep=14, steps=5):
    """Orthonormal velocity snapshots in narrow frequency intervals.

    Each port is probed at its first 48 stiff-string partials, including
    a 0.7% neighbourhood for loaded tuning. Distribute force work over
    harmonic number, with a fractional frequency weight between velocity
    (0) and acceleration (2). Rank, low prefix and weighting are reduction
    choices. They are not parameters of the simulated wood.
    """
    if not 1 <= keep < rank <= min(128, len(freq)) or steps < 1:
        raise ValueError("invalid reduction dimensions")
    length, mu, force, ei = scale[:, 2:6].T
    harmonic, port, spread = np.meshgrid(
        np.arange(1, 49), np.arange(len(load)), [.993, 1., 1.007], indexing="ij")
    n = harmonic.swapaxes(1, 2)
    partial = n/(2*length)*np.sqrt((force+ei*(pi*n/length)**2)/mu)
    hz = partial.swapaxes(1, 2)*spread
    ok = hz < 5400
    s = 1j*tau*hz[ok, None]
    velocity = load[port[ok]] / (s + (tau*freq)**2/s + drag)
    sample = velocity*np.sqrt(((hz[ok]/1000)**.8/harmonic[ok])[:, None])
    x = np.vstack([sample.real, sample.imag])
    bands = int(np.ceil(steps*np.log2(freq[-1]/freq[keep])))
    edges = np.geomspace(freq[keep], freq[-1], bands+1)
    groups = []
    for ids in np.split(np.arange(keep, len(freq)), np.searchsorted(freq[keep:], edges[1:-1])):
        if len(ids):
            y = x[:, ids]
            values, vectors = eigh(y.T @ y)
            groups.extend((energy, ids, v) for energy, v in zip(values[::-1], vectors.T[::-1]))
    u = np.zeros((len(freq), rank))
    u[:keep, :keep] = np.eye(keep)
    for i, (_, ids, b) in enumerate(sorted(groups, key=lambda g: -g[0])[:rank-keep], keep):
        u[ids, i] = b
    square, rotate = eigh((u.T*freq**2) @ u)
    u = u @ rotate
    u *= np.sign(u[np.argmax(abs(u), axis=0), np.arange(rank)])
    if np.max(abs(u.T @ u - np.eye(rank))) > 1.e-10:
        raise ValueError("nonorthogonal mass basis")
    return np.sqrt(square), u


def surface_dtype(rank):
    return np.dtype([("point", "<3f8"), ("shape", f"<{rank}f4")])


def apertures(surface, u, cell_m):
    """Preserve total area and each projected mode's volume velocity."""
    xy, a = surface["point"][:, :2], surface["point"][:, 2]
    shape = surface["shape"]
    if cell_m:
        _, bins = np.unique(np.floor(xy/cell_m).astype(int), axis=0, return_inverse=True)
        bins = bins.reshape(-1)
    else:
        bins = np.arange(len(a))
    weight = np.bincount(bins, a)
    out = np.zeros(len(weight), surface_dtype(u.shape[1]))
    out["point"][:, 2] = weight
    for j in range(2):
        out["point"][:, j] = np.bincount(bins, a*xy[:, j])/weight
    projected = np.zeros((len(weight), u.shape[1]))
    for i in range(0, len(shape), 2048):
        block = slice(i, i+2048)
        np.add.at(projected, bins[block], (shape[block] @ u) * a[block, None])
    out["shape"] = projected / weight[:, None]
    if not np.allclose(weight @ out["shape"], (a @ shape) @ u, rtol=2.e-6, atol=1.e-8):
        raise ValueError("volume velocity changed in surface grouping")
    return out


def prepare(source, dest, cell_m=.010):
    with source.open("rb") as src:
        magic, n, k, count, _, dense, mass, area, size = HEADER.unpack(src.read(HEADER.size))
        if magic != b"FSLPBRD1" or k != 88 or not 48 < n <= 512 or dense or not 0 < count <= 65536:
            raise ValueError("expected unreduced normal modes and diagonal damping")
        about = src.read(size)
        freq, ratio, volume = np.fromfile(src, "<f8", 3*n).reshape(n, 3).T
        load = np.fromfile(src, "<f8", k*n).reshape(k, n)
        surface = np.fromfile(src, surface_dtype(n), count)
        if len(surface) != count or src.read(1):
            raise ValueError("wrong surface record size")
    scale = np.loadtxt(SCALE, delimiter=",", skiprows=2)
    if not np.array_equal(scale[:, 0], np.arange(21, 109)):
        raise ValueError("expected the concert string scale in port order")
    drag = 2*tau*freq*ratio
    f, u = basis(freq, load, drag, scale)
    c = (u.T*drag) @ u
    samples = apertures(surface, u, cell_m)
    about += (f"; normal Ritz, 14 exact, 5 bands/octave, unit forces at concert partials "
              f"+/-0.7%, weight exponent 0.8, quadrature cells {cell_m} m").encode()
    with dest.open("xb") as file:
        file.write(HEADER.pack(magic, len(f), k, len(samples), 14, 1, mass, area, len(about)))
        file.write(about)
        np.column_stack([f, c.diagonal()/(2*tau*f), volume @ u]).astype("<f8").tofile(file)
        (load @ u).astype("<f8").tofile(file)
        ((c+c.T)*.5).astype("<f8").tofile(file)
        samples.tofile(file)
    print(len(f), "coordinates to", f[-1], "Hz,", len(samples), "surface points")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--full-surface", action="store_true")
    args = cli.parse_args()
    prepare(args.source, args.output, 0 if args.full_surface else .010)
