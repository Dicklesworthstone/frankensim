"""Prepare the playable piano's board from the recital's.

The input is the recital's board (FSLPBRD3, 512 coordinates to 11.6 kHz with
its damping matrix) and the tables steinway_room.py solved for it, one per
seat. The keyboard has time for 76 coordinates. The board's own modes stay up
to 400 Hz. Slower computers get 48, its own up to 200 Hz (--rank 48
--exact-hz 200). Above, dense_support.condense keeps each key's mean conductance and
the mean pressure at the seats, band by band. It never reads a performance.

The output admits only vertical string forces. Feed it to steinway_room.py
--live-board for its hall table and to build-steinway.mjs through
FSIM_LIVE_PIANO_BOARD and FSIM_LIVE_PIANO_LIGHT_BOARD.
"""
import argparse
from math import tau
from pathlib import Path
from struct import Struct

import numpy as np
from scipy.fft import rfft

from dense_support import condense

HEADER = Struct("<8s5I2dI")
HZ, SPAN = 48000, 1 << 17       # the tables' clock; a transform longer than any of them
PER_OCTAVE = 6.


def surface_dtype(rank):
    return np.dtype([("point", "<3f8"), ("shape", f"<{rank}f4")])


def seats(tables, modes):
    """Transfer of every microphone per unit modal acceleration, 24 steps an octave."""
    bins = np.round(50*2**(np.arange(184)/24)*SPAN/HZ).astype(int)
    hear = []
    for path in tables:
        with np.load(path) as hall:
            for name in hall.files:
                table = hall[name]
                if len(table) > SPAN or table.shape[1] < modes:
                    raise ValueError("expected this board's hall table at 48 kHz")
                hear.append(np.hstack([rfft(table[:, i:min(i+32, modes)], SPAN, axis=0)[bins]
                                       for i in range(0, modes, 32)]))
    return bins*HZ/SPAN, np.array(hear, dtype=complex)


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


def prepare(source, dest, tables, cell_m=.010, rank=76, exact_hz=400.):
    with source.open("rb") as src:
        magic, n, k, count, _, dense, mass, area, size = HEADER.unpack(src.read(HEADER.size))
        if magic != b"FSLPBRD3" or k != 88 or not rank < n <= 1024 or not dense or not 0 < count <= 120000:
            raise ValueError("expected the recital's board with its damping matrix")
        about = src.read(size)
        freq, _, volume = np.fromfile(src, "<f8", 3*n).reshape(n, 3).T
        load = np.fromfile(src, "<f8", k*n).reshape(k, n)
        drag = np.fromfile(src, "<f8", n*n).reshape(n, n)
        surface = np.fromfile(src, surface_dtype(n), count)     # the axial and lateral rows behind it are not used
        if len(surface) != count:
            raise ValueError("wrong surface record size")
    at, hear = seats(tables, n)
    f, basis, rows, c, gain = condense(freq, load, drag, hear, at, rank=rank, exact_hz=exact_hz,
                                       per_octave=PER_OCTAVE)
    if np.any(np.diff(f) < 0):
        raise ValueError("coordinates out of order")
    u = basis*gain
    samples = apertures(surface, u, cell_m)
    low = int(np.count_nonzero(freq < exact_hz))
    about += (f"; {len(f)} coordinates for the keyboard: the board's own to {exact_hz:g} Hz, then "
              f"{PER_OCTAVE:g} bands an octave to {freq[-1]:.0f} Hz with its mean conductance at every key "
              f"and mean pressure at {len(hear)} microphones; quadrature cells {cell_m} m").encode()
    with dest.open("xb") as file:
        file.write(HEADER.pack(b"FSLPBRD1", len(f), k, len(samples), low, 1, mass, area, len(about)))
        file.write(about)
        np.column_stack([f, c.diagonal()/(2*tau*f), volume @ u]).astype("<f8").tofile(file)
        rows.astype("<f8").tofile(file)
        c.astype("<f8").tofile(file)
        samples.tofile(file)
    print(len(f), "coordinates to", f[-1], "Hz,", len(samples), "surface points")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--hall", type=Path, nargs="+", required=True, help="tables from steinway_room.py, one per seat")
    cli.add_argument("--full-surface", action="store_true")
    cli.add_argument("--rank", type=int, default=76)
    cli.add_argument("--exact-hz", type=float, default=400.)
    args = cli.parse_args()
    prepare(args.source, args.output, args.hall, 0 if args.full_surface else .010, args.rank, args.exact_hz)
