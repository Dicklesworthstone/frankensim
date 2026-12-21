"""Offline measurement reduction for the open D3 experiment. Never reads a played note.

Usage: python3 -B cello_receiver.py DAY1_WOOD_100kSR OUTPUT
Inputs, model limits and attribution in cello-castelbarco-1697-shell/README.md.
This development calculation needs NumPy. No Python runs at playback.
"""
import argparse
import hashlib
import io
from pathlib import Path
import struct

import numpy as np
from enclosed_fluid import AIR
import impact_response
from baffled_radiation import BaffledSurface
from radiating_surface import disk_rings

LAB = Path(__file__).resolve().parents[1]
SHELL = LAB.parents[1] / "data/instruments/geometry/cello-castelbarco-1697-shell"
RATE = 48_000
# Gas state from the native render, 293.15 K at 101325 Pa.
RHO, C = AIR.density, AIR.speed
IMPACTS = "20b53a08adc2063e0f78ce06331d9782c7f2eb7145154e346ace296a0bc055ac"


def spacing():
    rows = iter((SHELL / "shell-assembly-h12.5-outline-r24-bem.tsv").read_text().splitlines())
    bridge = next(row for row in rows if row.startswith("component\tbridge\t"))
    # The orthotropic grain region precedes node zero. Tie indices address
    # only nodes, and the number of region rows can vary across components.
    x = []
    while len(x) < int(bridge.split()[5]):
        row = next(rows).split()
        if row[0] == "node":
            x.append(float(row[1]))
        elif row[0] != "region":
            raise ValueError("Incomplete bridge nodes")
    feet = []
    for row in rows:
        if row.startswith("tie\t") and row.split()[2] == "bridge":
            next(rows)
            nodes = next(rows).split()[1:]
            feet.append(np.mean([x[int(i)] for i in nodes]))
    left, right = sorted(feet)
    return right - left


def impacts(directory, channel=3):
    # Pàmies-Vilà & Mayer (2026), Zenodo 20797149, CC BY 4.0.
    # Same baseline, contact threshold and onset window as read_sync_timedomain.m.
    digest = hashlib.sha256()
    rows = []
    for path in sorted(directory.glob("*_01_Wood_Orig_23_6g_*.txt")):
        raw = path.read_bytes()
        digest.update(raw)
        data = np.loadtxt(io.BytesIO(raw.replace(b",", b".")), skiprows=9, usecols=(0, channel))
        rows.append(impact_response.impact_window(data, baseline=1000, threshold=.12,
                                                  guard=5, before=10000, length=65536))
    if digest.hexdigest() != IMPACTS:
        raise ValueError("Expected the ten original Day 1 wood bridge measurements, 100 kHz")
    return np.stack(rows)


def accelerance(hits):
    """Day 1 sensor band and window in the measurement card."""
    return impact_response.accelerance(
        hits, 100_000, RATE, band_hz=(100, 5000), stop_hz=6000, min_coherence=.95,
        lead=RATE//200, tail=RATE//20, length=RATE//2)


def rocking(spread, angle, rings=32):
    """Baffled Rayleigh integral, Pa per m/s². Two tangent discs, opposite signs.

    Equal-area polar quadrature and linear fractional delays at a 1 m receiver.
    Only the antisymmetric contribution is added to the compact pressure.
    """
    r = spread/2
    xyz, shares = disk_rings([r, 0, 0], r, (np.arange(rings)+.5)/rings,
                             np.full(rings, 1/rings), 4*rings)
    receiver = [np.sin(angle), 0., np.cos(angle)]
    kernel = np.zeros((int(np.ceil(RATE*(1+spread)/C))+1, 1))
    for side in (1, -1):
        surface = np.column_stack((xyz*[side, 1, 1], np.pi*r*r*shares, np.full(len(xyz), side)))
        disc = BaffledSurface(surface, RHO, C, RATE, centre=[side*r, 0., 0.])
        disc.add_acceleration(receiver, kernel)
    return kernel[:, 0]


def reaction(take):
    offset = 8 + struct.unpack_from("<I", take, 4)[0]
    # Four signed link forces on strings -> resultant on bridge, newtons.
    links = np.ndarray(((len(take)-offset)//32, 4), "<f4", take, offset+16, (32, 4))
    return -links.sum(axis=1, dtype=np.float64)


def observe(take, hits):
    response, lead = accelerance(hits)
    field = rocking(spacing(), np.pi/4)
    return impact_response.observe(reaction(take), response, lead, field).astype("<f4")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("impacts", type=Path)
    args.add_argument("output", type=Path)
    opts = args.parse_args()
    take = (LAB / "src/cello-stroke.bin").read_bytes()
    delta = observe(take, impacts(opts.impacts))
    with opts.output.open("xb") as out:
        out.write(hashlib.sha256(take).digest())
        out.write(struct.pack("<I", round(RATE/C)))
        out.write(delta.tobytes())
