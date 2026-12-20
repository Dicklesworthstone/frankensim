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
        data -= data[:1000].mean(axis=0)
        start, end = np.flatnonzero(abs(data[:, 0]) > .12)[[0, -1]]
        data[:start-5, 0] = data[end+1:, 0] = 0
        rows.append(data[start-10000:start+55536].T)
    if digest.hexdigest() != IMPACTS:
        raise ValueError("Expected the ten original Day 1 wood bridge measurements, 100 kHz")
    return np.stack(rows)


def accelerance(hits):
    # H1 cross-spectrum estimator. One-second FFTs give the same integer Hz
    # grid before and after decimation. Preserve phase and discrete DC gain.
    force, accel = np.fft.rfft(hits, n=100_000).transpose(1, 0, 2)
    cross = (force.conj() * accel).sum(axis=0)
    power = (abs(force)**2).sum(axis=0)
    coherence = abs(cross)**2 / (power * (abs(accel)**2).sum(axis=0))
    if np.median(coherence[100:5001]) < .95:
        raise ValueError("Inconsistent impact responses")
    f = np.arange(RATE//2 + 1)
    # Reject sensor drift and the hammer's weakly excited high band.
    # 100..5000 Hz is the material card's stated range.
    band = np.sin(np.pi/2 * np.minimum(f / 100, 1))**2
    band *= np.cos(np.pi/2 * np.clip((f-5000)/1000, 0, 1))**2
    kernel = np.fft.irfft(band * cross[f] / power[f])
    # Retain the band-limited pulse either side of impact. The common 5 ms
    # analysis delay is removed after convolution. Taper the late noise floor.
    lead = RATE // 200
    kernel = np.roll(kernel, lead)[:RATE//2]
    kernel[:lead] *= np.hanning(2*lead)[:lead]
    tail = RATE//20
    kernel[-tail:] *= np.hanning(2*tail)[tail:]
    taper = np.hanning(len(kernel))
    kernel -= kernel.sum() * taper / taper.sum()
    return kernel, lead


def rocking(spread, angle, rings=32):
    """Baffled Rayleigh integral, Pa per m/s². Two tangent discs, opposite signs.

    Equal-area polar quadrature and linear fractional delays at a 1 m receiver.
    Only the antisymmetric contribution is added to the compact pressure.
    """
    r = spread/2
    radii = r * np.sqrt((np.arange(rings) + .5) / rings)
    phi = 2*np.pi * np.arange(4*rings)/(4*rings)
    x = r + np.outer(radii, np.cos(phi))
    y = np.outer(radii, np.sin(phi))
    kernel = np.zeros(int(np.ceil(RATE*(1+spread)/C)) + 1)
    for side in (1, -1):
        distance = np.sqrt((side*x - np.sin(angle))**2 + y*y + np.cos(angle)**2)
        delay = distance * RATE / C
        lower = delay.astype(int)
        weight = side * RHO * (np.pi*r*r / x.size) / (2*np.pi*distance)
        for offset in (0, 1):
            k = lower + offset
            np.add.at(kernel, k, weight * (1 - abs(delay-k)))
    return kernel


def observe(take, hits):
    offset = 8 + struct.unpack_from("<I", take, 4)[0]
    # Four signed link forces on strings -> resultant on bridge, newtons.
    links = np.ndarray(((len(take)-offset)//32, 4), "<f4", take, offset+16, (32, 4))
    force = -links.sum(axis=1, dtype=np.float64)
    response, lead = accelerance(hits)
    field = rocking(spacing(), np.pi/4)
    # Linear convolution. Zero pad past the entire tail to avoid circular wrap.
    n = 1 << (len(force) + len(response) + len(field) - 3).bit_length()
    spectrum = np.fft.rfft(force, n) * np.fft.rfft(response, n) * np.fft.rfft(field, n)
    pressure = np.fft.irfft(spectrum)[lead:lead+len(force)]
    if not np.isfinite(pressure).all():
        raise ValueError("Invalid receiver output")
    return pressure.astype("<f4")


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
