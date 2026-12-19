"""Reduce the dry, ribbed K.208 board to bridge ports for fs-pluck-live.

Only construction data enters here. No performance, impulse response or
recording is required. Regenerate after changing the construction.
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import eigh

LOW = 128


def ports(root):
    layout = json.loads((root / "layout.json").read_bytes())
    p, wires = layout["card"], layout["wires"]
    grid = np.loadtxt(root / "nodes.tsv", dtype=int)
    h = p["mesh"]
    d = np.fromfile(root / "dry.f64", "<f8").reshape(-1, len(grid))
    mass = d[0]
    assert len(wires) == 112 and np.all(mass > 0) and np.allclose(d[1:], d[1:].T)
    root_m = np.sqrt(mass)
    eigen, shapes = eigh(d[1:] / root_m[:, None] / root_m[None, :])
    assert eigen[0] > 0
    shapes /= root_m[:, None]
    cells = {tuple(x): i for i, x in enumerate(grid)}
    # Same four-node force and moment as Foot in tools/plucked_bank.rs.
    points, partials = [], []
    for j, w in enumerate(wires):
        x, y = w["x"] / h, w["length"] / h
        a, b = x % 1, y % 1
        arm = (-1 if j % 2 else 1) * p["bridge_height_m"] / h
        nodes = [cells[int(x) + i, int(y) + k] for k in (0, 1) for i in (0, 1)]
        points.append(np.kron([1-b, b], [[1-a, a], [-arm, arm]]) @ shapes[nodes])
        k = np.arange(1, 81) * np.pi / w["length"]
        omega = k * np.sqrt((w["tension"] + w["ei"] * k**2) / w["mu"])
        partials.extend((j, om) for om in omega if om < 2*np.pi*p["band"])
    j, omega = np.asarray(partials).T
    foot = np.asarray(points)[j.astype(int)]
    # Positive modal resistance of the plate material and the same relaxing
    # air impedance as the time-domain sheet, projected onto its diagonal.
    rho, c = p["air_density"], p["sound_speed"]
    loss = p["eta"] * np.sqrt(eigen)
    drag = rho*c*h*h * (shapes**2).sum(axis=0)
    rate = np.sqrt(2*np.pi)*c/h
    ports = []
    for first in range(0, len(omega), 96):
        w = omega[first:first+96, None]
        f = foot[first:first+96]
        z = eigen - w*w + 1j*w*(loss + drag*(1j*w)/(rate+1j*w))
        # Re(Y) gives the loss into each port. Observe the radiating
        # acceleration by Rayleigh quadrature at two close microphones.
        admittance = np.sum(f*f * (1j*w/z)[:, None, :], axis=2)
        channels = [admittance.real, admittance.imag]
        for x in (.42, .60):
            r = np.sqrt(np.sum((grid*h - [x, .32])**2, axis=1) + .46**2)
            projection = (np.exp(-1j*w*r/c) / r) @ shapes
            response = -rho*h*h/(2*np.pi)*w*w*projection/z
            response[:, :LOW] = 0  # The live board advances these modes every sample.
            pressure = np.sum(f * response[:, None, :], axis=2)
            channels.extend([pressure.real, pressure.imag])
        ports.append(np.stack(channels, axis=2))
    result = np.concatenate(ports).astype("<f4")
    assert np.isfinite(result).all() and np.all(result[:, :, 0] >= 0)
    # The reactive part of the relaxing air load is an added surface mass.
    m = 1 + drag[:LOW]*rate/(rate**2+eigen[:LOW])
    om = np.sqrt(eigen[:LOW]/m)
    resistance = loss[:LOW] + drag[:LOW]*om**2/(rate**2+om**2)
    body = [om, resistance/m]
    for x in (.42, .60):
        r = np.sqrt(np.sum((grid*h - [x, .32])**2, axis=1) + .46**2)
        integrals = (np.exp(-1j*om[:,None]*r/c)/r * shapes[:, :LOW].T).sum(axis=1)
        mic = rho*h*h/(2*np.pi)*integrals/m
        body.extend([mic.real, mic.imag])
    values = np.concatenate([np.stack(body, axis=1).ravel(),
                             np.asarray(points)[:, :, :LOW].transpose(0, 2, 1).ravel(), result.ravel()])
    assert np.isfinite(values).all()
    return values.astype("<f4")


if __name__ == "__main__":
    spruce, cedar, gold, target = map(Path, sys.argv[1:])
    with target.open("xb") as out:
        for board in (spruce, cedar, gold):
            data = ports(board)
            print(board.name, data.shape, flush=True)
            data.tofile(out)
