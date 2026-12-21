"""Reduce the dry, ribbed K.208 board to bridge ports for fs-pluck-live.

Only construction data enters here. No performance, impulse response or
recording is required. Regenerate after changing the construction.
"""
from pathlib import Path
import json
import sys

import numpy as np

from baffled_radiation import BaffledSurface
from elastic_alloy import pinned_frequencies
from elastic_attachment import offset_ports
from modal_response import RelaxingModes, lumped_modes

LOW = 128


def ports(root):
    layout = json.loads((root / "layout.json").read_bytes())
    p, wires = layout["card"], layout["wires"]
    grid = np.loadtxt(root / "nodes.tsv", dtype=int)
    h = p["mesh"]
    d = np.fromfile(root / "dry.f64", "<f8").reshape(-1, len(grid))
    if len(wires) != 112:
        raise ValueError("Expected the two full registers of the live description")
    eigen, shapes, _ = lumped_modes(d[0], d[1:])
    contacts = [(w["x"], w["length"], (-1 if j % 2 else 1)*p["bridge_height_m"])
                for j, w in enumerate(wires)]
    points = offset_ports(grid, h, shapes, contacts)
    # The host consumes one record for each resolved wire mode in order.
    partials = []
    for j, w in enumerate(wires):
        frequencies = pinned_frequencies(w["length"], w["tension"], w["ei"], w["mu"], 80)
        partials.extend((j, om) for om in frequencies if om < 2*np.pi*p["band"])
    j, omega = np.asarray(partials).T
    surface = np.column_stack((grid*h, np.zeros(len(grid)), np.full(len(grid), h*h), shapes))
    board = BaffledSurface(surface, p["air_density"], p["sound_speed"], layout["rate"],
                           centre=[.51, .32, 0.])
    receivers = [board.harmonic_receiver([x, .32, .46]) for x in (.42, .60)]
    modes = RelaxingModes(eigen, p["eta"]*np.sqrt(eigen), *board.cell_load(h))
    mobility, pressure = modes.driving_points(omega, points, j.astype(int), receivers,
                                               retained=LOW)
    # Each axis has one complex mobility and two complex pressures.
    result = np.concatenate((mobility[..., None], pressure), axis=2).astype("<c8").view("<f4")
    om, loss, inertia = modes.low_modes(LOW)
    body = [om, loss]
    for receiver in receivers:
        mic = receiver(om[:, None], diagonal=True)/inertia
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
