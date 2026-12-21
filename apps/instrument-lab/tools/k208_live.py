"""Reduce the dry, ribbed K.208 board to bridge ports for fs-pluck-live.

Only construction data enters here. No performance, impulse response or
recording is required. Regenerate after changing the construction.
"""
from pathlib import Path
import argparse
import json

import numpy as np

from baffled_radiation import BaffledSurface
from elastic_alloy import pinned_frequencies
from elastic_attachment import offset_ports
from modal_response import RelaxingModes, lumped_modes

LOW = 128


def chamber(surface):
    # Same centre and stereo offsets as the outgoing images in description.rs.
    x = 2.60*np.sqrt((1-.35**2)/2)
    return [surface.harmonic_receiver([.29+x-d, .55+x+d, .91])
            for d in np.array([-.105, .105])/np.sqrt(2)]


def stops(root):
    """Upper beam of the mechanical action, in the same frame as the bridge."""
    layout = json.loads((root / "layout.json").read_bytes())
    p, wires = layout["card"], layout["wires"]
    mechanism = next(line for line in (root / "assembly.txt").read_text().splitlines()
                     if line.startswith("mechanism "))
    rho, young, loss = map(float, mechanism.split()[1:4])
    width, height = .028, .024
    x = np.array([w["x"] for w in wires])
    y = np.array([w["pluck"] for w in wires])
    length = x[-1] + 3*p["pitch_m"]
    line_mass = rho*width*height
    om = pinned_frequencies(length, 0, young*width*height**3/12, line_mass, 127)
    om = om[om <= 2*np.pi*p["band"]]
    k = np.pi*np.arange(1, len(om)+1)/length
    shapes = np.sqrt(2/(length*line_mass))*np.sin(np.outer(x, k))
    area = width*np.diff(np.r_[0, (x[:-1]+x[1:])/2, length])
    c, air = p["sound_speed"], p["air_density"]
    drag = loss*om + np.minimum(1, (om/(c*k))**2)*air*c/(rho*height)
    surface = np.column_stack((x, y, 0*x, area, shapes))
    beam = BaffledSurface(surface, air, c, layout["rate"], centre=[0., 0., 0.])
    rows = [om, drag]
    for receiver in chamber(beam):
        mic = receiver(om[:, None], diagonal=True)
        rows.extend([mic.real, mic.imag])
    return np.column_stack((*rows, shapes.T)).astype("<f4").ravel()


def ports(root, mobile=False):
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
    if mobile:
        receivers = chamber(board)
    else:
        receivers = [board.harmonic_receiver([x, .32, .46]) for x in (.42, .60)]
    modes = RelaxingModes(eigen, p["eta"]*np.sqrt(eigen), *board.cell_load(h))
    # In the mobile assembly the resolved support motion acts back on
    # every active span. Its impedance must not enter the diagonal load
    # a second time. Keep the same high-frequency radiation reduction.
    unresolved = points
    if mobile:
        unresolved = points.copy()
        unresolved[:, :, :LOW] = 0
    mobility, pressure = modes.driving_points(omega, unresolved, j.astype(int), receivers,
                                               retained=LOW)
    # Each axis has one complex mobility and two complex pressures.
    result = np.concatenate((mobility[..., None], pressure), axis=2).astype("<c8").view("<f4")
    om, loss, inertia = modes.low_modes(LOW)
    if mobile:
        # Mass-normalise observations and both directions of each port.
        inertia = np.sqrt(inertia)
        points[:, :, :LOW] /= inertia
    body = [om, loss]
    for receiver in receivers:
        mic = receiver(om[:, None], diagonal=True)/inertia
        body.extend([mic.real, mic.imag])
    values = np.concatenate([np.stack(body, axis=1).ravel(),
                             np.asarray(points)[:, :, :LOW].transpose(0, 2, 1).ravel(), result.ravel()])
    assert np.isfinite(values).all()
    return values.astype("<f4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('boards', type=Path, nargs=3, help='spruce, cedar, gold')
    parser.add_argument('target', type=Path)
    parser.add_argument('--mobile', action='store_true', help='resolve two-way motion at the low modes')
    args = parser.parse_args()
    with args.target.open("xb") as out:
        for board in args.boards:
            data = ports(board, args.mobile)
            print(board.name, data.shape, flush=True)
            if args.mobile:
                rail = stops(board)
                np.array([len(data), len(rail)], "<u4").tofile(out)
                data = np.concatenate((data, rail))
            data.tofile(out)
