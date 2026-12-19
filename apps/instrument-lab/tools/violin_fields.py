"""Export Chaconne observations from the take's eight force and velocity pairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.spatial import ConvexHull

from violin import (BRIDGE, NUT, MESH, RATE, ROOM, SOURCE, SEATS, FULL_SCALE,
                    assembly, bow, digest, instrument, listen, shell)
from violin_player import SCORE, perform

FRAME = RATE//100
MODES = 12


def surfaces(flux):
    """Combine signed patch fluxes on duplicated plate seams before division."""
    nodes = np.vstack([np.column_stack((n[:, :3], shell.patches(n, t)))
                       for name, n, t, outside in shell.geometry(MESH.table.read_bytes())
                       if outside and name.startswith(("top-", "back-"))])
    _, index = np.unique(nodes[:, :3], axis=0, return_inverse=True)
    index = index.ravel()
    combined = np.zeros((index.max()+1, 3+MODES))
    np.add.at(combined, index, np.column_stack((nodes[:, 3:], flux[:len(nodes), :MODES])))
    area = np.linalg.norm(combined[:, :3], axis=1)
    if not np.all(area > 0):
        raise ValueError("zero area plate")
    return (combined[:, 3:]/area[:, None])[index]


def volume_motion(flux, neck):
    """Signed volume flow per unit modal speed on each radiating surface."""
    start, top = 0, []
    fields = {k: np.zeros(MODES) for k in ("top", "back", "rib")}
    for name, nodes, tri, outside in shell.geometry(MESH.table.read_bytes()):
        if not outside:
            continue
        if name.startswith("top-"):
            top.append((nodes, tri))
        fields[name.split("-")[0]] += flux[start:start+len(nodes), :MODES].sum(axis=0)
        start += len(nodes)
    holes = []
    for points, weights in shell.apertures(top, mesh=MESH):
        centre = np.average(points, axis=0, weights=weights)
        area = flux[start:start+len(points), :MODES].sum(axis=0)
        holes.append(dict(point=centre.tolist(), flow=area.tolist()))
        start += len(points)
    if start != len(flux) or len(holes) != 2:
        raise ValueError("exterior order mismatch")
    np.testing.assert_allclose(np.sum([p["flow"] for p in holes], axis=0),
                               neck[:MODES], atol=1e-12)
    np.testing.assert_allclose(sum(fields.values())+neck[:MODES],
                               flux[:, :MODES].sum(axis=0), atol=1e-12)
    return dict(holes=holes, **{k: v.tolist() for k, v in fields.items()})


def encode(values, scale):
    """Signed square-root codes for the view only. Zero stays exact."""
    x = values/scale
    if not np.isfinite(x).all() or abs(x).max() > 1.00001:
        raise ValueError("probe outside its declared range")
    return np.rint(127*np.sign(x)*np.sqrt(abs(x))).astype("i1")


def edge_states(load, share, near, far):
    """Lossless contact flags before the signed velocity display quantization.

    The solver records the two slips on the most loaded string only.
    Break ties in string order as in play(). Low and high pairs of bits
    mean lifted (0), still (1) or moving (2) at each loaded station.
    """
    def code(bearing, velocity):
        return np.where(bearing, 1+(velocity != 0).astype("u1"), 0)
    active = load.max(axis=1) > 0
    owner = load.argmax(axis=1)
    if not np.all((0 <= share) & (share <= 1)):
        raise ValueError("invalid load fraction")
    return np.where(active, 16*(1+owner)+code(share > 0, near)+4*code(share < 1, far), 0)


def probes(src, body, samples, microphones):
    n = (samples+FRAME-1)//FRAME
    frames = np.zeros((n, 18+MODES), "<f4")
    slip = np.zeros((n, FRAME//10), "<f4")
    q = np.zeros((n, len(body)), "<f4")
    mean_square = np.empty_like(q)
    # Every sixteenth solver point, synchronous across all channels.
    # Traction, 4 transverse + 4 inward reactions on the bridge, two
    # slip velocities, near share and two actual microphone pressures.
    scope = np.zeros((samples//16, 14), "<f4")
    edges = np.zeros(samples//16, "u1")
    omega, loss = body[:, :2].T
    w = omega/RATE
    alpha = np.sin(w)*loss/(2*omega)
    gain = alpha/(loss*(1+alpha))
    state = np.zeros((len(body), 2))
    last = np.zeros((len(body), 2))
    # Prewarped trapezoid. q/v = tan(w/2)/omega * (1+z^-1)/(1-z^-1).
    # Use the common second-order denominator to avoid integrating drift.
    step = np.tan(w/2)/omega
    error = 0.
    with (src/"ports.bin").open("rb") as ports, (src/"contact.bin").open("rb") as contact:
        for j in range(0, n, 300):
            size = min(300, n-j)
            target = frames[j:j+size]
            count = min(samples-j*FRAME, size*FRAME)
            raw = np.fromfile(ports, "<f4", count*29).reshape(count, 29)
            forces = -raw[:, 3:11].astype(float)
            load = np.fromfile(contact, "<f4", count//4).reshape(-1, 4)
            np.testing.assert_allclose(load.sum(axis=1), raw[::16, 1], rtol=2e-6, atol=1e-7)
            base = j*FRAME
            scope[base//16:(base+count)//16] = np.column_stack((
                raw[::16, 0], forces[::16], raw[::16, 27], raw[::16, 2],
                np.where(raw[::16, 1] > 0, raw[::16, 28], -1.),
                *(mic[base:base+count:16]*FULL_SCALE for mic in microphones)))
            edges[base//16:(base+count)//16] = edge_states(
                load, raw[::16, 28], raw[::16, 27], raw[::16, 2])
            widths = np.full(size, FRAME)
            widths[-1] -= size*FRAME-count

            def mean(values, step=1):
                return np.add.reduceat(values, np.arange(size)*FRAME//step, axis=0)*step/widths[:, None]

            target[:, 6:10] = mean(load, 16)
            power = forces*raw[:, 11:19]
            target[:, 10:14] = mean(power[:, :4]+power[:, 4:])
            target[:, 14:18] = mean((raw[:, 19:23]+raw[:, 23:27])/2)
            # Signed extremum of each group of ten samples at the far station
            # of the most loaded string. Do not average away brief breakaways.
            v = np.pad(raw[:, 2], (0, size*FRAME-count)).reshape(-1, 10)
            slip[j:j+size] = v[np.arange(len(v)), abs(v).argmax(axis=1)].reshape(size, -1)
            # Reproduce the midpoint recurrence at full rate, including state
            # across blocks. Sample the field at the start of each window.
            velocity = np.empty((size, len(body)))
            for i, mode in enumerate(body):
                # Displacement and velocity share the same two delayed
                # states. Evaluate both numerators at the displayed times.
                y, state[i] = signal.lfilter(
                    [gain[i]],
                    [1., -2*np.cos(w[i])/(1+alpha[i]), (1-alpha[i])/(1+alpha[i])],
                    forces @ mode[2:], zi=state[i])
                prior = np.r_[last[i, 1], y[FRAME-1:count-1:FRAME]]
                older = np.r_[last[i, 0], y[FRAME-2:count-2:FRAME]]
                velocity[:, i] = y[::FRAME]-older
                # The model charges each mode its own outgoing resistance.
                # Apply that same law to every time sample, including those
                # between images. Carry both history terms across tiles.
                speed = y-np.r_[last[i], y[:-2]]
                mean_square[j:j+size, i] = np.add.reduceat(
                    speed**2, np.arange(size)*FRAME)/widths
                q[j:j+size, i] = step[i]*(y[::FRAME]+2*prior+older)
                last[i] = y[-2:]
            target[:, 18:] = velocity[:, :MODES]
            error = max(error, abs(velocity @ body[:, 2:]-raw[::FRAME, 11:19]).max())
        if ports.read(1) or contact.read(1):
            raise ValueError("probe overrun")
    print("8-port velocity replay error m/s", error)
    if error > 2e-6:
        raise ValueError("modal reconstruction does not replay the bridge")
    return frames, slip, q, scope, mean_square, edges


def export(basis, src, dest, steel, elements):
    order = 32
    observation = {}
    wires, _, sections = instrument(steel)
    model = assembly(basis, wires, elements, observation)
    body, _, flux, neck, _ = model
    hands = np.load(src/"hands.npz")
    if (src/"normal-support.txt").read_text().strip() != "rigid fingerboard":
        raise ValueError("wrong normal support")
    position, control = hands["position"], hands["controls"]
    samples = (len(position)-1)*(RATE//1000)
    drive = np.memmap(src/"drive.bin", "<f8", "r")
    np.testing.assert_array_equal(drive[6:46].reshape(4, 10), wires)
    np.testing.assert_array_equal(drive[46:46+body.size].reshape(body.shape), body)
    rows = drive[46+body.size:46+body.size+17*len(position)].reshape(-1, 17)
    np.testing.assert_array_equal(rows[:, 0], position)
    np.testing.assert_array_equal(rows[:, 1:].reshape(control.shape), control)
    # Notes and beats drive the visual score. A different fingering or
    # player revision on the same clock would still play in sync.
    x, gestures, clock, events = perform(instrument()[0], len(hands["bars"])-1)
    for actual, expected in zip((position, control, hands["bars"], hands["notes"]),
                                (x, gestures, clock, events), strict=True):
        np.testing.assert_array_equal(actual, expected)
    del x, gestures
    # Re-observe these exact loads. Refuse a stale take even if the clocks
    # agree. A fresh export can start directly from the mechanical solve.
    microphones, files = [], []
    dest.mkdir()
    for seat, name in enumerate(("take", "gallery")):
        wave = src/("room32.wav" if not seat else "gallery.wav")
        audio = listen(src, model, order, seat)
        if audio.shape != (samples,):
            raise ValueError("pressure clock mismatch")
        if wave.exists():
            rate, saved = wavfile.read(wave, mmap=True)
            if rate != RATE or not np.array_equal(saved, audio):
                raise ValueError("different pressure history")
        else:
            with wave.open("xb") as f:
                wavfile.write(f, RATE, audio)
        if np.max(abs(audio)) >= 1:
            raise ValueError("microphone overload")
        microphones.append(audio)
        flac = dest/(name+".flac")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "1",
                        "-i", wave, "-c:a", "flac", "-sample_fmt", "s16",
                        "-threads", "1", flac], check=True, timeout=180)
        files.append(digest(flac))
    frames, slip, q, scope, mean_square, edges = probes(src, body, samples, microphones)
    frames[:, 0] = position[:-1:10]
    frames[:, 1] = control[:-1:10, 0, 2]
    frames[:, 2:6] = control[:-1:10, :, 0]
    shape = surfaces(flux)
    peak = float(abs(slip).max())
    if not (peak > 0 and np.isfinite(peak) and np.isfinite(frames).all()
            and np.isfinite(shape).all() and np.all(frames[:, 6:10] >= 0)):
        raise ValueError("bad field")
    qscale = np.maximum(1e-22, abs(q).max(axis=0))
    limits = np.maximum(1e-22, abs(scope).max(axis=0))
    # Scales describe codes, never plot limits. Both setups share SI
    # axes in the viewer. Layout is time-major for on-demand pages.
    bridge = observation["bridge"]
    direction = observation["directions"]
    resistance = observation["resistance"]
    mean = resistance.mean(axis=0)
    if not np.all((mean >= 0) & (mean <= body[:, 1])):
        raise ValueError("directional radiation outside modal loss budget")
    watts = mean_square*mean
    widths = np.minimum(FRAME, samples-np.arange(len(frames))*FRAME)
    energy = widths @ watts.sum(axis=1)/RATE
    work = widths @ frames[:, 10:14].sum(axis=1)/RATE
    print("radiated J", energy, "bridge work J", work)
    if not 0 < energy <= work:
        raise ValueError("radiation exceeds bridge work")
    directivity = resistance/np.maximum(mean, 1e-30)
    peak_watts = np.maximum(1e-30, watts.max(axis=0))
    levels = np.rint(255*(watts/peak_watts)**.25).astype("u1")
    recovered = (levels/255.)**4*peak_watts
    if abs(widths @ recovered.sum(axis=1)/RATE-energy) > .01*energy:
        raise ValueError("excessive energy error in radiation display")
    meta = dict(audio=files[0], gallery=files[1], geometry=digest(MESH.table), basis=digest(basis),
                board=True, volume=volume_motion(flux, neck),
                directions=direction.tolist(), hull=ConvexHull(direction).simplices.tolist(),
                watts=peak_watts.tolist(), frequencies=(body[:, 0]/(2*np.pi)).tolist(),
                radiated=energy, work=work,
                score=digest(SCORE), drive=digest(src/"drive.bin"), ports=digest(src/"ports.bin"),
                contacts=digest(src/"contact.bin"), modes=len(body), nodes=bridge.shape[1],
                limits=limits.tolist(), qscale=qscale.tolist(), notes=hands["notes"].tolist(),
                room=ROOM, source=SOURCE, seats=SEATS, scale=FULL_SCALE,
                hands=hashlib.sha256(rows).hexdigest(),
                bars=hands["bars"].tolist(), hz=(body[:MODES, 0]/(2*np.pi)).tolist(),
                samples=samples, rate=RATE, vertices=len(shape), slipPeak=peak,
                nut=NUT.tolist(), bridge=BRIDGE.tolist(), station=wires[:, 6].tolist(),
                hair=bow(wires)[1][0], radii=[s[1] for s in sections], steel=steel, order=order)
    data = json.dumps(meta).encode()
    data += b" "*(-len(data) % 4)
    with (dest/"field.bin").open("xb") as out:
        out.write(b"VIO4"+struct.pack("<I", len(data))+data)
        shape.astype("<f4").tofile(out)
        frames.tofile(out)
        bridge.astype("<f4").tofile(out)
        encode(q, qscale).tofile(out)
        encode(slip, peak).tofile(out)
        directivity.astype("<f4").tofile(out)
        levels.tofile(out)
    with (dest/"scope.bin").open("xb") as out:
        out.write(hashlib.sha256((dest/"field.bin").read_bytes()).digest())
        # Append one unsigned state byte to each 14-channel record.
        for j in range(0, len(edges), 48000):
            stop = j+48000
            codes = encode(scope[j:stop], limits).view("u1")
            np.column_stack((codes, edges[j:stop])).tofile(out)
    print("export", meta["audio"], len(frames), "frames", "peak slip", peak,
          "work", frames[:, 10:14].sum()/100)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("basis", "src", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--steel", action="store_true")
    p.add_argument("--elements", type=Path, default=os.environ.get("BEAM_ELEMENTS"))
    args = p.parse_args()
    export(args.basis, args.src, args.dest, args.steel, args.elements)
