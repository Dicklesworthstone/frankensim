"""Export Chaconne observations from the take's eight force and velocity pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile

from violin import BRIDGE, NUT, MESH, RATE, bow, digest, instrument, listen, shell
from violin_player import SCORE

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


def probes(src, body, samples):
    n = (samples+FRAME-1)//FRAME
    frames = np.zeros((n, 18+MODES), "<f4")
    slip = np.zeros((n, FRAME//10), "<f4")
    modes = body[:MODES]
    omega, loss = modes[:, :2].T
    w = omega/RATE
    alpha = np.sin(w)*loss/(2*omega)
    gain = alpha/(loss*(1+alpha))
    state = np.zeros((MODES, 2))
    with (src/"ports.bin").open("rb") as ports, (src/"contact.bin").open("rb") as contact:
        for j in range(0, n, 300):
            size = min(300, n-j)
            target = frames[j:j+size]
            count = min(samples-j*FRAME, size*FRAME)
            raw = np.fromfile(ports, "<f4", count*29).reshape(count, 29)
            forces = -raw[:, 3:11].astype(float)
            load = np.fromfile(contact, "<f4", count//4).reshape(-1, 4)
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
            for i, mode in enumerate(modes):
                vel, state[i] = signal.lfilter(
                    [gain[i], 0., -gain[i]],
                    [1., -2*np.cos(w[i])/(1+alpha[i]), (1-alpha[i])/(1+alpha[i])],
                    forces @ mode[2:], zi=state[i])
                target[:, 18+i] = vel[::FRAME]
        if ports.read(1) or contact.read(1):
            raise ValueError("probe overrun")
    return frames, slip


def export(basis, src, dest, steel, order):
    wires, _, sections = instrument(steel)
    model = shell.modes(basis, wires, matched=True, mesh=MESH)
    body, _, flux, *_ = model
    hands = np.load(src/"hands.npz")
    position, control = hands["position"], hands["controls"]
    samples = (len(position)-1)*(RATE//1000)
    drive = np.memmap(src/"drive.bin", "<f8", "r")
    np.testing.assert_array_equal(drive[6:46].reshape(4, 10), wires)
    np.testing.assert_array_equal(drive[46:46+body.size].reshape(body.shape), body)
    rows = drive[46+body.size:46+body.size+17*len(position)].reshape(-1, 17)
    np.testing.assert_array_equal(rows[:, 0], position)
    np.testing.assert_array_equal(rows[:, 1:].reshape(control.shape), control)
    # Re-observe these exact loads. Refuse a stale take even if the clocks
    # agree. A fresh export can start directly from the mechanical solve.
    wave = src/f"room{order}.wav"
    audio = listen(src, model, order)
    if audio.shape != (samples,):
        raise ValueError("pressure clock mismatch")
    if wave.exists():
        rate, saved = wavfile.read(wave, mmap=True)
        if rate != RATE or not np.array_equal(saved, audio):
            raise ValueError("different pressure history")
    else:
        with wave.open("xb") as f:
            wavfile.write(f, RATE, audio)
    frames, slip = probes(src, body, samples)
    frames[:, 0] = position[:-1:10]
    frames[:, 1] = control[:-1:10, 0, 2]
    frames[:, 2:6] = control[:-1:10, :, 0]
    shape = surfaces(flux)
    peak = float(abs(slip).max())
    if not (peak > 0 and np.isfinite(peak) and np.isfinite(frames).all()
            and np.isfinite(shape).all() and np.all(frames[:, 6:10] >= 0)):
        raise ValueError("bad field")
    dest.mkdir()
    flac = dest/"take.flac"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "1",
                    "-i", wave, "-c:a", "flac", "-sample_fmt", "s16",
                    "-threads", "1", flac], check=True, timeout=180)
    meta = dict(audio=digest(flac), geometry=digest(MESH.table), basis=digest(basis),
                score=digest(SCORE), drive=digest(src/"drive.bin"), ports=digest(src/"ports.bin"),
                hands=hashlib.sha256(rows).hexdigest(),
                bars=hands["bars"].tolist(), hz=(body[:MODES, 0]/(2*np.pi)).tolist(),
                samples=samples, rate=RATE, vertices=len(shape), slipPeak=peak,
                nut=NUT.tolist(), bridge=BRIDGE.tolist(), station=wires[:, 6].tolist(),
                hair=bow(wires)[1][0], radii=[s[1] for s in sections], steel=steel, order=order)
    data = json.dumps(meta).encode()
    data += b" "*(-len(data) % 4)
    with (dest/"field.bin").open("xb") as out:
        out.write(b"VIO1"+struct.pack("<I", len(data))+data)
        shape.astype("<f4").tofile(out)
        frames.tofile(out)
        np.rint(127*np.sign(slip)*np.sqrt(abs(slip)/peak)).astype("i1").tofile(out)
    print("export", meta["audio"], len(frames), "frames", "peak slip", peak,
          "work", frames[:, 10:14].sum()/100)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("basis", "src", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--steel", action="store_true")
    p.add_argument("--room", type=int, default=32, choices=[0, 1, 2, 3, 4, 32])
    args = p.parse_args()
    export(args.basis, args.src, args.dest, args.steel, args.room)
