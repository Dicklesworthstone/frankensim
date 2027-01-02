"""Read a continuous viola solve on its original clock. All pressure is in Pa."""
import gzip
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile

import viola as v
from modal_response import MotionSampler
from viola_score import reading
from violin import FULL_SCALE, recital_card, pressure_bank
from violin_fields import surfaces, volume_motion, MODES, FRAME, edge_states

# Four seconds keeps contact rows, pressure and the CEL1 joint history
# independently seekable, even when a phone joins at the last bar.
SECONDS = 4
STEP = 16
MS = v.RATE//1000
PITCHES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]


def save(path, *arrays):
    with path.open("xb") as f:
        for a in arrays:
            f.write(a)


def pack(path, *arrays):
    buf = b"".join(np.ascontiguousarray(a).tobytes() if not isinstance(a, bytes)
                   else a for a in arrays)
    save(path, gzip.compress(buf, compresslevel=2, mtime=0))
    return hashlib.sha256(buf).hexdigest()


def player_pages(path, out, duration):
    raw = path.read_bytes()
    start = 8+struct.unpack_from("<I", raw, 4)[0]
    card = json.loads(raw[8:start])
    step, stride = card["step"], 2*card["stride"]
    if (raw[:4] != b"CEL1" or card["duration"] != duration or step != 5 or
            len(raw) != start+stride*(1+duration//step)):
        raise ValueError("Wrong player clock")
    hashes = []
    for i, a in enumerate(range(0, duration, 1000*SECONDS)):
        z = min(a+1000*SECONDS, duration)
        header = json.dumps(card | {"duration": z-a}, separators=(",", ":")).encode()
        hashes.append(pack(out/f"hands{i}.pak", b"CEL1", struct.pack("<I", len(header)), header,
                           raw[start+a//step*stride:start+(1+z//step)*stride]))
    return hashes


def pitches(keys):
    return " + ".join(PITCHES[m % 12]+str(m//12-1) for m in keys)


def score_data(notes, bars):
    clock, gestures = reading()
    sounding = {g.begin: g for g in gestures}
    attack = 0
    heads = []
    for h, ms in clock:
        row = [ms, h.bar, *h.staff, h.x, "", 0, [], ""]
        if h.pitches and not h.tie:
            g = sounding[ms]
            wires = notes[attack:attack+len(g.keys)]
            if not np.all(wires[:, :2] == [ms, g.end]):
                raise ValueError(f"Different performance in bar {h.bar}")
            row[7:] = [h.name if g.keys == h.pitches else pitches(g.keys),
                       g.end, wires[:, 2].tolist(), h.name if g.keys != h.pitches else ""]
            attack += len(g.keys)
        elif h.tie:
            row[7:10] = heads[-1][7:10]
        heads.append(row)
    if attack != len(notes) or bars[0] != 0 or bars[-1] != 519000:
        raise ValueError("Expected complete movement")
    return heads


def pressure(out, microphones):
    """Fixed 2 Pa per full scale, the same analogue range for every place."""
    if (not np.isfinite(microphones).all() or abs(microphones).max() >= 1
            or len(microphones) not in (2, 4)):
        raise ValueError("Incomplete microphones or overload")
    paths = []
    for label, p in [("pair", microphones[:2].T),
                     *zip(("stalls", "gallery"), microphones[2:])]:
        # Gapless MPEG-1 Layer III at the native HTML player's media clock.
        # Resample once across the entire work. No level adjustment.
        name = label+".mp3"
        data = np.ascontiguousarray(p, dtype="<f4")
        subprocess.run(["ffmpeg", "-nostdin", "-n", "-loglevel", "error", "-threads", "1",
                        "-f", "f32le", "-ar", str(v.RATE), "-ac", str(data.ndim), "-i", "-",
                        "-ar", "48000", "-c:a", "libmp3lame", "-b:a",
                        "320k" if data.ndim == 2 else "192k", "-threads", "1", out/name],
                       input=memoryview(data).cast("B"), check=True, timeout=180)
        paths.append(name)
    return paths


def spectrogram(out, channels):
    """Pressure at each listener. 8192 samples from the continuous 96 kHz
    trace every 20 ms, Hann coherent gain, 0.5 dB per code above 20 µPa.
    The pair uses the left capsule. No FFT of the decimated display signals.
    """
    size, hop = 8192, v.RATE//50
    taper = np.hanning(size)
    taper = (taper*np.sqrt(2)*FULL_SCALE/(taper.sum()*20e-6)).astype("f")
    pages = []
    for i, a in enumerate(range(0, channels.shape[1], SECONDS*v.RATE)):
        z = min(channels.shape[1], a+SECONDS*v.RATE)
        start, end = a-size//2, z+size//2
        rows = []
        for seat in (0, *range(2, len(channels))):
            x = np.pad(channels[seat, max(0, start):end],
                       (max(0, -start), max(0, end-channels.shape[1])))
            w = np.lib.stride_tricks.sliding_window_view(x, size)[:-1:hop]
            mag = abs(rfft(w*taper, workers=1)[:, :1024])
            rows.append(np.rint(np.clip(40*np.log10(np.maximum(1., mag)), 0, 255)).astype("u1"))
        pages.append(pack(out/f"bands{i}.pak", *rows))
    return pages


def traces(src, out, body, channels, hands):
    count = channels.shape[1]
    ports = np.memmap(src/"ports.bin", "<f4", "r").reshape(count, 29)
    load = np.memmap(src/"contact.bin", "<f4", "r").reshape(count//STEP, 4)
    tags = np.memmap(src/"edges.bin", "u1", "r", shape=(count,))
    # First 12 modal coordinates are true signed displacement and velocity,
    # sampled at each frame. Their sum is a partial reconstruction.
    motion = MotionSampler(body[:MODES], v.RATE)
    frame = np.zeros((count//FRAME, 24+2*MODES), "<f4")
    frame[:, 0] = hands["position"][:-1:10]
    ctl = hands["controls"][:-1:10]
    frame[:, 1] = ctl[:, 0, 2]
    frame[:, 2:6] = ctl[:, :, 0]
    work = np.zeros(4)
    ranges, ticks = [], []
    for i, a in enumerate(range(0, count, SECONDS*v.RATE)):
        z = min(count, a+SECONDS*v.RATE)
        data = ports[a:z]
        forces = -data[:, 3:11].astype(float)
        pressure = channels[:, a:z].T*FULL_SCALE
        weights = load[a//STEP:z//STEP]
        np.testing.assert_allclose(weights.sum(axis=1), data[::STEP, 1], rtol=2e-6, atol=1e-7)
        states = edge_states(weights, data[::STEP, 28], data[::STEP, 27], data[::STEP, 2])
        np.testing.assert_array_equal(tags[a:z:STEP] & 15, states & 15)
        power = forces*data[:, 11:19]
        instant = power[:, :4]+power[:, 4:]
        work += instant.sum(axis=0)/v.RATE
        block = frame[a//FRAME:z//FRAME]
        block[:, 6:10] = weights.reshape(len(block), -1, 4).mean(axis=1)
        block[:, 10:14] = instant.reshape(len(block), -1, 4).mean(axis=1)
        heat = .5*(data[:, 19:23]+data[:, 23:27])
        block[:, 14:18] = heat.reshape(len(block), -1, 4).mean(axis=1)
        block[:, 18] = abs(data[:, 0].reshape(len(block), -1)).max(axis=1)
        block[:, 19] = abs(pressure[:, 0].reshape(len(block), -1)).max(axis=1)
        block[:, 20:20+len(channels)] = np.sqrt(
            np.mean(pressure.reshape(len(block), -1, len(channels))**2, axis=1))
        q, speed, _, _ = motion.sample(forces, STEP)
        block[:, 24:24+MODES] = q[::FRAME//STEP]
        block[:, 24+MODES:] = speed[::FRAME//STEP]
        # Paged scopes. Per-channel linear scale applies only to plotted
        # data. Preserve every transition in the solver's own edge byte.
        probes = np.column_stack((data[::STEP, :2], data[::STEP, 27], data[::STEP, 2],
                                  data[::STEP, 28], forces[::STEP], weights, pressure[::STEP],
                                  q, speed))
        scale = np.maximum(abs(probes).max(axis=0), 1.e-15)/32767
        ranges.append(scale.tolist())
        ticks.append(pack(out/f"trace{i}.pak", tags[a:z], np.rint(probes/scale).astype("<i2").T))
    if not (work.sum() > 0 and np.isfinite(frame).all()):
        raise ValueError("Invalid mechanical take")
    # Frame pages have the same extent and boundaries as the joint pages.
    per = SECONDS*v.RATE//FRAME
    movie = [pack(out/f"motion{i}.pak", frame[a:a+per]) for i, a in enumerate(range(0, len(frame), per))]
    return dict(work=work.tolist(), stride=frame.shape[1], motion=movie, traces=ticks, scales=ranges,
                envelope=np.max(frame[:, 19].reshape(-1, 20), axis=1).round(6).tolist())


def replay_count(src, model):
    """Resolve the opening from rest. The first 13 seconds are piano only."""
    ports = np.memmap(src/"ports.bin", "<f4", "r").reshape(-1, 29)
    body = model[0]
    probe = MotionSampler(body, v.RATE)
    # Skip only zero initial conditions, including the normal approach.
    active = np.flatnonzero(np.any(ports[:16*v.RATE, 3:19], axis=1))
    if not len(active):
        raise ValueError("No bridge response at the solo entrance")
    start = int(active[0])
    worst = 0.
    for a in range(start, min(start+4*v.RATE, len(ports)), v.RATE//2):
        block = ports[a:a+v.RATE//2]
        _, speed, _, _ = probe.sample(-block[:, 3:11].astype(float), STEP)
        predicted = speed @ body[:, 2:]
        error = abs(predicted-block[::STEP, 11:19])
        worst = max(worst, error.max())
        np.testing.assert_allclose(predicted, block[::STEP, 11:19], atol=2.e-6)
    print("Opening bridge replay, eight ports. First load at sample", start,
          "max error m/s", worst, flush=True)
    return len(ports)


def export(src, out, model, obs, *, kernels=None, wave=None, gold=False):
    """Read the pressure bank from this solve or re-observe its eight ports."""
    body, _, flux, neck, _ = model
    samples = replay_count(src, model)
    if samples != 519*v.RATE:
        raise ValueError("Expected the whole first movement")
    h = np.load(src/"hands.npz")
    wires = h["wires"]
    drive = np.memmap(src/"drive.bin", "<f8", "r")
    np.testing.assert_array_equal(drive[6:46].reshape(4, 10), wires)
    np.testing.assert_array_equal(drive[46:46+body.size].reshape(body.shape), body)
    notes, bars = h["notes"], h["bars"]
    heads = score_data(notes, bars)
    if kernels is not None:
        channels = pressure_bank(src, samples, kernels)
    else:
        rate, data = wavfile.read(wave, mmap=True)
        if rate != v.RATE or len(data) != samples:
            raise ValueError("Wrong pressure clock")
        channels = data.T
    out.mkdir()
    files = pressure(out, channels)
    hashes = player_pages(src/"player.bin", out, samples//MS)
    print("Exporting the gesture, bridge and contact history", flush=True)
    fields = traces(src, out, body, channels, h)
    shape = surfaces(flux, v.MESH).astype("<f4")
    bridge = obs["bridge"][:MODES].astype("<f4")
    modes = pack(out/"modes.pak", shape, bridge)
    doc = dict(rate=v.RATE, seconds=samples//v.RATE, chunk=SECONDS, levels=FULL_SCALE,
               step=STEP, tuning=h["tuning"].tolist(), radii=h["radii"].tolist(),
               wires=wires.tolist(), nut=v.NUT.tolist(), bridge=v.BRIDGE.tolist(),
               notes=notes.tolist(), bars=bars.tolist(), heads=heads, room=recital_card(),
               mics=files, player=hashes, peaks=(abs(channels).max(axis=1)*FULL_SCALE).tolist(),
               gold=gold, modes=modes, sites=len(shape), nBridge=bridge.shape[1],
               bands=spectrogram(out, channels),
               frequencies=(body[:, 0]/(2*np.pi)).tolist(), rates=body[:MODES, 1].tolist(),
               volume=volume_motion(flux, neck, v.MESH), **fields)
    save(out/"index.json", json.dumps(doc, allow_nan=False, separators=(",", ":")).encode())
    print(out, doc["peaks"], doc["work"], flush=True)
