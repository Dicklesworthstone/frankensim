"""Package the two continuous solves. No recording or sample library enters this tool.

python3 tools/trombone-pack.py BRASS GOLD ROOM DEVICE ENGINE OUT --pa 12

BRASS and GOLD are the result directories of trombone-solve.mjs. ROOM comes
from trombone-room.py and DEVICE from trombone-reduce.py, with beam.json
from mouth_field.py. OUT is new. The uncompressed microphone WAVs go beside
the probes for listening. The web site receives their exact PCM in independently
decodable FLAC blocks. Every split is on a sample boundary, after convolution.
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from duct_observation import receive_flows

RATE = 48000
BLOCK = 4  # seconds of sound or of moving picture per request
DETAIL = 1  # seconds at full rate per request on pause or under magnification
OUTLET_DELAY = 16  # Decimator::new, fs-valve-column-live
SEATS = ("stalls", "bell", "player", "balcony")


def put(folder, data, extension="bin"):
    name = sha256(data).hexdigest() + "." + extension
    file = folder / name
    if not file.exists():
        with file.open("xb") as stream:
            stream.write(data)
    return name


def matrix(file, columns):
    return np.memmap(file, "<f4", "r").reshape(-1, columns)


def peak(data):
    # One scale per column throughout the solve. Round only once, on export.
    limits = np.zeros(data.shape[1])
    for i in range(0, len(data), RATE):
        limits = np.maximum(limits, abs(data[i:i + RATE]).max(axis=0))
    if not np.isfinite(limits).all():
        raise ValueError("Nonfinite probe")
    return np.where(limits > 0, limits / 32000, 1.)


def differences(block, scale):
    # Modulo 2^16. The decoder accumulates twice, also modulo 2^16.
    x = np.rint(block / scale).astype("<i2").T.copy()
    x[:, 1:] -= x[:, :-1]
    x[:, 1:] -= x[:, :-1]
    return x.tobytes()


def paths(room, name):
    """Four routes on a common clock, bell L/R followed by intake L/R."""
    ports = [np.load(room / (prefix + name + ".npy")) for prefix in ("", "intake-")]
    samples = max(h.shape[1] for h in ports)
    return np.vstack([np.pad(h, ((0, 0), (0, samples - h.shape[1]))) for h in ports])


def room_sound(source, room, directory, out, pascals):
    answer = {}
    flow = source.astype(np.float64) * 1e-6
    inlet = np.memmap(directory / "intake.f32", dtype="<f4", mode="r")
    for name in SEATS:
        ir = paths(room, name)
        received = [receive_flows([(flow, ir[i]), (inlet, ir[i + 2])], RATE, len(flow)) for i in range(2)]
        level = max(float(abs(y).max()) for y in received)
        if not 0 < level < pascals or not np.isfinite(received).all():
            raise ValueError(f"{name} reached {level:.3f} Pa. Check the common full scale.")
        signal = np.rint(np.stack(received, axis=1) * (32767 / pascals)).astype("<i2")
        path = directory / (name + ".wav")
        if path.exists():
            with wave.open(str(path)) as wav:
                if (wav.getparams()[:4] != (2, 2, RATE, len(signal))
                        or wav.readframes(len(signal)) != signal.tobytes()):
                    raise ValueError(f"Different listen already here: {path}")
        else:
            with path.open("xb") as file, wave.open(file, "wb") as wav:
                wav.setparams((2, 2, RATE, 0, "NONE", ""))
                wav.writeframes(signal.tobytes())
        peaks, parts = [], []
        for k in range(0, len(flow), BLOCK * RATE):
            window = signal[k:k + BLOCK * RATE]
            peaks.extend(int(abs(window[i:i + 480]).max()) for i in range(0, len(window), 480))
            stream = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "2",
                 "-i", "pipe:0", "-threads", "1", "-c:a", "flac", "-compression_level", "8",
                 "-metadata_header_padding", "0", "-f", "flac", "pipe:1"],
                input=window.tobytes(), stdout=subprocess.PIPE, check=True, timeout=30,
            ).stdout
            # ffmpeg cannot seek on a pipe. Set STREAMINFO's 36-bit sample
            # count so a browser need not guess the length of the last block.
            if stream[:4] != b"fLaC" or stream[4] & 127 or len(window) >= 2**32:
                raise ValueError("Missing FLAC STREAMINFO")
            data = stream[:22] + len(window).to_bytes(4, "big") + stream[26:]
            parts.append(put(out, data, "flac"))
        answer[name] = dict(files=parts, peak=level, envelope=put(out, np.array(peaks, "<u2").tobytes()))
        print(directory.name, name, "%.4f Pa" % level, flush=True)
    return answer


def physical(body, tips, grasp):
    """Averages of instantaneous power (W), before reducing the display rate."""
    def mean(x):
        return x.reshape(-1, 48).mean(axis=1)

    cup, mouth, jet, swept = tips[:, 1], tips[:, 2], tips[:, 5] * 1e-6, tips[:, 6] * 1e-6
    return np.column_stack((
        body[:, :30], body[:, 31:34], body[:, 39],
        mean((mouth - cup) * jet), mean((mouth - cup) * swept),
        mean(cup * (jet + swept)), mean(tips[:, 7] > 0), grasp,
    )).astype("f4")


def envelope(info, seen):
    """A 52 ms window at 8 ms intervals. Use every 12 kHz field sample.

    The wall needs the cross terms as well. For displacements y = q @ v,
    mean(y²) = v.T @ mean(q.T @ q) @ v. Store signed square roots to
    preserve small signals when rounding for the moving display.
    """
    nm = info["walls"]
    taps = seen.shape[1] - nm
    row, col = np.triu_indices(nm)
    if info["stride"] != 4 or nm <= 0:
        raise ValueError("Expected 12 kHz taps and shell projections")
    # Sum groups of 4 ms. The first output at 8 ms uses [-18,34] ms.
    n = len(seen) // 96
    result = np.empty((n, taps + len(row)), dtype=np.float32)
    for start in range(0, n, 500):
        count = min(500, n - start)
        lo = (start + 1) * 96 - 312
        hi = (start + count) * 96 + 312
        values = np.zeros((hi - lo, seen.shape[1]), np.float64)
        first, last = max(0, lo), min(len(seen), hi)
        values[first - lo:last - lo] = seen[first:last]
        z = values.reshape(-1, 48, seen.shape[1])
        modes = z[:, :, taps:]
        squares = np.sum(z[:, :, :taps] ** 2, axis=1)
        gram = modes.transpose(0, 2, 1) @ modes
        blocks = np.column_stack((squares, gram[:, row, col]))
        windows = np.lib.stride_tricks.sliding_window_view(blocks, 13, axis=0)[::2]
        energy = windows.sum(axis=-1) / 624
        result[start:start + count] = np.copysign(np.sqrt(abs(energy)), energy)
    return result


def picture(info, frames, body, seen, grasp, out):
    # Align the outlet with the duct for pictures only. Audio keeps the
    # full causal path, including its filter delay. The piece ends at rest.
    full = np.array(frames)
    for j in (0, 8):
        full[:-OUTLET_DELAY, j] = frames[OUTLET_DELAY:, j]
        full[-OUTLET_DELAY:, j] = frames[-1, j]
    person = physical(body, full, grasp)
    groups = (full, person, seen)
    units = [peak(x) for x in groups]
    powers = envelope(info, seen)
    power_unit = peak(powers)

    def pages(seconds, stride):
        references = []
        for k in range(0, len(full), seconds * RATE):
            # A body sample is at the end of a ms, a field sample at
            # the end of four audio ticks. Keep this phase in the player.
            chunk = []
            for x, unit, step, span in zip(groups, units, stride, (1, 48, info["stride"])):
                lo = k // span
                hi = (k + seconds * RATE) // span
                chunk.append(differences(x[lo + step - 1:hi:step], unit))
            if stride[0] > 1:
                chunk.append(differences(powers[k // 384:(k + seconds * RATE) // 384], power_unit))
            references.append(put(out, gzip.compress(b"".join(chunk), compresslevel=4, mtime=0)))
        return references

    return dict(scales=[s.tolist() for s in units], energy=power_unit.tolist(), motion=pages(BLOCK, (8, 2, 48)),
                detail=pages(DETAIL, (1, 1, 1)))


def package(args):
    out = args.out
    out.mkdir()
    ir = {key: put(out, paths(args.room, key).astype("<f4").tobytes())
          for key in SEATS}
    book = dict(rate=RATE, block=BLOCK, detail=DETAIL, pascals=args.pa,
                room=json.loads((args.room / "room.json").read_text()), responses=ir,
                horn=put(out, (args.device / "horn.json").read_bytes(), "json"),
                engine=put(out, args.engine.read_bytes(), "wasm"),
                beam=put(out, (args.device / "beam.json").read_bytes(), "json"), takes={})
    for metal, directory in (("brass", args.brass), ("gold", args.gold)):
        layout = json.loads((directory / "layout.json").read_text())
        score = put(out, (directory / "score.json").read_bytes(), "json")
        if book.setdefault("score", score) != score:
            raise ValueError("The two metals must play the same score")
        frames = matrix(directory / "frames.f32", 9)
        body = matrix(directory / "gesture.f32", 43)
        grasp = matrix(directory / "grasp.f32", 13)
        seen = matrix(directory / "seen.f32", len(layout["bore"]) + len(layout["tract"]) + layout["walls"])
        if not (layout["start"] == 0 and layout["metal"] == metal and layout["stride"] == 4
                and layout["grasp"] == 13 and len(grasp) == len(body)
                and layout["end"] == len(frames) == len(body) * 48 == len(seen) * 4
                and layout["rate"] == RATE and book.setdefault("samples", len(frames)) == len(frames)):
            raise ValueError("Inconsistent take")
        card = put(out, (args.device / (metal + ".txt")).read_bytes(), "txt")
        audio = room_sound(frames[:, 0], args.room, directory, out, args.pa)
        book["takes"][metal] = dict(card=card, audio=audio, layout=layout,
                                    **picture(layout, frames, body, seen, grasp, out))
    with (out / "book.json").open("x") as file:
        json.dump(book, file, separators=(",", ":"), allow_nan=False)
    print("Total %.1f MB" % (sum(p.stat().st_size for p in out.iterdir()) / 1e6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("brass", "gold", "room", "device", "engine", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pa", type=float, required=True)
    package(parser.parse_args())
