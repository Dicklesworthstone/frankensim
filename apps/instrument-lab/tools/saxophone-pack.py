"""Pack the offline physical probes and five stereo listening positions.

Web export only. FLAC takes the solver's Pa at one fixed scale for every
seat and take. Quantisation and temporal decimation below are for drawing.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

import saxophone as player

SR = 48000
SECONDS = (player.LIMIT - player.ORIGIN) // 1000
FULL_SCALE = 5.0
SEATS = ("front", "bell", "keys", "house", "direct")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack(out, src, kind):
    out.mkdir(parents=True, exist_ok=False)

    def stream(name, count, hz=SR):
        x = np.memmap(src / (name + ".f32"), "<f4", "r")
        x = x.reshape(hz * SECONDS, count)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite " + name)
        return x

    if (src / "drive.tsv").read_text() != "".join(player.gestures(kind == "gold", kind != "shut")):
        raise ValueError("Stale or mismatched player " + str(src))

    field = stream("field", 318, 500)
    column = stream("column", 229)
    if not np.array_equal(column[::SR // 500], field[:, 89:]):
        raise ValueError("Bore samples do not match the movement of the keys in " + str(src))
    raw = stream("raw", 16)
    flux = stream("flux", 26)
    take = {"kind": kind, "pa": FULL_SCALE, "seconds": SECONDS, "rate": SR,
            "score": digest(player.SCORE), "player": digest(Path(player.__file__)),
            "audio": {}}
    for seat in SEATS:
        samples = stream("salon-" + seat, 2)
        if np.max(np.abs(samples)) > FULL_SCALE:
            raise ValueError("Overload at " + seat)
        pcm = np.rint(samples * (32767 / FULL_SCALE)).astype("<i2")
        dest = out / (seat + ".flac")
        subprocess.run(["flac", "-s", "-5", "--force-raw-format", "--endian=little",
                        "--sign=signed", "--bps=16", "--channels=2",
                        "--sample-rate=48000", "--verify", "-o", dest, "-"],
                       input=pcm.tobytes(), check=True, timeout=120)
        take["audio"][seat] = digest(dest)
        if seat == "front":
            blocks = samples.reshape(SECONDS * 125, -1)
            take["peaks"] = np.rint(10000 * np.abs(blocks).max(axis=1)).astype(int).tolist()

    # Compact signed 16-bit pages with an explicit SI unit per count in
    # each column. Channel-major order keeps neighbouring values together.
    def pages(name, array, step, lead=0, tail=0, levels=32766):
        peak = np.maximum(array.max(axis=0), -array.min(axis=0))
        scale = np.maximum(peak / levels, 1e-25)
        hashes = []
        rows = step + lead + tail
        # Unsigned byte planes keep the rapidly changing least significant
        # bits away from long runs of small signed changes. Consecutive
        # samples of audio rate probes are much closer than the snapshots.
        # Differences wrap modulo 2^16 and each page starts from zero.
        order = 0 if name == "overview" else 2
        for j in range(len(array) // step):
            start = j*step - lead
            stop = start + rows
            chunk = array[max(start, 0):stop]
            if start < 0 or stop > len(array):
                pad = (max(0, -start), max(0, stop - len(array)))
                chunk = np.pad(chunk, (pad, (0, 0)), mode="edge")
            dest = out / f"{name}{j}.gzbin"
            packed = np.rint(chunk.T / scale[:, None]).astype("<i2")
            for _ in range(order):
                packed[:, 1:] = packed[:, 1:] - packed[:, :-1]
            planes = packed.tobytes()
            dest.write_bytes(gzip.compress(planes[::2] + planes[1::2], compresslevel=6, mtime=0))
            hashes.append(digest(dest))
        take[name] = {"scale": scale.tolist(), "rows": rows, "step": step,
                      "delta": order, "lead": lead, "files": hashes}

    # Initial download covers hands, face, pressure, power and bore for
    # the whole piece, even during a long seek. The valve and outlet
    # views fetch a second at a time. Keep all samples of the valve.
    quick = np.column_stack((field[::4], raw[::384, 4:]))
    pages("overview", quick, len(quick))
    # Keep the full 12 ms window centred when the cursor crosses a second.
    pages("tip", raw[:, 4:13], SR, lead=288, tail=288)
    # A three-sample box aperture for the radiated field, 16 kHz.
    pages("air", flux.reshape(-1, 3, 26).mean(axis=1), SR // 3, lead=96, tail=1)
    # Slow motion and single steps only. A page covers 20 seconds
    # of viewing at 1/400. Round each point to within 1/8190 of
    # that station's peak. No spatial or temporal interpolation.
    pages("column", column, SR // 20, lead=144, tail=144, levels=4095)
    # Navigation landmarks only. Follow the first inlet pulse above
    # 100 Pa after at least 10 ms below that threshold.
    active = np.flatnonzero(np.abs(column[:, 0]) >= 100.)
    take["fronts"] = active[np.diff(active, prepend=-481) > 480].tolist()
    for label, signal in (("tongue", -raw[:, 11]), ("lay", raw[:, 12])):
        on = signal > .001
        starts = np.flatnonzero(~on[:-1] & on[1:]) + 1
        take[label] = starts.tolist()
    # The centre can close after the first contact with the facing.
    # Keep the audio sample of the crossing even on very short strokes.
    open_centre = raw[:, 7] > 0
    take["closures"] = (np.flatnonzero(open_centre[:-1] & ~open_centre[1:]) + 1).tolist()
    (out / "take.json").write_text(json.dumps(take, separators=(",", ":"), allow_nan=False))
    print(kind, sum(p.stat().st_size for p in out.iterdir()) // 1024, "KiB", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    for k in ("brass", "gold", "shut"):
        cli.add_argument(k, type=Path)
    options = cli.parse_args()
    for k in ("brass", "gold", "shut"):
        pack(options.out / k, getattr(options, k), k)
