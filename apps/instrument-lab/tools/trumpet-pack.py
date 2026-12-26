#!/usr/bin/env python3
"""Turn one solved take into the files the trumpet page reads.

    trumpet-pack.py TAKE SCORE.tsv OUT ID name=audio.wav [name=audio.wav ...]

TAKE holds what the solver wrote, sample by sample:

    frames.f32  nine probes a frame at 48 kHz (`PROBES` in fs-valve-column-live)
    film.f32    pressure at the places listed in film.json, every `every` frames
    rows.f64    the player's control rows, one a millisecond
    body.f32    the player's lungs, mouth and fingers, columns named in body.json
    bell.f32    how far each mode of the bell moves its rim along the axis, um;
                bell.json holds the modes' shapes for one unit of that travel

OUT must be new. It receives index.json, moving pages (ten seconds each: the
controls, and one whole vibration of the air, lips and bell every 40 ms), sample
pages (two seconds each: the lips at every frame), one page with the player's
body for the whole piece and the microphones as FLAC.
Nothing is shaped here. Values are only rounded, and each rounding step is
written beside them.
"""

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

RATE = 48_000
STEP = 0.04  # s between stored vibrations
PHASES = 24  # samples of one vibration
MOVING = 10  # s in a moving page
SAMPLE = 2  # s in a sample page
CONTROL = 4  # ms between stored control rows
# Column of frames.f32, name, unit.
TIP = ((2, "mouth", "Pa"), (1, "cup", "Pa"), (3, "protrusion", "mm"), (4, "half gap", "mm"), (5, "jet", "cm3/s"), (0, "bell", "cm3/s"))
LATE = {0: 16}  # frames by which a column of frames.f32 trails the others: the solver's low-pass on the flow at the rim


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packed(path: Path, *arrays: np.ndarray) -> str:
    with path.open("xb") as file, gzip.GzipFile("", "wb", 9, file, 0) as z:
        for a in arrays:
            z.write(np.ascontiguousarray(a).tobytes())
    return digest(path)


def notes(path: Path) -> list:
    out = []
    for line in path.read_text().splitlines():
        w = line.split("#")[0].split("\t")
        if len(w) >= 4 and w[0].strip():
            out.append([float(w[0]), float(w[3]), w[1].strip(), w[2].strip()])
    return out


def period(gap: np.ndarray, at: int, lips: float) -> tuple[float, float]:
    """First opening after `at` and the frames to the next, from the lips' own motion."""
    x = gap[at : at + 1400]
    mid = 0.5 * (x.max() + x.min())
    if x.max() - x.min() < 0.02:  # mm: the lips are still
        return float(at), RATE / max(lips, 100.0)
    up = np.flatnonzero((x[:-1] < mid) & (x[1:] >= mid))
    where = [k + (mid - x[k]) / (x[k + 1] - x[k]) for k in up]
    steps = np.diff(where)
    steps = steps[(steps > RATE / 1200) & (steps < RATE / 200)]
    if not len(steps):
        return float(at), RATE / max(lips, 100.0)
    return float(at + where[0]), float(np.median(steps[:3]))


def between(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """`x` at the fractional rows `q`: the cubic through the four rows around each. The film keeps every second frame, and a
    straight line between two of them takes up to 5 % off a fifth harmonic at 2.3 kHz."""
    i = np.clip(q.astype(int), 1, len(x) - 3)
    f = (q - i).reshape(-1, *[1] * (x.ndim - 1))
    a, b, c, d = (np.asarray(x[i + k], float) for k in (-1, 0, 1, 2))
    return (f - 1) * (f - 2) * ((f + 1) * b / 2 - f * a / 6) + (f + 1) * f * ((f - 1) * d / 6 - (f - 2) * c / 2)


def main() -> None:
    take, score, out, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    film = json.loads((take / "film.json").read_text())
    every, places = film["every"], film["places"]
    frames = np.memmap(take / "frames.f32", "<f4", "r").reshape(-1, 9)
    field = np.memmap(take / "film.f32", "<f4", "r").reshape(-1, len(places))
    rows = np.fromfile(take / "rows.f64", "<f8").reshape(-1, 12)
    bell = json.loads((take / "bell.json").read_text())
    modes = np.memmap(take / "bell.f32", "<f4", "r").reshape(-1, len(bell["modes"]))
    total = len(frames)
    if len(modes) != total:
        raise SystemExit("bell.f32 does not belong to this take")
    seconds = total / RATE
    out.mkdir()

    lips = np.sqrt(rows[:, 5] / np.maximum(rows[:, 4], 1e-12)) / (2 * np.pi)
    count = int(np.ceil(seconds / STEP))
    # The lips' columns, then one for each mode of the bell.
    columns = [(frames, column) for column, _, _ in TIP] + [(modes, m) for m in range(len(bell["modes"]))]
    # The largest pressure each place ever has, as a part of the largest anywhere. The rim has a hundredth of the cup's, and
    # with one scale for both its bytes would hold little but rounding.
    reach = np.zeros(len(places), np.float32)
    for k in range(0, len(field), RATE):
        reach = np.maximum(reach, np.abs(field[k : k + RATE]).max(axis=0))
    reach = np.maximum(reach / reach.max(), 1e-3)
    head = np.zeros((count, 4 + len(columns)), np.float32)
    air = np.zeros((count, PHASES, len(places)), np.int8)
    tip = np.zeros((count, PHASES, len(columns)), np.int8)
    gap = np.array(frames[:, 4])
    for c in range(count):
        at = min(int(c * STEP * RATE), total - 2900)
        start, long = period(gap, at, lips[min(int(at / RATE * 1000), len(lips) - 1)])
        t = start + np.arange(PHASES) / PHASES * long
        wave = between(field, t / every)
        peak = float(np.abs(wave / reach).max()) + 1e-9
        head[c, :4] = start, long, peak / 127, np.abs(wave).max()
        air[c] = np.rint(127 * wave / reach / peak)
        for k, (data, column) in enumerate(columns):
            x = between(data[:, column], t + (LATE.get(column, 0) if data is frames else 0))
            top = float(np.abs(x).max()) + 1e-9
            head[c, 4 + k] = top / 127
            tip[c, :, k] = np.rint(127 * x / top)

    controls = rows[::CONTROL, 1:].astype(np.float32)
    moving, per, turns = [], int(MOVING / STEP), int(1000 * MOVING / CONTROL)
    for k in range(int(np.ceil(seconds / MOVING))):
        part = slice(k * per, (k + 1) * per)
        moving.append(packed(out / f"m{k}.gz", np.array([len(head[part]), len(controls[k * turns : (k + 1) * turns])], "<u4"), head[part], controls[k * turns : (k + 1) * turns], air[part], tip[part]))

    # One scale for a whole take, so that two instants can be compared by eye.
    scale = [float(np.abs(frames[:, column]).max()) / 32_000 for column, _, _ in TIP]
    sample = []
    for k in range(int(np.ceil(seconds / SAMPLE))):
        x = np.array(frames[k * SAMPLE * RATE : (k + 1) * SAMPLE * RATE])
        for column, late in LATE.items():
            y = frames[k * SAMPLE * RATE + late : (k + 1) * SAMPLE * RATE + late, column]
            x[:, column] = np.pad(y, (0, len(x) - len(y)), mode="edge")
        planes = [np.rint(x[:, column] / s).astype("<i2") for (column, _, _), s in zip(TIP, scale)]
        # Differences pack smaller; the page adds them up again.
        sample.append(packed(out / f"s{k}.gz", *[np.diff(p, prepend=np.int16(0)).astype("<i2") for p in planes]))

    body = json.loads((take / "body.json").read_text())
    x = np.fromfile(take / "body.f32", "<f4").reshape(-1, len(body["columns"]))
    body["scale"] = [float(np.abs(c).max()) / 32_000 or 1.0 for c in x.T]
    planes = [np.rint(c / s).astype("<i2") for c, s in zip(x.T, body["scale"])]
    body["page"] = packed(out / "body.gz", *[np.diff(p, prepend=np.int16(0)).astype("<i2") for p in planes])

    audio = {}
    for pair in sys.argv[5:]:
        seat, wav = pair.split("=", 1)
        # Lossless, and in an MP4 container: Safari loses the end of a bare FLAC file after a few jumps and starts over.
        sound = out / f"{seat}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", wav, "-c:a", "flac", "-compression_level", "12", "-movflags", "+faststart", str(sound)], check=True)
        audio[seat] = digest(sound)

    index = {
        "id": name,
        "seconds": seconds,
        "rate": RATE,
        "places": places,
        "reach": [round(float(r), 6) for r in reach],
        "step": STEP,
        "phases": PHASES,
        "moving": {"seconds": MOVING, "control": CONTROL / 1000, "pages": moving},
        "sample": {"seconds": SAMPLE, "fields": [[n, u] for _, n, u in TIP], "scale": scale, "pages": sample},
        "body": body,
        "bell": bell,
        "score": notes(score),
        "scoreHash": digest(score),
        "audio": audio,
    }
    (out / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    print(f"{seconds:.3f} s, {len(moving)} moving pages, {len(sample)} sample pages, {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
