#!/usr/bin/env python3
"""Pack solved drum takes for the page.

usage: pack_drums.py RENDER_DIR OUT_DIR --id ID --title TITLE [--gold]

RENDER_DIR is a folder written by render_drums.py --probes. OUT_DIR/ID gets one stereo FLAC per piece and
listening place (24 bit, one gain per place for the whole take), one binary of view data per piece, and
take.json, which binds them to the take by digest. Nothing is filtered. A surface's motion is stored as its own shapes
(the principal components of its displacement on the polar mesh) and their amplitudes; the file
records the error that remains.

View data, one gzip stream. Each block is a table of int16, coded without loss (`code`): differences down every
column, once or three times over, then all high bytes before all low bytes. take.json says where each block starts,
how many values it holds, how many columns it has and how often it was differenced:
  shapes   int16 [rank, points]     every drawn surface of the piece, one after another
  motion   int16 [pictures, rank]   1 kHz
  close    int16 [strokes, 288, rank]  48 kHz from each stroke
  touch    int16 [strokes, 720, 2]  stick force and stick position, 48 kHz from each stroke
  slow     int16 [pictures, 7]      1 kHz: largest inner contact force, mean cavity pressure, roots of five energies
  airShapes, airMotion, airClose     the same three for the enclosed air: the pressure amplitudes [Pa] of the
                                     standing waves listed under `air`, the first of which is the uniform pressure
  meridian                           only for a wall that tapers or curves: every wave on its half section, point by
                                     point from the axis to the wall and from the struck end down; a wave's second
                                     number is then its column here
"""
import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.special import jv

RATE = 48000
DRAWN = {"kettle-a2": "kettle-low", "kettle-d3": "kettle-high"}
RANK, AIR_RANK, TOUCH = 48, 16, 720


def quantize(x, axis):
    """int16 with one scale per column of `axis`; the scale turns a stored count back into SI."""
    peak = np.abs(x).max(axis=axis, keepdims=True, initial=0)  # a drum that only rings along has no strokes, and empty tables
    scale = np.where(peak > 0, peak / 32767, 1.0)
    return np.rint(x / scale).astype("<i2"), scale.squeeze(axis).tolist()


def code(table, order):
    """A table of int16 as its `order`th differences down each column, column after column, folded so that small
    values of either sign have a zero high byte. The differences wrap, and wrap back exactly."""
    step = table.astype(np.int64).T
    for _ in range(order):
        step = np.diff(step, axis=1, prepend=0)
    step = step.astype("<i2").astype(np.int32).ravel()
    folded = ((step << 1) ^ (step >> 31)).astype("<u2")
    return (folded >> 8).astype(np.uint8).tobytes() + (folded & 255).astype(np.uint8).tobytes()


def shapes_of(field, weight, rank=RANK):
    """Principal shapes of a field, weighted by the area or volume each of its values stands for."""
    scaled = field * np.sqrt(weight)
    values, vectors = np.linalg.eigh(scaled.T @ scaled)
    order = np.argsort(values)[::-1][:rank]
    keep = order[values[order] > 1e-7 * values[order[0]]]
    basis = (vectors[:, keep] / np.sqrt(weight)[:, None]).T
    amplitude = scaled @ vectors[:, keep]
    left = np.linalg.norm(scaled - amplitude @ vectors[:, keep].T) / max(np.linalg.norm(scaled), 1e-30)
    return basis, amplitude, float(left)


def pack(piece, folder, strokes, out):
    probes = folder / "probes"
    head = json.loads((probes / f"{piece}.json").read_text())
    rings, spokes, inner = head["rings"], head["spokes"], head["inner_m"]
    points = rings * spokes + (0 if inner else 1)
    count = len(head["surfaces"])
    trace = np.fromfile(probes / f"{piece}.trace.f32", "<f4").reshape(-1, 4)
    frames = np.fromfile(probes / f"{piece}.frames.u32", "<u4")
    field = np.fromfile(probes / f"{piece}.field.f32", "<f4").reshape(len(frames), count, points)
    # Stored along the axis of the drum: positive towards the player on every surface.
    field = field * np.asarray(head["facing"], np.float32)[None, :, None]
    # Surfaces are stored struck side first; those that face the same way, as two cymbals do, keep the solver's order.
    order = np.argsort(-np.asarray(head["facing"], float), kind="stable")
    field = field[:, order].reshape(len(frames), count * points)
    radius = np.asarray([inner + (head["radius_m"] - inner) * j / (rings - 1) if inner else head["radius_m"] * (j + 1) / rings
                         for j in range(rings)])
    weight = np.repeat(radius, spokes)
    if not inner:
        weight = np.append(weight, radius[0] / 8)
    weight = np.tile(weight / weight.sum(), count)
    basis, amplitude, left = shapes_of(field.astype(np.float64), weight)
    where = {int(f): i for i, f in enumerate(frames)}
    picture = head["picture_frames"]
    pictures = int(frames[frames % picture == 0].max()) // picture + 1
    motion = amplitude[[where[picture * i] for i in range(pictures)]]
    close_frames = head["close_up_frames"]
    starts = [round(s["t"] * RATE) for s in strokes]

    def close_up(amplitude):
        close = np.zeros((len(starts), close_frames, amplitude.shape[1]))
        for n, start in enumerate(starts):
            for i in range(close_frames):
                row = where.get(start + i)
                if row is not None:
                    close[n, i] = amplitude[row]
        # A cymbal encloses no air: a table of no columns has no rows to infer.
        return close.reshape(len(starts) * close_frames, amplitude.shape[1])

    close = close_up(amplitude)
    # The enclosed air: its uniform pressure, then the standing waves the solver kept.
    air = head.get("air")
    waves = [[0, 0, 0, 0.0, 0.0]] + (air["waves"] if air else [])
    pressure = trace[np.minimum(frames, len(trace) - 1), 3:4].astype(np.float64)
    if air:
        stored = np.fromfile(probes / f"{piece}.air.f32", "<f4").reshape(len(frames), len(waves) - 1)
        pressure = np.column_stack([pressure, stored])
    drawn_waves = []
    if air and "meridians" in air:
        # The solver scales each of these to a mean square of one; both partners of an angle share one section.
        square, columns = np.ones(len(waves)), {}
        for n, wave in enumerate(waves[1:]):
            wave[1] = columns.setdefault((wave[0], wave[4]), len(columns))
            if wave[1] == len(drawn_waves):
                drawn_waves.append(air["meridians"][n])
    else:
        # Mean square of each wave over the volume: J_m has zero slope at the wall.
        square = np.asarray([(1 if m == 0 else .5) * (1 if p == 0 else .5) * (jv(m, a) ** 2 * (1 - (m / a) ** 2) if a else 1)
                             for m, p, _, a, _ in waves])
    air_basis, air_amplitude, air_left = shapes_of(pressure, square, AIR_RANK)
    air_motion, air_close = air_amplitude[[where[picture * i] for i in range(pictures)]], close_up(air_amplitude)
    air_peak = float(np.sqrt((pressure ** 2 @ square).max()))
    touch = np.zeros((len(starts), TOUCH, 2))
    for n, start in enumerate(starts):
        part = trace[start:start + TOUCH, :2]
        touch[n, :len(part)] = part
        # A contact that is still unbroken where the table ends is followed to its own end, so that its length and impulse are whole.
        force = trace[start:start + RATE // 5, 0].astype(np.float64)
        lifted = np.flatnonzero(force[TOUCH - 1:] <= 0.005 * max(force[:TOUCH].max(), 1e-9))
        force = force[:TOUCH - 1 + lifted[0]] if len(lifted) else force
        strokes[n]["peak_n"] = round(float(force.max()), 2)
        on = np.flatnonzero(force > 0.005 * max(force.max(), 1e-9))
        strokes[n]["contact_ms"] = round((on[-1] - on[0] + 1) / 48, 3) if len(on) else 0
        strokes[n]["impulse_ns"] = round(float(force.sum()) / RATE, 5)
    # As square roots: a tail ten thousand times weaker than the stroke still keeps two digits in 16 bits.
    energy = np.sqrt(np.fromfile(probes / f"{piece}.energy.f32", "<f4").reshape(-1, 5)[:pictures].clip(0))
    blocks = trace[:pictures * picture]
    blocks = np.pad(blocks, ((0, pictures * picture - len(blocks)), (0, 0))).reshape(pictures, picture, 4)
    slow = np.column_stack([blocks[:, :, 2].max(1), blocks[:, :, 3].mean(1), energy])
    where_at, scales, blob = {}, {}, b""
    # At 48 kHz a motion is smooth enough for third differences, at 1 kHz only for first ones.
    tables = [("shapes", basis, 1, 1), ("motion", motion, 0, 1), ("close", close, 0, 3),
              ("touch", touch.reshape(-1, 2), 0, 3), ("slow", slow, 0, 1),
              ("airShapes", air_basis, 1, 1), ("airMotion", air_motion, 0, 1), ("airClose", air_close, 0, 3)]
    if drawn_waves:
        tables.append(("meridian", np.asarray(drawn_waves).T, 0, 1))
    for name, array, axis, times in tables:
        data, scale = quantize(array, axis)
        where_at[name] = [len(blob), data.size, data.shape[1], times]
        scales[name] = [float(f"{s:.7g}") for s in scale]
        blob += code(data, times)
    blob = gzip.compress(blob, 9, mtime=0)
    drawn = DRAWN.get(piece, piece)
    (out / f"{drawn}.bin").write_bytes(blob)
    return {"piece": drawn, "surfaces": [head["surfaces"][i] for i in order], "points": points, "inner_m": inner,
            "radius_m": head["radius_m"], "rank": int(basis.shape[0]), "pictures": pictures, "strokes": len(starts),
            "stick_kg": head["stick_kg"], "motion_error": round(left, 5), "at": where_at, "scale": scales,
            "air": {"waves": waves, "rank": int(air_basis.shape[0]), "error": round(air_left, 5), "peak_rms_pa": float(f"{air_peak:.5g}"),
                    **({"meridian_points": air["meridian_points"]} if drawn_waves else {})},
            "view": f"{drawn}.bin", "view_sha256": hashlib.sha256(blob).hexdigest()}


def resting_hand(rows, piece):
    """Where the hand that lies on a described vessel's film rests in this performance, and the radius of what it covers [m]."""
    kind, source = next(r[2:4] for r in rows if r[0] == "piece" and r[1] == piece)
    if kind != "rig":
        return None
    card = dict(line.split("\t")[:2] for line in (Path(__file__).resolve().parents[3] / source).read_text().splitlines()
                if line.startswith("pad."))
    return [*map(float, card["pad.place"].split(",")), float(card["pad.radius"])] if "pad.place" in card else None


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("render", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--id", required=True)
    args.add_argument("--title", required=True)
    args.add_argument("--gold", action="store_true")
    args.add_argument("--beside", type=Path, help="the render of the other edition: both are packed on one scale")
    args = args.parse_args()
    take = json.loads((args.render / "take.json").read_text())
    rows = [line.split("\t") for line in (args.render / "score.tsv").read_text().splitlines()]
    solved = list(take["piece_peaks_pa"])
    out = args.out / (args.id + "-gold" * args.gold)
    out.mkdir(parents=True, exist_ok=True)
    rate, whole = wavfile.read(args.render / "take.wav")
    assert rate == RATE and hashlib.sha256(whole.tobytes()).hexdigest() == take["samples_sha256"], "take.wav is not the take of take.json"
    places = next(r for r in rows if r[0] == "# listen")[1:]
    assert whole.shape[1] == 2 * len(places), "the take has another number of channels than its score has places"
    # One gain for a place: its largest pressure sits 1 dB under full scale. Two editions of a piece
    # share it, so that one is as much louder than the other on the page as it is in the solve.
    stems = {p: wavfile.read(args.render / f"{p}.wav")[1] for p in solved}
    heard = [whole, *stems.values()]
    if args.beside:
        other = json.loads((args.beside / "take.json").read_text())
        assert set(other["piece_peaks_pa"]) == set(solved) and other["places"] == take["places"], "--beside holds another piece"
        heard += [wavfile.read(args.beside / f"{p}.wav")[1] for p in ("take", *solved)]
    full = [max(float(np.abs(x[:, 2 * k:2 * k + 2]).max()) for x in heard) * 10 ** (1 / 20)
            for k in range(len(places))]
    pieces, strokes, forces = [], [], []

    def one(piece):
        # A stroke with the stick across the hoop has one more number: the hoop's distance when the tip lands [m].
        own = [{"t": float(r[1]), "piece": DRAWN.get(piece, piece), "x": float(r[3]), "y": float(r[4]), "v": float(r[5]), "limb": r[-1],
                **({"rim": float(r[6])} if r[0] == "rim" else {})}
               for r in rows if r[0] in ("strike", "rim") and r[2] == piece]
        entry = pack(piece, args.render, own, out)
        if pad := resting_hand(rows, piece):
            entry["pad_m"] = pad
        flacs = [out / f"{entry['piece']}-{k}.flac" for k in range(len(places))]
        pairs = [stems[piece][:, 2 * k:2 * k + 2].astype(np.float64) for k in range(len(places))]
        for flac, pair, loudest in zip(flacs, pairs, full):
            sound = np.rint(pair / loudest * 8388607).astype("<i4") << 8
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s32le", "-ar", str(RATE), "-ac", "2", "-i", "-", "-c:a", "flac",
                            "-sample_fmt", "s32", "-bits_per_raw_sample", "24", "-compression_level", "12", flac],
                           input=sound.tobytes(), check=True)
        entry.update(audio=[f.name for f in flacs], peak_pa=[round(float(np.abs(pair).max()), 4) for pair in pairs],
                     audio_sha256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in flacs])
        for n, s in enumerate(own):
            s["n"] = n
        pushes = [{"t": float(r[1]), "piece": DRAWN.get(piece, piece), "n": float(r[3]), "ramp": float(r[4])}
                  for r in rows if r[0] == "force" and r[2] == piece]
        print(f"{piece}: {entry['rank']} shapes, {100 * entry['motion_error']:.2f} % of the motion left out, "
              f"{(out / entry['view']).stat().st_size / 1e6:.2f} MB view, {sum(f.stat().st_size for f in flacs) / 1e6:.2f} MB sound", flush=True)
        return entry, own, pushes

    with ThreadPoolExecutor(3) as pool:
        for entry, own, pushes in pool.map(one, solved):
            pieces.append(entry)
            strokes += own
            forces += pushes
    strokes.sort(key=lambda s: s["t"])
    forces.sort(key=lambda s: s["t"])
    first = np.abs(whole[:, :2]).max(1)  # the pair the take opens with
    env = np.pad(first, (0, -len(first) % 480)).reshape(-1, 480).max(1)
    record = {"schema": "frankensim.drum-take.v3", "id": args.id, "title": args.title, "gold": args.gold, "samples": len(whole),
              "rate": RATE, "places": places, "full_scale_pa": full,"peak_pa": take["peak_pa"], "take_sha256": take["samples_sha256"],
              "score_sha256": take["score_sha256"], "solver_sha256": take["solver_sha256"], "rings": 24, "spokes": 72,
              "picture_frames": 48, "close_up_frames": 288, "touch_frames": TOUCH, "pieces": pieces, "strokes": strokes, "forces": forces,
              "envelope": [round(float(v / full[0]), 4) for v in env]}
    (out / "take.json").write_text(json.dumps(record, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
