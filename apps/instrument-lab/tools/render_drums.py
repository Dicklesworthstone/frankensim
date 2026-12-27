#!/usr/bin/env python3
"""Solve one drum reading and add its pieces at the listener.

usage: render_drums.py READING.tsv OUT_DIR --solver PATH/strike_score [--scale S[,PIECE=S...]] [--only PIECE,...]
                       [--split PIECE=N,...] [--probes] [--gold] [--join] [--field] [--program FILE] [--room NAME]

Runs from the repository root. Every piece is one continuous solve from rest in its own process,
at most four at a time. The files hold pressure in Pa. OUT_DIR/PIECE.field.wav is what the solver
returns, at the listener, at the listener's image under the floor and at distant points around the piece.
drums_room.py carries it through the room to OUT_DIR/PIECE.wav, and OUT_DIR/take.wav is the plain sum of
the pieces. Drums that stand together hear one another (TOGETHER): the sound of each falls on the heads of the others as they
play, and a drum nobody strikes still rings along. No gain, filter or envelope is applied anywhere. Those files have two channels, left and right,
for each place the score is heard from, in the score's order.
--scale coarsens each piece's own grid; a piece may have its own number ("3,hihat=2").
--split solves a piece N times over, each time heard at other points: the same solve, in less time.
--probes also records what the page draws in OUT_DIR/probes (the solver only reads its own state for it).
--gold plays the same strokes on films of 14-karat gold.
--join adds pieces already solved in OUT_DIR from this same reading, and solves nothing.
--field stops at the solver's own files; hear() can carry them through the room on another machine.
--room picks the lining of the room (drums_room.py lists them).
--program names the solver's own file when --solver is a script that runs it elsewhere: the take records its hash.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import drums_player
import drums_room
from free_body import TwoEnds

# The drums of one set. The sound of each falls on the heads of the others while they play, straight and off the floor,
# in three turns. First every drum but the last is solved alone. Then the last, with the strands, which rattle at a
# fraction of the motion a head needs to be heard: it hears the others so. Then the others again: they hear the last
# as it is, and one another as they were alone. What a drum answers to an answer is left out.
TOGETHER = "kick", "tom-12", "tom-14", "snare"
PLAYER = Path(__file__).with_name("drums_player.py")
CYMBALS = {"hihat": .1778, "splash": .1016, "crash": .2286, "ride": .254}   # the radii of the preset's cards [m]


def body(piece, kind, source):
    """Radius [m], depth [m] and the struck end's outward normal of a drum; None for a cymbal, which has no ends.
    A kit piece's size is the one its solver was built with, as fs-bem's table of that drum states it."""
    root = Path(__file__).resolve().parents[3]
    table = root / f"crates/fs-vkplate/data/closed-body/{source}.tsv"
    if kind == "rig":
        rows = {c[0]: c for c in (line.split("\t") for line in (root / source).read_text().splitlines())}
        size = float(rows["vessel.radius"][1]), float(rows["vessel.depth"][1])
    elif table.exists():
        size = tuple(float(v) for v in next(line for line in table.read_text().splitlines() if line.startswith("drum\t")).split("\t")[1:3])
    else:
        assert source in CYMBALS, f"{source} is neither a cymbal nor a drum of known size"
        return None
    return *size, drums_player.stage()[0][drums_player.PLACED.get(piece, piece)][1]


def standing(rows, piece):
    """What the sound of a piece has to pass, for `drums_room.observe`: every piece of its set, as the stage has it, and
    their player; and the number of the piece itself among them. `rows` are the score's."""
    of_set = lambda name: {"kettle": "timpani", "bongo": "bongos", "conga": "congas"}.get(name.split("-")[0], "kit")
    sizes = {drums_player.PLACED.get(r[1], r[1]): body(*r[1:4]) for r in rows if r[0] == "piece"}
    own, bodies, number = drums_player.PLACED.get(piece, piece), [], None
    for name, (at, axis) in drums_player.stage()[0].items():
        if of_set(name) != of_set(own) or not (sizes.get(name) or name in CYMBALS):
            continue
        radius, depth = sizes[name][:2] if sizes.get(name) else (CYMBALS[name], .02)
        axis = np.asarray(axis, float)/np.linalg.norm(axis)
        if name == own:
            number = len(bodies)
        bodies.append(("plate", np.asarray(at, float)-axis*depth/2, axis, radius, depth))
    return (*bodies, *drums_room.limbs(of_set(own))), number


def hear(job):
    """One solved piece at every place of the score, two channels each."""
    out, piece, room = job
    rows = [line.split("\t") for line in (out / "score.tsv").read_text().splitlines()]
    point = lambda cell: [float(c) for c in cell.split(",")]
    at = next(point(r[2]) for r in rows if r[0] == "# stands" and r[1] == piece)
    shell = next(body(*r[1:4]) for r in rows if r[0] == "piece" and r[1] == piece)
    places = [(list(map(point, r[2].split(";"))), r[3]) for r in rows if r[0] == "# ears"]
    rate, solved = wavfile.read(out / f"{piece}.field.wav", mmap=True)
    assert rate == drums_room.RATE and solved.dtype == np.float32
    solved = solved[:, :2 * sum(len(pair) for pair, _ in places) + drums_room.RAYS]  # further points were for other drums
    heard = drums_room.observe(solved, at, [ear for pair, _ in places for ear in pair],
                               [None if around == "open" else room for pair, around in places for _ in pair], shell,
                               *standing(rows, piece))
    wavfile.write(out / f"{piece}.wav", rate, heard)


def neighbours(played):
    """Who hears whom in this score, where each drum is heard for the others, and the waves each of them gets.
    What the solver gives at those places becomes the drum's own sound there in `beside`."""
    rows = [line.split("\t") for line in played.splitlines()]
    playing = [r[1] for r in rows if r[0] == "piece"]
    places = drums_player.stage()[0]
    struck = {r[2] for r in rows if r[0] in ("strike", "rim")}
    hears = {p: [s for s in TOGETHER if s in struck and s != p] for p in TOGETHER if p in playing}
    hears = {p: sources for p, sources in hears.items() if sources}
    cell = lambda p: ",".join(f"{c:.5f}" for c in p)
    points, waves = {p: [] for p in playing}, {p: [] for p in playing}
    for hearer, sources in hears.items():
        (hx, hy, hz), facing = places[hearer]
        for source in sources:
            (x, y, z), towards = places[source]
            for image in (1, -1):  # the drum itself, then its image under the floor
                name = f"{source}-at-{hearer}-{'straight' if image > 0 else 'floor'}.f32"
                at = drums_player.own_frame(towards)([hx - x, image * hy - y, hz - z])
                points[source].append((name, cell(at)))
                way = drums_player.own_frame(facing)([hx - x, hy - image * y, hz - z])
                waves[hearer].append((name, cell(way)))
    return hears, points, waves


def beside(source, played, solved):
    """The pressure of a drum at each of its neighbours [Pa], in the order of `neighbours`, from what the solver gives
    there and then in the distant directions. The solver hears each head as if it sat in a wide wall. The drum stands
    free, and a neighbour is as likely beside it or under it as before its head: the sound of both heads passes round."""
    rows = [line.split("\t") for line in played.splitlines()]
    hears = neighbours(played)[0]
    places = drums_player.stage()[0]
    shell = next(body(*r[1:4]) for r in rows if r[0] == "piece" and r[1] == source)
    (x, y, z), _ = places[source]
    there = [(hx - x, image * hy - y, hz - z) for hearer, sources in hears.items() if source in sources
             for (hx, hy, hz) in [places[hearer][0]] for image in (1, -1)]
    if solved.shape[1] != len(there) + drums_room.RAYS:
        raise ValueError(f"{source} was solved at other points")
    change = TwoEnds(*shell, drums_room.C).correction(solved[:, len(there):], drums_room.RATE, drums_room.rays(), drums_room.FAR)
    return np.column_stack([solved[:, k] + change(place) for k, place in enumerate(there)]).astype("<f4")


def distant(played, source):
    """The cells of a drum's row of receivers that lie in the distant directions."""
    row = next(line for line in played.splitlines() if line.startswith(f"receiver\t{source}\t"))
    return row.split("\t")[2].split(";")[-drums_room.RAYS:]


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("reading", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--solver", required=True, type=Path)
    args.add_argument("--scale", default="1")
    args.add_argument("--split", default="")
    args.add_argument("--only")
    args.add_argument("--probes", action="store_true")
    args.add_argument("--gold", action="store_true")
    args.add_argument("--join", action="store_true")
    args.add_argument("--field", action="store_true")
    args.add_argument("--program", type=Path)
    args.add_argument("--room", default="half-hung", choices=drums_room.ROOMS)
    args = args.parse_args()
    common, *own = args.scale.split(",")
    scales = {piece: float(scale) for piece, scale in (entry.split("=") for entry in own)}
    split = {piece: int(n) for piece, n in (entry.split("=") for entry in args.split.split(",") if entry)}
    args.out.mkdir(parents=True, exist_ok=True)
    score = args.out / "score.tsv"
    played = subprocess.run([sys.executable, "-I", PLAYER, args.reading, *(["--gold"] if args.gold else [])], check=True, text=True,
                            capture_output=True, timeout=60).stdout
    if args.join:
        if score.read_text() != played:
            raise SystemExit("the solved pieces belong to another score; nothing was joined")
    else:
        score.write_text(played)
    pieces = [line.split("\t")[1] for line in score.read_text().splitlines() if line.startswith("piece\t")]
    places = next(line for line in score.read_text().splitlines() if line.startswith("# listen\t")).split("\t")[1:]
    if args.only:
        pieces = [p for p in pieces if p in args.only.split(",")]

    hears, points, waves = neighbours(played)
    sounds = args.out / "neighbours"

    def alone(piece):
        """A drum by itself, heard only where the others stand."""
        row = next(line for line in played.splitlines() if line.startswith(f"receiver\t{piece}\t"))
        rows, sound = args.out / f"{piece}.alone.score.tsv", args.out / f"{piece}.alone.wav"
        text, key = played.replace(row, f"receiver\t{piece}\t{';'.join([*(at for _, at in points[piece]), *distant(played, piece)])}"), args.out / f"{piece}.alone.key"
        made = hashlib.sha256((args.program or args.solver).read_bytes() + args.solver.read_bytes() + f"{scales.get(piece, float(common))}\n{text}".encode()).hexdigest()
        if key.exists() and key.read_text() == made and all((sounds / name).exists() for name, _ in points[piece]):
            print(f"{piece} alone: kept", flush=True)
            return 0
        rows.write_text(text)
        done = subprocess.run([args.solver, rows, piece, sound, "--scale", str(scales.get(piece, float(common)))], text=True, capture_output=True, timeout=7200)
        (args.out / f"{piece}.alone.log").write_text(done.stderr)
        print(f"{piece} alone: exit {done.returncode}: {done.stderr.strip().splitlines()[-1]}", flush=True)
        if done.returncode == 0:
            sounds.mkdir(exist_ok=True)
            solved = wavfile.read(sound)[1].reshape(-1, len(points[piece]) + drums_room.RAYS)
            for (name, _), column in zip(points[piece], beside(piece, played, solved).T, strict=True):
                np.ascontiguousarray(column).tofile(sounds / name)
            key.write_text(made)
        return done.returncode

    def solve(piece):
        extra = ["--probes", args.out / "probes"] if args.probes else []
        row = next(line for line in played.splitlines() if line.startswith(f"receiver\t{piece}\t"))
        own = points[piece] if piece == TOGETHER[-1] else []  # the others were heard alone
        heard = row.split("\t")[2].split(";") + [at for _, at in own]
        waiting = ""
        for name, way in waves[piece]:
            if not (sounds / name).exists():
                print(f"{piece}: {name} is missing; solve that drum first")
                return 1
            waiting += f"sound\t{piece}\t{(sounds / name).resolve()}\t0,0,0\t{way}\n"

        def part(k):
            """The whole solve, heard at every nth point from the kth on."""
            name = f"{piece}.part{k}" if n > 1 else piece
            rows = args.out / f"{name}.score.tsv"
            rows.write_text(played.replace(row, f"receiver\t{piece}\t{';'.join(heard[k::n])}") + waiting)
            done = subprocess.run([args.solver, rows, piece, args.out / f"{name}.field.wav", "--scale", str(scales.get(piece, float(common))),
                                   *(extra if k == 0 else [])], text=True, capture_output=True, timeout=7200)
            (args.out / f"{name}.log").write_text(done.stderr)
            print(f"{name}: exit {done.returncode}: {done.stderr.strip().splitlines()[-1]}", flush=True)
            return done.returncode, args.out / f"{name}.field.wav"

        n = split.get(piece, 1)
        with ThreadPoolExecutor(n) as crew:
            parts = list(crew.map(part, range(n)))
        if any(code for code, _ in parts):
            return 1
        if n > 1 or own:
            found = [wavfile.read(path)[1] for _, path in parts]
            solved = np.empty((len(found[0]), len(heard)), np.float32)
            for k, columns in enumerate(found):
                solved[:, k::n] = columns
            sounds.mkdir(exist_ok=True)
            if own:
                wide = len(heard) - len(own)
                told = beside(piece, played, np.column_stack([solved[:, wide:], solved[:, wide - drums_room.RAYS:wide]]))
                for (name, _), column in zip(own, told.T, strict=True):
                    np.ascontiguousarray(column).tofile(sounds / name)
            wavfile.write(args.out / f"{piece}.field.wav", 48000, solved)
        return 0

    began = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        last = [p for p in pieces if p == TOGETHER[-1] and p in hears]
        for work, turn in ((alone, [p for p in pieces if points[p] and p not in last]), (solve, last), (solve, [p for p in pieces if p not in last])):
            if not args.join and any(pool.map(work, turn)):
                raise SystemExit("a piece was refused; no take was written")
    if args.field:
        return
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(hear, [(args.out, piece, args.room) for piece in pieces]))
    take = None
    peaks = {}
    for piece in pieces:
        rate, x = wavfile.read(args.out / f"{piece}.wav")
        assert rate == 48000 and x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == 2 * len(places)
        peaks[piece] = float(np.abs(x).max())
        take = x.astype(float) if take is None else take + x
    take = take.astype(np.float32)
    wavfile.write(args.out / "take.wav", 48000, take)
    record = {
        "reading": str(args.reading), "gold": args.gold, "scale": {p: scales.get(p, float(common)) for p in pieces} if own else float(common), "seconds": len(take) / 48000, "places": places, "room": args.room, "hears": hears,
        "peak_pa": float(np.abs(take).max()), "piece_peaks_pa": peaks,
        "samples_sha256": hashlib.sha256(take.tobytes()).hexdigest(),
        "score_sha256": hashlib.sha256(score.read_bytes()).hexdigest(),
        "solver_sha256": hashlib.sha256((args.program or args.solver).read_bytes()).hexdigest(),
        "wall_seconds": None if args.join else round(time.monotonic() - began, 1),
    }
    (args.out / "take.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
