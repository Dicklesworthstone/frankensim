#!/usr/bin/env python3
"""Solve one drum reading and add its pieces at the listener.

usage: render_drums.py READING.tsv OUT_DIR --solver PATH/strike_score [--scale S[,PIECE=S...]] [--only PIECE,...]
                       [--split PIECE=N,...] [--probes] [--gold] [--join] [--field] [--program FILE] [--room NAME]

Runs from the repository root. Every piece is one continuous solve from rest in its own process,
at most four at a time. The files hold pressure in Pa. OUT_DIR/PIECE.field.wav is what the solver
returns, at the listener, at the listener's image under the floor and at distant points around the piece.
drums_room.py carries it through the room to OUT_DIR/PIECE.wav, and OUT_DIR/take.wav is the plain sum of
the pieces. A drum with strands is solved after the drums beside it (HEARS): their sound falls on its heads as it plays. No gain, filter or envelope is applied anywhere. Those files have two channels, left and right,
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

# The drums whose sound falls on a piece while it plays, straight and off the floor. Only the drum with strands
# listens: they rattle at a fraction of the motion a head needs to be heard. Its own answer never reaches the others.
HEARS = {"snare": ("kick", "tom-12", "tom-14")}
PLAYER = Path(__file__).with_name("drums_player.py")
CYMBALS = "hihat", "splash", "crash", "ride"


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
                               [None if around == "open" else room for pair, around in places for _ in pair], shell)
    wavfile.write(out / f"{piece}.wav", rate, heard)


def neighbours(played):
    """Who hears whom in this score, and for each score the solver gets, what is added to the player's rows."""
    rows = [line.split("\t") for line in played.splitlines()]
    playing = [r[1] for r in rows if r[0] == "piece"]
    places = drums_player.stage()[0]
    hears = {p: [s for s in HEARS[p] if s in playing] for p in playing if p in HEARS}
    cell = lambda p: ",".join(f"{c:.5f}" for c in p)
    points, waves = {p: [] for p in playing}, {p: [] for p in playing}
    for hearer, sources in hears.items():
        (hx, hy, hz), facing = places[hearer]
        for source in sources:
            (x, y, z), towards = places[source]
            for image in (1, -1):  # the drum itself, then its image under the floor
                name = f"{source}-at-{hearer}-{'straight' if image > 0 else 'floor'}.f32"
                points[source].append((name, cell(drums_player.own_frame(towards)([hx - x, image * hy - y, hz - z]))))
                way = drums_player.own_frame(facing)([hx - x, hy - image * y, hz - z])
                waves[hearer].append((name, cell(way)))
    return hears, points, waves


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

    def solve(piece):
        extra = ["--probes", args.out / "probes"] if args.probes else []
        row = next(line for line in played.splitlines() if line.startswith(f"receiver\t{piece}\t"))
        heard = row.split("\t")[2].split(";") + [at for _, at in points[piece]]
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
        if n > 1 or points[piece]:
            found = [wavfile.read(path)[1] for _, path in parts]
            solved = np.empty((len(found[0]), len(heard)), np.float32)
            for k, columns in enumerate(found):
                solved[:, k::n] = columns
            sounds.mkdir(exist_ok=True)
            for (name, _), column in zip(points[piece], solved.T[len(heard) - len(points[piece]):], strict=True):
                column.astype("<f4").tofile(sounds / name)
            wavfile.write(args.out / f"{piece}.field.wav", 48000, solved)
        return 0

    began = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for turn in ([p for p in pieces if p not in hears], [p for p in pieces if p in hears]):
            if not args.join and any(pool.map(solve, turn)):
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
