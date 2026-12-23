#!/usr/bin/env python3
"""Solve one drum reading and add its pieces at the listener.

usage: render_drums.py READING.tsv OUT_DIR --solver PATH/strike_score [--scale S[,PIECE=S...]] [--only PIECE,...]
                       [--probes] [--gold] [--join] [--program FILE]

Runs from the repository root. Every piece is one continuous solve from rest in its own process,
at most four at a time. The files hold pressure in Pa: OUT_DIR/PIECE.wav for each piece and
OUT_DIR/take.wav for their plain sum. No gain, filter or envelope is applied anywhere. Every file has
two channels, left and right, for each place the score is heard from, in the score's order.
--scale coarsens each piece's own grid; a piece may have its own number ("3,hihat=2").
--probes also records what the page draws in OUT_DIR/probes (the solver only reads its own state for it).
--gold plays the same strokes on films of 14-karat gold.
--join adds pieces already solved in OUT_DIR from this same reading, and solves nothing.
--program names the solver's own file when --solver is a script that runs it elsewhere: the take records its hash.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

PLAYER = Path(__file__).with_name("drums_player.py")


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("reading", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--solver", required=True, type=Path)
    args.add_argument("--scale", default="1")
    args.add_argument("--only")
    args.add_argument("--probes", action="store_true")
    args.add_argument("--gold", action="store_true")
    args.add_argument("--join", action="store_true")
    args.add_argument("--program", type=Path)
    args = args.parse_args()
    common, *own = args.scale.split(",")
    scales = {piece: float(scale) for piece, scale in (entry.split("=") for entry in own)}
    args.out.mkdir(parents=True, exist_ok=True)
    score = args.out / "score.tsv"
    played = subprocess.run([sys.executable, "-I", PLAYER, args.reading, *(["--gold"] if args.gold else [])], check=True, text=True,
                            capture_output=True).stdout
    if args.join:
        if score.read_text() != played:
            raise SystemExit("the solved pieces belong to another score; nothing was joined")
    else:
        score.write_text(played)
    pieces = [line.split("\t")[1] for line in score.read_text().splitlines() if line.startswith("piece\t")]
    places = next(line for line in score.read_text().splitlines() if line.startswith("# listen\t")).split("\t")[1:]
    if args.only:
        pieces = [p for p in pieces if p in args.only.split(",")]

    def solve(piece):
        extra = ["--probes", args.out / "probes"] if args.probes else []
        done = subprocess.run([args.solver, score, piece, args.out / f"{piece}.wav", "--scale", str(scales.get(piece, float(common))), *extra],
                              text=True, capture_output=True, timeout=3300)
        (args.out / f"{piece}.log").write_text(done.stderr)
        print(f"{piece}: exit {done.returncode}: {done.stderr.strip().splitlines()[-1]}", flush=True)
        return done.returncode

    began = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        if not args.join and any(pool.map(solve, pieces)):
            raise SystemExit("a piece was refused; no take was written")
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
        "reading": str(args.reading), "gold": args.gold, "scale": {p: scales.get(p, float(common)) for p in pieces} if own else float(common), "seconds": len(take) / 48000, "places": places,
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
