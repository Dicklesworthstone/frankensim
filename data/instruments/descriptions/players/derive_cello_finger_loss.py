#!/usr/bin/env python3
"""How much sound a cellist's finger takes out of the string that it stops, read off plucked notes by script.

    python3 derive_cello_finger_loss.py FOLDER cello-plucked-decay-iowa-2012.tsv      measure and write the table
    python3 derive_cello_finger_loss.py cello-plucked-decay-iowa-2012.tsv             read the table

FOLDER holds the plucked cello of the University of Iowa Electronic Music Studios (Musical Instrument Samples, 2012 cello, recorded in an anechoic
chamber, https://theremin.music.uiowa.edu/MIScello2012.html): Cello.pizz.{mf,ff}.sul{C.C2B2,G.G2Gb3,D.D3Db4,A.A3Ab4}.mono.aif and
Cello.pizz.mf.sul{C.C3C4,G.G3G4,D.D4D5}.mono.aif, saved here as mf.sulC.C2B2.aif and so on. One pluck per semitone, rising, the first of each low
file on the open string. The files are NOT committed; ffmpeg reads them.

Row: string (the pitch of the open string), pitch played, loudness, number of the partial, its frequency in Hz, and how fast it dies in dB/s: the
slope of its level from .05 s after the pluck to 25 dB below its start or 7 dB above its floor. Kept: partials below 3 kHz that start 22 dB or
more above their floor and leave a straight line by less than 2.5 dB rms.

The model: a partial at f of a note that repeats f0 times a second dies at a f + f0 (b(f) + F), with a the string's own loss (one number for each
string), b what the bridge takes from every return (one number in each of seven bands), and F what the finger takes, nought on the open string.
Least absolute deviations. What this does NOT give: the loss of a finger that touches lightly, or that is landing or leaving.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

RATE, SIZE, HOP = 11025, 1024, 110
FILES = [(f"{loud}.sul{name}", first, string)
         for name, first, string, louds in (("C.C2B2", 36, 36, ("mf", "ff")), ("G.G2Gb3", 43, 43, ("mf", "ff")), ("D.D3Db4", 50, 50, ("mf", "ff")),
                                            ("A.A3Ab4", 57, 57, ("mf", "ff")), ("C.C3C4", 48, 36, ("mf",)), ("G.G3G4", 55, 43, ("mf",)),
                                            ("D.D4D5", 62, 50, ("mf",))) for loud in louds]
BANDS = 60, 130, 250, 400, 700, 1200, 2000, 3000


def pitch_hz(midi):
    return 440*2**((midi-69)/12)


def plucks(sound):
    """First sample of each pluck: the loudest moments, at least 2.6 s apart."""
    level = np.array([np.sqrt(np.mean(sound[i:i+2*HOP]**2)) for i in range(0, len(sound)-2*HOP, HOP)])
    level = 20*np.log10(level+1e-9)
    found = []
    for i in np.argsort(-level):
        if level[i] < level.max()-26:
            break
        if all(abs(i-j) > 260 for j in found):
            found.append(i)
    return [i*HOP for i in sorted(found)]


def decays(sound, first):
    """(pitch, partial, Hz, dB/s) for the partials of each pluck of a rising row that begins at the pitch first."""
    window = np.hanning(SIZE)
    f = np.arange(2*SIZE+1)*RATE/(4*SIZE)
    rows, last, begins = [], first-1, plucks(sound)
    for a, following in zip(begins, [*begins[1:], len(sound)+1400]):
        note = sound[a:min(following-1400, a+4*RATE)]
        t = np.arange(500, len(note)-SIZE, HOP)
        if len(t) < 60:
            continue
        size = abs(np.fft.rfft(note[t[:, None]+np.arange(SIZE)]*window, 4*SIZE, axis=1))
        shape = 20*np.log10(size[:25].mean(0)+1e-9)
        # The next note is one to three semitones up: the comb that stands highest out of its gaps.
        height = {}
        for pitch in np.arange(last+.4, last+3.6, .04):
            tones = pitch_hz(pitch)*np.arange(1, 9)
            gaps = [np.interp(tones+side*pitch_hz(pitch)/2, f, shape).mean() for side in (-1, 1)]
            height[pitch] = np.interp(tones, f, shape).mean()-np.mean(gaps)
        pitch = max(height, key=height.get)
        last, repeats = int(round(pitch)), pitch_hz(pitch)
        for n in range(1, int(BANDS[-1]/repeats)+1):
            near = abs(f-n*repeats) < min(.22*repeats, 14)+6
            level = 20*np.log10(size[:, near].max(1)+1e-9)
            floor, top = np.median(level[-15:]), level[:3].max()
            until = int(np.argmax(level < max(top-25, floor+7))) or len(level)
            if top-floor < 22 or until < 8:
                continue
            x = t[:until]/RATE
            slope, start = np.polyfit(x, level[:until], 1)
            if slope < 0 and np.std(level[:until]-slope*x-start) < 2.5:
                rows.append((last, n, n*repeats, -slope))
    return rows


def finger_loss(rows, draws=200):
    """What the finger takes from each return, dB, with the 5th and 95th percentile over draws of the partials."""
    q = np.asarray([row[:2]+row[-2:] for row in rows], float)          # string, pitch, Hz, dB/s
    q = q[q[:, 2] >= BANDS[0]]
    repeats = pitch_hz(q[:, 1])
    columns = [(q[:, 0] == s)*q[:, 2] for s in np.unique(q[:, 0])]
    columns += [(q[:, 2] >= lo)*(q[:, 2] < hi)*repeats for lo, hi in zip(BANDS, BANDS[1:])]
    columns = np.array([c for c in columns if c.any()]+[(q[:, 1] > q[:, 0])*repeats]).T
    weight = np.ones(len(q))
    solve = lambda i: np.linalg.lstsq(columns[i]*weight[i, None], q[i, 3]*weight[i], rcond=None)[0]
    for _ in range(40):
        found = solve(np.arange(len(q)))
        weight = 1/np.sqrt(np.maximum(abs(q[:, 3]-columns @ found), 2.))
    rng = np.random.default_rng(1010)
    spread = [solve(rng.integers(len(q), size=len(q)))[-1] for _ in range(draws)]
    return found[-1], *np.percentile(spread, (5, 95))


def read(path):
    rows = []
    for line in Path(path).read_text().splitlines()[1:]:
        string, pitch, loud, n, hz, rate = line.split("\t")
        rows.append((int(string), int(pitch), loud, int(n), float(hz), float(rate)))
    return rows


def main(source, target=None):
    if target is None:
        rows = read(source)
        for name, strings in (("C", (36,)), ("G", (43,)), ("D", (50,)), ("A", (57,)), ("all", (36, 43, 50, 57))):
            part = [row for row in rows if row[0] in strings]
            print("%-3s %3d partials: the finger takes %+.3f dB of a return (%+.3f to %+.3f)" % (name, len(part), *finger_loss(part)))
        return
    with open(target, "x") as out:
        out.write("string\tpitch\tloudness\tpartial\thz\tdb_per_s\n")
        for name, first, string in FILES:
            data = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(Path(source)/(name+".aif")), "-ar", str(RATE), "-ac", "1",
                                   "-f", "f32le", "-"], capture_output=True, check=True).stdout
            for pitch, n, hz, rate in decays(np.frombuffer(data, "<f4").astype(float), first):
                out.write(f"{string}\t{pitch}\t{name[:2]}\t{n}\t{hz:.1f}\t{rate:.1f}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
