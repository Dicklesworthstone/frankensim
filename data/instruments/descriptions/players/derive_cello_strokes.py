#!/usr/bin/env python3
"""How real cellists' bow strokes run and how two of them differ, read off open motion-capture files by script.

    python3 derive_cello_strokes.py FOLDER cello-quick-strokes-vienna-2022.tsv cello-stroke-scatter-vienna-2022.tsv \
                                    cello-slow-strokes-vienna-2022.tsv

FOLDER holds P<n>_<e>_MBowABC.mat and P<n>_<e>_MCello.mat of Zenodo 10.5281/zenodo.17201350 (Scheiblauer, Mayer and Pamies-Vila, open-string
recordings of cellists with motion capture, 2022, https://doi.org/10.1121/2.0001677; CC BY 4.0): six cellists. Exercise e = 1 is slow whole
notes, e = 2 sixteen quick strokes, four on every open string. The files are NOT committed; fetch them from the record. Only the markers are
read, never the sound.

Hair speed: the bridge marker's place along the line from frog to tip, smoothed at 20 Hz (two passes of a fourth-order Butterworth filter),
differentiated at the camera's own rate and read every millisecond. The cello's own motion is thereby taken out.
Stroke: from one change of direction to the next, faster than .08 m/s somewhere. Quick: .35 to .9 s long. Slow: 1.2 to 6 s.

First table, the course of quick strokes. Row: player, number of the stroke, its length in ms, whether it begins on the string of the stroke
before it or on another one (the bow is then tilted by 6 degrees more or less about the strings), and the hair speed at 41 even moments from turn to turn over the stroke's own mean speed. The first stroke has none
before it and is left out, and so are a seventeenth, with which two of the players leave the string,
and a player whose movement does not show 14 to 17 quick strokes.
On the average a bow that turns on its string starts at about 5 m/s2, and one that lands on another string at about 2.

Second table, the scatter. Row: slow or quick, player, and for each tenth of the stroke how far one stroke departs from what the player does
on the average, in mean speeds. It is the difference of two strokes of one kind and direction, two strokes apart, over the root of two: half
the squared difference of two equal draws is the variance of one. Of the four quick strokes on a string only the second and the fourth are
compared; the first starts from another string.

Third table, the course of slow strokes. Row: as in the first table, with the hair speed at 161 even moments (15 ms apart in a stroke of 2.4 s).
Only strokes of 1.9 to 2.9 s that follow another such stroke at once are read. A slow bow that turns on its string has some .6 of its mean speed after
.05 s, stays there for .2 s, grows until the middle of the stroke and is drawn on until some .06 s before the next turn.

Players P1 and P2 of the record carry the same movement of the second exercise, byte for byte in what is used here, so P1 is not read there.
What this does NOT give: the bow's force, strokes with more than one note, or strokes louder or slower than these.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

MOMENTS, FINE = 41, 161
QUICK, SLOW, WHOLE = (.35, .9), (1.2, 6.), (1.9, 2.9)      # s
TILT = 6.      # degrees between two strings


def whole(track: np.ndarray) -> np.ndarray:
    """A marker's track with the frames in which the cameras lost it filled in along a straight line."""
    frames = np.arange(len(track))
    return np.column_stack([np.interp(frames, np.flatnonzero(np.isfinite(axis)), axis[np.isfinite(axis)])
                            for axis in np.asarray(track, float).T])


def hair_speed(tip: np.ndarray, frog: np.ndarray, bridge: np.ndarray, rate: float) -> np.ndarray:
    """Hair speed past the bridge, m/s, positive toward the tip, every millisecond. Markers in millimetres or metres."""
    from scipy import signal
    tip, frog, bridge = whole(tip), whole(frog), whole(bridge)
    stick = tip-frog
    length = np.linalg.norm(stick, axis=1)
    unit = 1000. if np.median(length) > 5 else 1.
    place = -((frog-bridge)*(stick/length[:, None])).sum(axis=1)/unit
    smooth = signal.sosfiltfilt(signal.butter(4, 20, fs=rate, output="sos"), place)
    speed = np.gradient(smooth)*rate
    return np.interp(np.arange(0, len(speed)/rate, .001), np.arange(len(speed))/rate, speed)


def tilt(tip: np.ndarray, frog: np.ndarray, scroll: np.ndarray, bridge: np.ndarray, rate: float) -> np.ndarray:
    """The bow's tilt about the strings, degrees from its own mean direction, every millisecond. It tells the string that is bowed."""
    stick, neck = whole(tip)-whole(frog), (whole(scroll)-whole(bridge)).mean(axis=0)
    neck /= np.linalg.norm(neck)
    across = stick-(stick@neck)[:, None]*neck
    middle = across.mean(axis=0)
    middle /= np.linalg.norm(middle)
    angle = np.degrees(np.arctan2(across@np.cross(neck, middle), across@middle))
    return np.interp(np.arange(0, len(angle)/rate, .001), np.arange(len(angle))/rate, angle)


def strokes(speed: np.ndarray, lengths: tuple[float, float] = QUICK) -> list[tuple[int, int]]:
    """First and last millisecond of every stroke of these lengths."""
    turns = np.flatnonzero(np.diff(np.sign(speed)) != 0)
    return [(a, b) for a, b in zip(turns[:-1], turns[1:])
            if lengths[0] <= (b-a)*.001 <= lengths[1] and abs(speed[a:b]).max() >= .08]


def course(speed: np.ndarray, first: int, last: int, moments: int = MOMENTS) -> np.ndarray:
    """Hair speed at even moments from turn to turn, over its own mean. The hair is at rest at both turns."""
    w = np.interp(np.linspace(0, last-first, moments), np.arange(last-first+1), abs(speed[first:last+1]))
    w[0] = w[-1] = 0.
    return w/(np.trapezoid(w)/(moments-1))


def string(angle: np.ndarray, before: tuple[int, int], after: tuple[int, int]) -> str:
    """Whether a stroke is on the string of the one before it or on another."""
    a, b = (np.median(angle[first:last]) for first, last in (before, after))
    return "other" if abs(a-b) > TILT else "same"


def rows(player: int, speed: np.ndarray, angle: np.ndarray) -> list[tuple[int, int, int, str, np.ndarray]]:
    """The first table's rows of one player."""
    found = strokes(speed)
    if not 14 <= len(found) <= 17:
        return []
    return [(player, j+1, b-a, string(angle, found[j-1], (a, b)), course(speed, a, b)) for j, (a, b) in enumerate(found[:16]) if j]


def whole_notes(player: int, speed: np.ndarray, angle: np.ndarray) -> list[tuple[int, int, int, str, np.ndarray]]:
    """The third table's rows of one player: whole notes that follow another at once."""
    found = strokes(speed, WHOLE)
    return [(player, j+1, b-a, string(angle, found[j-1], (a, b)), course(speed, a, b, FINE)) for j, (a, b) in enumerate(found)
            if j and found[j-1][1] == a]


def tenths(speed: np.ndarray, first: int, last: int) -> np.ndarray:
    """Mean hair speed in each tenth of a stroke, over the stroke's own."""
    edges = np.linspace(first, last, 11).astype(int)
    w = np.array([abs(speed[a:b]).mean() for a, b in zip(edges[:-1], edges[1:])])
    return w/w.mean()


def scatter(speed: np.ndarray, quick: bool) -> list[np.ndarray]:
    """What one stroke departs by from the player's own, from pairs of like strokes: the second table's rows of one player."""
    found = strokes(speed, QUICK if quick else SLOW)
    way = [np.sign(speed[a:b].mean()) for a, b in found]
    return [(tenths(speed, *found[j])-tenths(speed, *found[j+2]))/2**.5 for j in range(len(found)-2)
            if way[j] == way[j+2] and (j % 4 == 1 if quick else way[j+1] != way[j])]


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    from scipy.io import loadmat

    def played(p: int, exercise: int) -> tuple[np.ndarray, np.ndarray]:
        bow, cello = (loadmat(Path(sys.argv[1])/f"P{p}_{exercise}_{name}.mat") for name in ("MBowABC", "MCello"))
        rate = float(bow["Fs"][0, 0])
        return (hair_speed(bow["MTip"], bow["MFrog"], cello["MBridge"], rate),
                tilt(bow["MTip"], bow["MFrog"], cello["MScroll"], cello["MBridge"], rate))

    quick = {p: played(p, 2) for p in range(2, 7)}
    slow = {p: played(p, 1) for p in range(1, 7)}
    for path, moments, found in ((sys.argv[2], MOMENTS, [r for p, v in quick.items() for r in rows(p, *v)]),
                                 (sys.argv[4], FINE, [r for p, v in slow.items() for r in whole_notes(p, *v)])):
        with open(path, "x") as f:
            print("player\tstroke\tms\tstring\t"+"\t".join(f"v{k}" for k in range(moments)), file=f)
            for player, number, length, kind, w in found:
                print(player, number, length, kind, *(f"{q:.3f}" for q in w), sep="\t", file=f)
    with open(sys.argv[3], "x") as f:
        print("kind\tplayer\t"+"\t".join(f"tenth_{k}" for k in range(1, 11)), file=f)
        for kind, speeds in (("quick", quick), ("slow", slow)):
            for p, (v, _) in speeds.items():
                for r in scatter(v, kind == "quick"):
                    print(kind, p, *(f"{q:.4f}" for q in r), sep="\t", file=f)
    print("wrote", *sys.argv[2:])


if __name__ == "__main__":
    main()
