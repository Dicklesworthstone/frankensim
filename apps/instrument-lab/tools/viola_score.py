"""Read the viola part of Simrock 10411. No piano cues in the sounding voice."""
from dataclasses import dataclass
from pathlib import Path
import re

DATA = Path(__file__).resolve().parents[3]/"data/instruments/phrases"
PART = DATA/"brahms120-1.score"
PULSE = DATA/"brahms120-1.tsv"
TICKS = dict(d=36, h=24, q=12, e=6, s=3, t=4, x=2, g=0)
HEAD = re.compile(r"(\d+):([-=]?)(R|[A-G][b#]*[3-6](?:\+[A-G][b#]*[3-6])?)([dhqestxg])(\.?)(!?)")


@dataclass(frozen=True)
class Head:
    bar: int
    tick: int
    ticks: int
    pitches: tuple[int, ...]
    name: str
    slur: bool
    tie: bool
    short: bool
    staff: tuple[int, int, int, int]
    x: int

    @property
    def beat(self):
        return 3*(self.bar-1)+self.tick/12


def midi(name):
    natural = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
    return 12*(1+int(name[-1]))+natural[name[0]]+name.count("#")-name.count("b")


def score(path=PART):
    heads = []
    staff = None
    bar = 0
    for raw in path.read_text().splitlines():
        row = raw.partition(" #")[0].split()
        if not row or row[0] == "#":
            continue
        if row[0] == "@":
            staff = tuple(map(int, row[1:]))
            continue
        bar += 1
        if staff is None or len(staff) != 4 or int(row[0]) != bar:
            raise ValueError(f"Missing staff or bar {bar}")
        tick = 0
        for token in row[1:]:
            m = HEAD.fullmatch(token)
            if m is None:
                raise ValueError(f"Bar {bar}, unknown marking {token}")
            x, link, name, length, dotted, short = m.groups()
            ticks = TICKS[length]*(3 if dotted else 2)//2
            keys = () if name == "R" else tuple(map(midi, name.split("+")))
            if link and (not keys or not heads or not heads[-1].pitches
                         or (link == "=" and keys != heads[-1].pitches)):
                raise ValueError(f"Bar {bar}, broken slur or tie {token}")
            if heads and heads[-1].staff == staff and int(x) <= heads[-1].x:
                raise ValueError(f"Bar {bar}, misplaced notehead {token}")
            heads.append(Head(bar, tick, ticks, keys, name, bool(link), link == "=",
                              bool(short), staff, int(x)))
            tick += ticks
        if tick != 36:
            raise ValueError(f"Bar {bar} has {tick} ticks in 3/4")
    return heads


@dataclass(frozen=True)
class Gesture:
    head: Head
    index: int
    begin: int
    end: int
    keys: tuple[int, ...]
    speed: tuple[float, float, float]
    crest: float
    width: float
    rate: float


def reading(part=PART, pulse=PULSE):
    """The clock is also the index into the facsimile, including silent bars."""
    import csv
    heads = score(part)
    clock, gestures = [], []
    with pulse.open() as f:
        rows = csv.DictReader((s for s in f if not s.startswith("#")), delimiter="\t")
        for h, r in zip(heads, rows, strict=True):
            if not clock or h.bar != clock[-1][0].bar:
                index = 0
            start, end = int(r["ms"]), int(r["release_ms"])
            if ((h.bar, index) != (int(r["bar"]), int(r["head"]))
                    or (clock and start <= clock[-1][1])):
                raise ValueError(f"Clock is out of sequence in bar {h.bar}")
            clock.append((h, start))
            if h.pitches and not h.tie:
                keys = tuple(k+12*int(r["octaves"]) for k in h.pitches)
                speed = tuple(float(r[k+"_mm_s"])/1000 for k in ("start", "peak", "end"))
                if (end <= start or (gestures and start < gestures[-1].end)
                        or not 0 < min(speed) <= max(speed) < 1
                        or not 0 < float(r["peak_pct"]) < 100):
                    raise ValueError(f"Unplayable gesture at {start} ms")
                gestures.append(Gesture(h, index, start, end, keys, speed,
                                        float(r["peak_pct"])/100,
                                        float(r["cents"]), float(r["Hz"])))
            elif end or (h.tie and gestures[-1].end <= start):
                raise ValueError(f"Bad release in bar {h.bar}")
            index += 1
    return clock, gestures
