"""Mozart K.292, I. Lower the printed bassoon staff and a separate reading to gestures."""

from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from math import sin, tau
import re

ROOT = Path(__file__).resolve().parents[3]
PHRASES = ROOT / "data/instruments/phrases"
PRINT = PHRASES / "k292-allegro.tsv"
CLOCK = PHRASES / "k292-clock.tsv"
PHRASING = PHRASES / "k292-expression.tsv"
PLAYER = ROOT / "data/instruments/descriptions/bassoon/studio-player.tsv"
# The performance takes the first repeat only. Keep the two clocks separate.
ORDER = (*range(1, 47), *range(1, 112))
RATE = 48_000
SYMBOL = re.compile(r"(\()?([A-G][b#]?[2-4]|r):(t|\d+)(tr|m|\.)?(\))?(~)?")


def pitch(name):
    if name == "r":
        return None
    alteration = {"b": -1, "": 0, "#": 1}[name[1:-1]]
    return (int(name[-1]) + 1) * 12 + "C D EF G A B".index(name[0]) + alteration


@dataclass(frozen=True)
class Mark:
    # Time in quarters. Small notes have no independent printed duration.
    at: Fraction
    beats: Fraction
    name: str
    slur: bool
    tie: bool
    mark: str
    dynamic: str = ""

    @property
    def midi(self):
        return pitch(self.name)


def score(path=PRINT):
    bars = {}
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        number, notes, *dynamic = line.split("\t")
        bar = int(number)
        if bar != len(bars) + 1:
            raise ValueError(f"Out of sequence at bar {bar}")
        if notes.startswith("="):
            bars[bar] = bars[int(notes[1:])]
            continue
        clock, slur, row = Fraction(), False, []
        for token in notes.split():
            match = SYMBOL.fullmatch(token)
            if not match:
                raise ValueError(f"{bar}: {token}")
            start, name, count, accent, end, tie = match.groups()
            if (start and slur) or (end and not slur) or (name == "r" and (start or slur or tie)):
                raise ValueError(f"Broken group in {bar} at {token}")
            beats = Fraction(1, 3) if count == "t" else Fraction(int(count), 8)
            row.append(Mark(clock, beats, name, slur, bool(tie), accent or ""))
            clock += beats
            slur = (slur or bool(start)) and not end
        if clock != 4 or slur:
            raise ValueError(f"{bar} ends after {clock} quarters, open slur = {slur}")
        if dynamic:
            i, level = dynamic[0].split(":")
            if not 1 <= int(i) <= len(row) or level not in {"p", "f", "fp"}:
                raise ValueError(f"Invalid dynamic mark in {bar}")
            row[int(i) - 1] = replace(row[int(i) - 1], dynamic=level)
        bars[bar] = tuple(row)
    for bar, row in bars.items():
        if row[-1].tie and bars[bar + 1][0].name != row[-1].name:
            raise ValueError(f"Broken tie from {bar}")
    return bars


# Metres, pauses and ornaments belong to the player. Keep them off the device
# and out of the note text, so another reading can take both repeats.
LEAD = 3450  # source ms at the start of the run, including 220 ms preparation
CODA = 337_020  # written final rest
END = LEAD + 335_000  # final rest plus 1.43 s for the room


def landmarks(bars, path=CLOCK):
    rows = [line.split() for line in path.read_text().splitlines() if not line.startswith("#")]
    seen, times = set(), {}
    previous = LEAD
    for (label, *starts), bar in zip(rows, ORDER, strict=True):
        expected = f"{bar}b" if bar in seen else str(bar)
        ticks = [int(at) for at in starts]
        if label != expected or len(ticks) != len(bars[bar]):
            raise ValueError(f"Clock and score disagree at {expected}")
        seen.add(bar)
        for tick in ticks:
            if not previous < tick <= CODA:
                raise ValueError(f"Clock at {label}: {tick} follows {previous}")
            previous = tick
        times[label] = ticks
    return times


def notation(times):
    """Keep the printed spelling and rhythm, including rests, tied notes
    and appoggiaturas. An ornament can span many performed pitches.
    """
    bars = score()
    return [
        [[at - LEAD, m.name, -1 if m.beats == Fraction(1, 3) else int(m.beats * 8),
          m.slur, m.tie, m.mark, m.dynamic]
         for at, m in zip(ticks, bars[int(label.rstrip("b"))], strict=True)]
        for label, ticks in times.items()
    ]


# Shake timings in source milliseconds. The first few have a long upper
# appoggiatura. At the return the low F leads to two different C trills.
SHAKES = {
    "26":  (65, 54200, 54255, 54355, 54415, 54480, 54540, 54640, 54705, 54740),
    "26b": (65, 149730, 149780, 149850, 149895, 149970, 150040, 150085, 150140, 150185),
    "40":  (57, 83610, 83670, 83760, 83810, 83905, 83980, 84040, 84110, 84155),
    "40b": (57, 179565, 179655, 179790, 179840, 179915, 179980, 180025, 180105, 180155),
    "44":  (57, 91840, 91925, 91990, 92065, 92135, 92215, 92270),
    "44b": (57, 187790, 187870, 187935, 188010, 188080, 188140, 188205, 188280, 188360),
    "57":  (67, 219185, 219240, 219325, 219380, 219465, 219515, 219590),
    "105": (62, 322585, 322680, 322750, 322860, 322915, 323000, 323050, 323125, 323185, 323300),
    "109": (62, 330585, 330805, 330880, 330950, 331025, 331120, 331175, 331255, 331315, 331415),
}
TURNS = {
    "9": ((20015, 20090), (20990, 21055)),
    "9b": ((114885, 114955), (115860, 115925)),
    "73": ((255245, 255310), (256225, 256295)),
}


def expand(label, i, mark, at):
    yield at, 58 if (label, i) == ("109", 1) else mark.midi
    if mark.mark == "m":
        up, back = TURNS[label][{2: 0, 6: 1}[i]]
        yield up, mark.midi + 2
        yield back, mark.midi
    if mark.mark == "tr":
        if label == "109":
            yield 330515, 60
        upper, *times = SHAKES[label]
        for j, t in enumerate(times):
            yield t, upper if (j % 2 == 0) == (label in ("105", "109")) else mark.midi
        if label == "109":
            yield 331470, 58
            yield 331565, 60


@dataclass(frozen=True)
class Note:
    label: str
    index: int
    start: int
    stop: int
    midi: int
    joined: bool
    short: bool


def reading():
    bars = score()
    times = landmarks(bars)
    sequence = []
    tie = False
    for label, ticks in times.items():
        row = bars[int(label.rstrip("b"))]
        for i, (mark, at) in enumerate(zip(row, ticks, strict=True)):
            if not tie:
                for j, (t, key) in enumerate(expand(label, i, mark, at)):
                    if not j and mark.mark == "tr" and label not in ("105", "109"):
                        key = SHAKES[label][0]
                    joined = bool(j) or mark.slur or (label in ("26", "26b", "57") and i >= 2)
                    sequence.append((t, label, i, key, joined, mark.mark == "."))
            tie = mark.tie
    notes = []
    for (at, label, i, key, joined, short), (stop, *_) in zip(sequence, sequence[1:]):
        if key is None:
            continue
        if label == "63" and i == 1:
            stop = 236520  # audible intake across the bar line
        if not at < stop or (joined and (not notes or notes[-1].stop != at)):
            raise ValueError(f"Check articulation in {label} at {at}")
        notes.append(Note(label, i, at, stop, key, joined, short))
    return times, notes


@dataclass(frozen=True)
class Position:
    ports: int
    pressure: int
    gap: int  # micrometres
    support: float
    shade: float


def chart(path=PLAYER):
    table = {}
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        name, ports, pressure, gap, support, shade = line.split()
        k = pitch(name)
        finger = Position(int(ports), int(pressure), int(gap), float(support), float(shade))
        if k in table or not 0 <= finger.ports < 1 << 24 or not 0 < finger.shade <= 1:
            raise ValueError(name)
        if finger.shade < 1 and not finger.ports & 8:
            raise ValueError(f"Half-hole closed for {name}")
        table[k] = finger
    return table


def arcs(times, path=PHRASING):
    paths = [line.split() for line in path.read_text().splitlines() if not line.startswith("#")]
    if [line[0] for line in paths] != list(times):
        raise ValueError("Breath plan out of step")
    bounds = [times[label][0] for label in times] + [CODA]
    knots = []
    for i, (_, *row) in enumerate(paths):
        if len(row) != 4:
            raise ValueError(row)
        for j, level in enumerate(row):
            knots.append((bounds[i] + (bounds[i+1] - bounds[i]) * j / 4, int(level) / 100))
    return knots + [(CODA, 0.88)]


def ease(v):
    v = min(1., max(0., v))
    return v * v * (3 - 2 * v)


def separation(note, following):
    """Time from ending the tongue-free stroke to the next onset, ms."""
    length = note.stop - note.start
    if following and following.joined:
        return 0
    if following and note.midi - following.midi >= 10:
        return max(round(length * 0.41) if note.short else 0, min(110, round(length * 0.42)))
    if note.short:
        return round(length * (0.50 if length < 210 else 0.58))
    bar = int(note.label.rstrip("b"))
    if bar in (37, 38, 41, 42, 102, 103, 106, 107):
        lift = (0.23, 0.34, 0.34, 0.41)[note.index % 4]
        if bar in (38, 42, 103, 107):
            lift += 0.047 if note.index < 6 else -0.038
        return round(length * lift)
    if bar in (21, 22, 23, 24, 25, 85, 86, 87, 88, 89) and length < 200:
        return round(length * (0.38 if note.joined else 0.32))
    if bar in (39, 43, 104, 108):
        return round(length * (0.45 if note.index % 2 else 0.26))
    if bar in (4, 5, 68, 69) and note.index in (3, 8):
        return round(length * (0.52 if note.label.endswith("b") else 0.42))
    if bar in (29, 94) or (bar in (10, 74) and note.index == 2):
        return round(length * 0.45)
    if bar in (11, 12, 13, 14, 75, 76, 77, 78) and note.index == 0:
        return min(160, round(length * (0.34 if bar in (11, 13, 75, 77) else 0.29)))
    if bar in (12, 14, 76, 78) and note.index in (3, 4):
        # Give the tongue time to seat on both passing sixteenths.
        return round(length * (0.32 if note.index == 3 else 0.30))
    if bar in (40, 44, 105) and note.index == 1:
        return min(118, round(length * 0.61))
    if bar == 92 and note.index == 7:
        # Leave time to seat both blades for the sixth down to B.
        return round(length * 0.415)
    if bar in (46, 47, 48, 61, 62) and note.index == 2:
        return round(length * 0.32)
    if bar == 111:
        return 296
    if length < 180:
        return round(length * (0.29 if following and following.midi == note.midi else 0.21))
    if length > 1070:
        return 56
    return min(110, round(length * 0.24))


def answer(bar, note, age):
    """Wind fraction over a short reply. A slur is often a decrescendo.
    Treat each return as an echo, especially after a sustained arrival.
    """
    k, i = note.midi, note.index
    length = note.stop - note.start
    if (bar, i) == (46, 2):
        # The cadential A lasts longer than the other replies, but
        # still belongs under the piano of the preceding turn.
        return 0.66 - 0.17 * ease((age - 40) / (length * 0.46))
    if length >= 750 or k < 52:
        return 1.
    section = bar - 64 if 65 <= bar <= 82 else bar
    tail = ease((age - 24) / max(65, length * 0.75))
    if section in (1, 2):
        # First pair comes towards us, the next is an echo.
        # Retain wind for the little B flat under the slur.
        if k == 58:
            return (0.95 if section == 1 else 0.87) - 0.115 * tail
        return (0.98 if section == 1 else 0.86) - 0.245 * tail
    if section == 3:
        return (0.97 - 0.09 * tail) if k == 63 else 0.87
    if section == 4:
        return 0.80 if i in (0, 5) else 0.87 if k == 60 else 0.95
    if section == 5 and i <= 3:
        if k == 63:
            return 0.76 - 0.08 * tail
        return (0.72, 0.82, 0.81 - 0.145 * tail)[i - 1]
    if section in (6, 7, 8, 9):
        return (0.78 if k == 57 else 0.94) - 0.095 * tail
    if section in (11, 12, 13, 14):
        # The little two-note pickup leads into a fresh attack on
        # the same key. Carry the first, lift the reply.
        if not i:
            return 0.75 if k == 57 else 1.
        if (section == 11 and i == 1) or (section in (12, 14) and i == 2):
            return (0.92 if note.label.endswith("b") else 0.98) - 0.23 * tail
        return (0.72 if k == 57 else 0.81 if note.joined else 0.90) - 0.105 * tail
    if section in (15, 16, 17, 18):
        return (0.64 if k == 57 else 0.77 if note.joined else 0.85) - 0.13 * tail
    if bar in (21, 22, 23, 25, 27, 85, 86, 87, 88, 89):
        group = 0.79 if note.short else 0.92
        if k == 57:
            group *= 0.91
        if bar in (22, 86, 88) and 3 <= i < 6:
            group *= 0.85 if bar == 88 else 0.90
        return group
    if bar in (28, 29, 59):
        return (0.62 if k == 57 else 0.84) - 0.11 * tail
    if bar in (31, 35) and i == 3:
        return (0.84 if bar == 31 else 0.79) - 0.12 * tail
    if bar in (37, 38, 41, 42, 102, 103, 106, 107):
        # In each pair, underline the climb in the question. Pull
        # away on the first beat of the answer, then lean back in.
        if bar in (38, 42, 103, 107):
            drive = 0.80 + 0.18 * ease((i - 2) / 10)
        else:
            drive = 1.0 - 0.13 * ease((i - 4) / 5)
        if bar in (41, 42, 106, 107):
            drive *= 0.94 if i < 8 else 0.98
        if k >= 60:
            drive *= 0.89 if i == 4 else 0.935
        return drive * (0.97 if k == 57 else 1.0)
    if bar in (46, 48, 56, 60, 61, 62, 64) or (bar == 45 and i > 5):
        return (0.63 if k == 57 else 0.78 if note.joined else 0.87) - 0.11 * tail
    if bar == 49:
        return (0.70 if k == 57 else 0.86) - 0.11 * tail
    if bar in (50, 51, 52, 53):
        return (0.79 if k == 57 else 0.96) - 0.05 * tail
    if bar in (93, 94, 95, 96, 97, 98, 99, 100, 101):
        return (0.61 if k == 57 else 0.75) - 0.12 * tail
    if bar == 110:
        return (0.90, 0.89, 0.82, 0.75, 0.62, 0.53, 0.62, 0.72)[i] - 0.095 * tail
    if bar == 111:
        return (0.72 if i == 1 else 0.59) - 0.22 * tail
    return 1.


# Accents under a single bar of wind. Indexed by printed attack,
# including the little notes and rests. Keep the paired runs well
# underneath the preceding dotted notes. The A and B flat figures
# return after the G, the later triplets invert their direction.
ACCENTS = {
    3: (1., 1.12, 1.02),
    4: (1.105, 0.98, 1., 1., 1., 1.08, 0.90, 0.92, 0.89, 1.),
    7: (1., 0.89, 0.83, 0.82, 1.),
    8: (1., 1., 1., 1., 1., 0.97, 0.93, 0.86),
    9: (0.88, 0.94, 0.85, 0.83, 0.91, 0.96, 0.87, 0.91),
    11: (0.90, 1.10, 0.99, 1.08, 0.97),
    12: (0.93, 1.05, 1.06, 0.78, 0.74, 0.79, 0.87),
    13: (0.81, 0.91, 0.88, 0.82, 0.90, 0.84),
    14: (0.89, 0.96, 0.95, 0.78, 0.77, 0.76, 0.81),
    15: (0.88, 1.04, 0.84, 0.93),
    16: (0.93, 0.85, 1.07, 1., 0.88),
    19: (1., 0.83, 0.84, 1., 1., 0.71, 1.09, 0.77),
    83: (1., 0.82, 0.86, 0.88, 0.90, 0.81, 0.97, 0.88),
}


def opening_stroke(note, age):
    """Wind in Pa, blade opening in µm and lip support for the opening
    three bars. Each statement breathes differently. Use the local beat
    for the long arc and a free pulse for the embouchure.
    """
    duration = note.stop - note.start
    repeat = note.label.endswith("b")
    recap = int(note.label.rstrip("b")) >= 65
    if note.midi == 58:
        # Start softly, with room for the second voice. On the
        # repeat come forward a little earlier. After the high G
        # the same B flat is an arrival, already under way.
        summit = 0.48 if repeat else 0.58 if recap else 0.54
        rise = ease((age + 100) / (duration * summit + 100))
        crest = rise * ease((duration - 24 - age) / (duration * 0.315))
        depth = ease((age - 42) / 370) * ease((duration - 50 - age) / 280)
        at = (age + (113 if repeat else 305 if recap else 220)) / 1000
        phase = tau * (5.07 * at + 0.116 * sin(2.87 * at))
        pulse = sin(phase) + 0.08 * sin(2 * phase - 0.4)
        pressure = 2840 if recap else 2550 if repeat else 2350
        p = (pressure + (5660 - pressure) * crest) * (1 + 0.112 * depth * pulse)
        jaw = 291 if recap else 273 if repeat else 256
        h = (jaw + (465 - jaw) * crest) * (1 + 0.072 * depth * sin(phase + 0.36))
        support = 0.501 + 0.10 * crest + 0.065 * depth * sin(phase - 0.50)
    elif note.midi == 65:
        # Lean into the head of the high F, then withdraw before
        # the answering pair. Wait a fraction longer the second time.
        rise = ease((age + 75) / (duration * (0.55 if repeat else 0.46)))
        crest = rise * ease((duration - 16 - age) / (duration * 0.49))
        depth = ease((age - 93) / 280) * ease((duration - 110 - age) / 240)
        phase = tau * ((5.21 if repeat else 4.97) * age / 1000 + 0.12 * sin(0.0027 * age))
        start = 3890 if recap else 3340 if repeat else 3670
        p = start + (5000 - start) * crest - (start - 2640) * ease((age / duration - 0.635) / 0.30)
        p *= 1 + 0.131 * depth * sin(phase)
        h = 315 + 54 * crest - 114 * ease((age / duration - 0.67) / 0.28)
        h *= 1 + 0.074 * depth * sin(phase + 0.39)
        support = 0.816 + 0.025 * crest + 0.079 * depth * sin(phase - 0.32)
    else:
        # Save the broadest part of the lower G for its last beat.
        rise = ease((age + 103) / (duration * (0.79 if recap else 0.735)))
        crest = rise * ease((duration + 65 - age) / 340)
        depth = ease((age - 58) / 367) * ease((duration - 21 - age) / 270)
        phase = tau * ((4.91 if repeat else 5.20) * age / 1000 + 0.12 * sin(0.00183 * age))
        p = (1730 + (2230 if repeat else 2020) * crest) * (1 + 0.126 * depth * sin(phase))
        h = (275 + (162 if repeat else 149) * crest) * (1 + 0.086 * depth * sin(phase + 0.26))
        support = 0.241 + 0.073 * crest + 0.087 * depth * sin(phase - 0.58)
    return p, h, support


def gestures(times, notes, *, start=LEAD, end=END, positions=None):
    """Perform continuously. Interleave independent hand, mouth and breath
    preparation. Return sample counts and physical targets at the 1 ms clock.
    Only rest-to-rest bench excerpts may begin on a different origin.
    """
    fingers = chart() if positions is None else positions
    levels = arcs(times)
    phrase = [n for n in notes if start <= n.start < end]
    if not phrase:
        raise ValueError("empty phrase")
    intervals = []
    for i, n in enumerate(phrase):
        after = phrase[i + 1] if i + 1 < len(phrase) else None
        next_at = after.start if after else end + 150
        sep = separation(n, after)
        until = n.stop - sep
        intake = next_at - until > 200
        f = fingers[n.midi]
        # Relax the two bass keys on the tenor A. On F below it,
        # lower the little finger onto the F roller. Leave the
        # quicker scale grip available for descending octaves.
        if n.midi == 57 and n.label.rstrip("b") not in ("39", "43"):
            f = Position(f.ports & ~((1 << 18) | (1 << 19)), f.pressure, f.gap, f.support, f.shade)
        if n.midi == 53 and n.label.rstrip("b") not in ("25", "87") and not (i and phrase[i-1].midi >= 63):
            f = Position(f.ports & ~(1 << 17), f.pressure, f.gap, f.support, f.shade)
        if n.midi == 54 and n.label in ("51", "53"):
            # Long F sharp under the turn. Close low D.
            f = Position(f.ports & ~(1 << 20), f.pressure, f.gap, f.support, f.shade)
        if ((n.midi == 63 and n.label in ("110", "111"))
                or (n.midi == 56 and n.label.rstrip("b") == "33")):
            # Keep the resonance A vent open and the low E shut
            # through the two strokes of the closing E flat. Use
            # the E flat key instead of E for the G sharp in 33.
            close = 18 if n.midi == 63 else 19
            f = Position((f.ports | 1 << 14) & ~(1 << close), f.pressure, f.gap, f.support, f.shade)
        if n.label == "111" and n.midi == 60:
            # Close the same A vent as the lips turn to the last C.
            f = Position(f.ports & ~(1 << 14), f.pressure, f.gap, f.support, f.shade)
        if n.midi == 41:
            # Vent low C with F as the hands come down from the B flat
            # octave. Keep the long mode through the release on gold.
            f = Position(f.ports | 1 << 22, f.pressure, f.gap, f.support, f.shade)
        if n.midi == 67 and n.stop - n.start > 2000:
            # Cover low E flat, C and the bell key for the octave
            # leap. Keep the lower A flat vent and half-hole.
            closed = (1 << 19) | (1 << 22) | (1 << 23)
            f = Position((f.ports | 1 << 10) & ~closed, f.pressure, f.gap, f.support, f.shade)
        if n.midi == 65 and n.stop - n.start >= 700:
            # Resonance fingering for the long Fs. Open the second
            # A flat and close low C to bring out the second partial.
            # Return to the simpler grip for the quick alternations.
            f = Position((f.ports | 1 << 12) & ~(1 << 22), round(f.pressure * 0.90),
                         round(f.gap * 0.97), f.support + 0.025, f.shade)
        section = n.label.rstrip("b")
        if ((n.index == 0 and section in ("1", "2", "3", "65", "66", "67"))
                or (n.midi == 58 and (section in ("1", "2", "65", "66") or n.label == "34"))):
            # Long-note resonance fingerings. Open C sharp and cover
            # low D on B flat. Cover G and E bass on F. Open the
            # second A and cover E flat on G. Return to the same
            # resonant B flat even in the short replies.
            cover = {58: 1 << 20, 65: (1 << 13) | (1 << 18), 55: 1 << 19}
            extra = {58: 1 << 21, 65: 0, 55: 1 << 14}[n.midi]
            f = Position((f.ports | extra) & ~cover[n.midi], f.pressure, f.gap, f.support, f.shade)
        # An unforced slur shares one airstream. On the other notes the
        # tongue seats in advance, allowing the fingertips to travel.
        drop = i > 0 and not n.joined and (
            phrase[i-1].midi - n.midi >= 10 or (n.midi == 50 and n.label in ("104", "108"))
        )
        # A low note needs time for its long return path. Start the
        # change under the preceding tongue rather than taking this
        # time out of the low note. Bar 92 launches a run from G.
        early = 0
        if drop:
            early = {46: 19, 47: 16, 48: 24, 50: 19, 51: 32}.get(n.midi, 0)
        if n.label == "92" and n.index == 0:
            early = 35
        key_at = n.start - early - (23 if n.joined else 45 if drop else 31)
        breath_at = n.start - early - (17 if n.joined else 28)
        if not i or intervals[-1][2]:
            key_at = n.start - 104
            breath_at = n.start - 82
        intervals.append((n, until, intake, f, key_at, breath_at, drop, early))

    a = b = c = j = 0
    for t in range(start, end):
        while a + 1 < len(intervals) and intervals[a+1][4] <= t:
            a += 1
        while b + 1 < len(intervals) and intervals[b+1][5] <= t:
            b += 1
        while c + 1 < len(intervals) and intervals[c+1][0].start - intervals[c+1][7] - 12 <= t:
            c += 1
        while j + 2 < len(levels) and t >= levels[j+1][0]:
            j += 1
        key_note, _, _, keys, _, _, key_drop, _ = intervals[a]
        ports, half_hole = keys.ports, keys.shade
        # Start a tongued C with the G and F♯ cups down on the boot.
        # Let them go once the second register is speaking.
        if key_note.midi == 60 and (not key_note.joined or key_note.label == "83") and t < key_note.start + 40:
            ports &= ~((1 << 13) | (1 << 15))
            # After a quiet E or when slurring down from the high F,
            # release the C sharp key just after the other fingers.
            if key_note.label.rstrip("b") in ("31", "35", "83") and t < key_note.start + 16:
                ports |= 1 << 6
            if key_note.label in ("19", "19b") and key_note.index == 4:
                # Coming down from F, let the middle finger rise
                # with the index finger. Return it under the C.
                ports |= 1 << 8
        # Pass through the closed G cup in the shifts to A, B and C
        # after a jump. The two hands finish the change in sequence.
        if (key_note.label, key_note.index) in (("60", 5), ("81", 7), ("92", 8)) and t < key_note.start + 42:
            ports &= ~(1 << 13)
        if key_note.label == "90" and key_note.midi == 51 and t < key_note.start + 56:
            ports &= ~((1 << 13) | (1 << 15))
            if t < key_note.start - 24:
                # Short vent during the hand change across the octave.
                # Seal it before the low E flat speaks.
                ports |= 1 << 2
        if (key_note.label, key_note.index) in (("11b", 0), ("75", 0), ("108", 3)) and t < key_note.start + 51:
            # Flick the A vent on the upward fifth, before the
            # heavier blades can catch the fundamental.
            ports |= 1 << 2
        if key_note.label == "14b" and key_note.index == 2 and t < key_note.start + 88:
            # Flick the D vent under the softer repeated C. Hold
            # it briefly as the two lower cups open again.
            ports |= 1 << 1
        # Delay the G cup across the octave drop to F. At the end of
        # the triplets roll off F sharp as the tongue leaves the reed.
        if key_drop and key_note.midi == 53 and t < key_note.start + 48:
            ports &= ~(1 << 13)
        # Keep it closed into the F on the first descent from C in
        # m.42. The quieter lead-in otherwise leaves F in the upper mode.
        if key_note.label == "42" and key_note.index == 7 and t < key_note.start + 49:
            ports &= ~(1 << 13)
        if key_note.label in ("22", "22b") and key_note.index == 6 and t < key_note.start + 6:
            ports &= ~(1 << 13)
        # Keep the right ring finger down across the D octave drop,
        # then release it under the lower note.
        if key_drop and key_note.midi == 50 and t < key_note.start + 84:
            ports &= ~(1 << 11)
        if key_drop and key_note.midi == 47 and t < key_note.start + 77:
            ports |= 1 << 10
        n, until, inhale, f, _, preparing, rising_drop, lead = intervals[b]
        age = t - n.start + lead
        span = until - n.start
        t0, l0 = levels[j]
        t1, l1 = levels[j+1]
        effort = l0 + (l1 - l0) * ease((t - t0) / (t1 - t0))
        # Vibrato takes time to arrive. A quick turn stays in the same
        # breath. Slightly accelerate as the long notes open.
        depth = ease((age - 57) / 330) * ease((until - t + 65) / 235)
        phase = tau * (5.03 * t * 0.001 + 0.19 * sin(0.0027*t) + 0.28 * ease(age / 800))
        wobble = depth * (0.086 * sin(phase) + 0.012 * sin(2*phase - 0.42))
        effort = 1 + 1.35 * (effort - 1)
        if not n.joined:
            effort += 0.032 * (1 - ease((age - 9) / 78))
        if span > 360:
            swell = 0.10 if n.label.endswith("b") else 0.14
            effort += swell * (ease(age / (span * 0.58)) - 0.59)
            effort -= 0.19 * ease((t - until + span * 0.34) / (span * 0.34))
        elif n.short:
            effort -= 0.085 * ease((age - 16) / max(25, span - 14))
        p = f.pressure * (effort + wobble)
        h = f.gap * (1 + 0.81 * (effort - 1) + depth * 0.057 * sin(phase + 0.45))
        support = f.support + depth * 0.12 * sin(phase - 0.37)
        # Carry the upper phrases with the breath rather than clamping
        # the reed. The first statement and its two returns have different
        # crests. Keep a lighter attack in the second half of each answer.
        bar = int(n.label.rstrip("b"))
        if n.midi >= 54 and n.midi != 61:
            if span > 360:
                peak = 0.44 if n.label.endswith("b") else 0.63
                bias = ease(age / (span * peak)) - ease((age / span - peak) / (1 - peak))
                arc = 0.14 * bias
                if bar in (1, 2, 47, 62, 63, 65, 66, 109, 110):
                    arc *= 1.36
                p *= 1.05 + arc
                h *= 1.025 - 0.25 * arc
                support -= 0.12 + arc * 0.20
            elif bar in (19, 20, 39, 43, 83, 84):
                p *= 1.09
                support -= 0.08
        # Sustain a singing note by changing wind and jaw together.
        # The high F blooms early. G carries into its answer. In the
        # recapitulation the length and stress come from its own clock.
        length = n.stop - n.start
        k = n.midi
        if length > 750 and k in (55, 58, 60, 62, 63, 65):
            peak = 0.45 if k >= 62 else 0.64
            rise = ease((age + 90) / (length * peak + 90))
            fall = ease((length - 100 - age) / (length * (1 - peak)))
            shade = 1 - rise * fall
            if k == 55:
                rise = ease((age + 120) / (length * 0.66 + 120))
                fall = ease((length - age) / (length * 0.17))
                shade = 0.86 * (1 - rise * fall)
            wind, jaw = 0.89 - 0.39 * shade, 0.85 - 0.25 * shade
            if k == 58:
                wind *= 1.18
                jaw *= 1.135
            elif k == 65:
                wind = 0.88 - 0.33 * shade
                jaw = 0.86 - 0.21 * shade
                support += 0.08
            elif k == 55:
                wind *= 1.02 - 0.105 * shade
                jaw *= 1.01 - 0.055 * shade
            p *= wind
            h *= jaw
            support += 0.105 * shade - 0.0175
        elif k >= 54:
            # Give the slurred pickups under the opening notes room
            # for an answer. Bring the subsequent short turns forward
            # by degrees. The low octave changes keep the full grip.
            opening = bar - 64 if 65 <= bar <= 74 else bar
            if k == 58 and length < 380:
                h *= 0.88
                p *= 0.90
            if 1 <= opening <= 10:
                echo = (0.64 if opening <= 3 else 0.69 if opening == 4
                        else 0.77 if opening <= 6 else 0.83)
                if k == 58:
                    echo += 0.125
                if k == 60:
                    echo -= 0.045
                if n.joined:
                    echo -= 0.02
                p *= echo
                h *= echo + 0.03
            elif length <= 320 and k != 58:
                p *= 0.91
                h *= 0.90
        # Echoes and replies. Let the jaw follow the wind down so
        # that the blades keep meeting even at piano. Support the
        # turning A through the change of register, then release.
        if bar in (30, 34) and k in (55, 52):
            scale = 0.68 if k == 55 else 0.76
            p *= scale
            h *= scale
        if bar in (31, 33, 35) and k == 57:
            lean = 1 - ease((age - 65) / (0.81 * length))
            p *= 0.50 + 0.14 * lean
            h *= 0.50 + 0.16 * lean
            support += 0.075 * lean
        if bar == 33 and k == 56:
            p *= 0.87
            h *= 0.892
            support += 0.11
        if bar in (32, 36) and k in (61, 62, 55, 58):
            scale = 0.71 if n.short else 0.80
            p *= scale
            h *= scale
        if k in (50, 55, 58, 63, 65) and length > 1000:
            # Let the jaw follow the breath on held upper notes.
            # Counter with the lower lip on the long low D.
            follow = {50: -0.10, 55: 0.065, 58: 0.018, 63: 0.045, 65: 0.053}[k]
            h *= 1 + depth * follow * sin(phase + 0.20)
            p *= 1 + depth * (0.045 if k == 55 else 0.025) * sin(phase)
        scale = answer(bar, n, age)
        p *= scale
        h *= 1 + 0.93 * (scale - 1)
        if bar in (1, 2, 65, 66) and n.index:
            h *= 1.035
        if bar in (5, 69) and n.index <= 3:
            h *= 1.02
        section = bar - 64 if 65 <= bar <= 80 else bar
        if section in ACCENTS:
            weight = ACCENTS[section][n.index]
            if 11 <= section <= 16 and span > 400:
                weight *= 1 + 0.10 * sin(tau * 0.0054 * age) * ease((age - 12) / 185)
            p *= weight
            h *= 0.31 + 0.69 * weight
        if bar in (20, 84):
            if k >= 62:
                support += 0.066
            if k == 58:
                h *= 1.058
                p *= 1.105
            if k == 65:
                h *= 1.098
        if bar in (21, 23, 25, 87, 89) and n.short and k == 58:
            h *= 1.098
            p *= 1.065
        if 50 <= bar <= 55:
            # The first two questions are slurred into a short and
            # long D. Their answer starts lower each time. Let the
            # short notes come away without losing the second attack.
            release = ease((age - 23) / max(34, span - 42))
            i = n.index
            if bar in (50, 52):
                weight = (1., 0.89, 0.92, 0.92, 0.91 - 0.09 * release,
                          0.78 - 0.15 * release, 0.86 - 0.12 * release)[i]
                if bar == 52:
                    weight *= 0.94
            elif bar in (51, 53):
                weight = 0.84 if i < 4 else 0.92
                if k == 54:
                    weight = 0.85 + 0.09 * release
                    support += 0.13
            elif i == 1:
                weight = 0.77 - 0.07 * release
            elif i == 2:
                weight = 0.84 - 0.11 * release
            elif i == 4:
                weight = 0.77 - 0.14 * release
            else:
                weight = 0.83 - 0.17 * release
            p *= weight
            h *= 0.21 + 0.79 * weight
        if bar == 110 and n.index in (1, 4):
            # Step away from the trill. The high F just before the
            # printed piano is almost off the tongue already.
            weight = 0.75 - 0.055 * ease((age - 25) / 190) if n.index == 1 else 0.88
            p *= weight
            h *= weight + 0.04
        if bar == 110 and n.index in (5, 6):
            weight = 1.06 + 0.15 * ease((t - times["110"][5]) / 290)
            p *= weight
            h *= weight
        if bar == 111 and k == 63:
            # Start the written repeat of E flat gently. Turn the
            # breath well before the last beat so that C can answer.
            crest = ease((age + 210) / 843) * ease((length + 10 - age) / 865)
            depth = ease((age - 41) / 244) * ease((length - 40 - age) / 250)
            angle = tau * (0.00518 * age + 0.09 * sin(0.00277 * age))
            relax = ease((age - 840) / 570)
            p = (2420 + 1190 * crest - 272 * relax) * (1 + 0.135 * depth * sin(angle))
            h = (234 + 80 * crest - 31 * relax) * (1 + 0.072 * depth * sin(angle + 0.31))
            support = 0.68 + 0.075 * depth * sin(angle - 0.21)
        if bar == 111 and k == 60:
            p = 2120 + 360 * ease((age + 22) / 410)
            h = 244 + 29 * ease((age + 24) / 450)
            support = 0.49
        if bar == 111 and k == 62:
            weight = 0.83 - 0.117 * ease((age - 20) / 290)
            p *= weight
            h *= weight + 0.062
            support += 0.055 * ease((320 - age) / 70)
        if n.index == 0 and bar in (1, 2, 3, 65, 66, 67):
            p, h, support = opening_stroke(n, age)
        if bar == 90 and k == 51:
            # Keep the jaw firm as the column lengthens for the
            # octave drop, then relax it into the lower register.
            h *= 0.90 + 0.10 * ease((age - 85) / 160)
        if bar in (40, 44, 105, 109) and n.index == 1:
            scale = 1 - 0.23 * ease((t - times[n.label][1]) / 860)
            p *= scale
            h *= scale
        if bar == 63 and k == 55:
            weight = 0.79 - 0.085 * ease((age - 105) / 250)
            p *= weight
            h *= weight + 0.035
            support += 0.086
        if bar == 63 and k == 67:
            # A single breath across the octave. Roll more lip onto
            # the blade as the note grows, release it as the wind
            # falls. Let the dying note make space for the intake.
            rise = ease((age + 80) / 910)
            crest = rise * ease((length - 25 - age) / 985)
            relax = ease((age - length + 900) / 640)
            pulse = ease((age - 55) / 235) * ease((length - 60 - age) / 360)
            angle = tau * (4.72 * age / 1000 + 0.13 * sin(0.0027 * age) + 0.11 * rise)
            p = (2990 + 3010 * crest - 1310 * relax) * (1 + 0.144 * pulse * sin(angle))
            h = (325 + 146 * crest - 86 * relax) * (1 + 0.082 * pulse * sin(angle + 0.32))
            support = 0.81 - 0.096 * relax + 0.39 * crest + 0.043 * pulse * sin(angle - 0.63)
            # Roll the index slightly away from the hole at the crest.
            if key_note == n:
                half_hole = 0.47 + 0.11 * crest + 0.016 * pulse * sin(angle - 0.15)
        if bar == 64:
            # Three descending pairs. A distant F, then bring each
            # pair nearer, across both tongued and joined attacks.
            since = t - times["64"][1]
            weight = (0.67 - 0.10 * ease((since - 20) / 210)
                      + 0.21 * ease((since - 232) / 166)
                      + 0.10 * ease((since - 790) / 280))
            p *= weight
            h *= weight + 0.02
        if k == 41:
            # Let the long wave return without biting into a higher
            # mode. Keep this low pedal quiet and nearly straight.
            relax = ease((age - 128) / 330)
            p = f.pressure * (1 + 0.095 * (effort - 1) + 0.14 * wobble - 0.15 * relax)
            h, support = (1 - 0.13 * relax) * f.gap, f.support
        # Release the held lower voice before the trill. Back off the
        # wind a little faster than the jaw. Keep the opening wide
        # enough for the initial wave.
        if length >= 750 and k in (41, 48, 50, 52, 54, 61):
            weight = {41: 0.31, 48: 0.33, 50: 0.40, 52: 0.32, 54: 0.26, 61: 0.38}[k]
            retreat = weight * ease(((t - n.start) / length - 0.18) / 0.62)
            p *= 1 - retreat
            h *= 1 - 0.86 * retreat
        if rising_drop and n.midi in (48, 50):
            # Catch the low mode cleanly, then let the lip firm up.
            reach = 1 - ease((age - 75) / 140)
            support -= 0.072 * reach
            p *= 1 + 0.14 * reach
        if t < preparing or (inhale and t >= until - 39):
            p = 0
        # Let the wind fall under the tongue before a long downward leap.
        # The thorax has its own rate limit, so start before the fingers.
        for jn in (b, b + 1):
            if jn < len(intervals) and intervals[jn][6]:
                target = phrase[jn]
                dt = t - target.start + intervals[jn][7]
                if -(105 if target.midi == 47 else 73) <= dt < 17:
                    p *= 0.08 + 0.92 * ease((dt + 11) / 28)
                    if target.midi == 47 and dt > -20:
                        h *= 1.07
        mouth, release, pause, _, _, _, _, ahead = intervals[c]
        force = 0.
        if t < mouth.start - ahead - 12:
            force = 0.31 * ease((t - start) / 30)
        elif release <= t:
            force = 0.32 * ease((t - release) / 11)
            if pause:
                force *= ease((t - release - 35) / 36)
        # Unload the tip before breaking contact. Do not pop a fully
        # loaded tongue away from the blades on a pressure plateau.
        if force > 0:
            strike = mouth.start - ahead if t < mouth.start - ahead else (
                phrase[c+1].start - intervals[c+1][7] if c+1 < len(phrase) else end
            )
            force *= ease((strike - t - 9) / 19)
        # Make room for the tongue under the paired entries. It still
        # has to travel, overcome the pressure load and seat both blades.
        # Keep the full supply through the half-hole fingerings and the
        # wide broken octaves, where a light entry can catch a high mode.
        # Keep the wind behind the upper G until the octave drop
        # starts, and between the F and C of the second answer.
        carried = ((bar in (17, 81) and n.index == 5) or (bar == 19 and n.index in (3, 4))
                   or (bar == 23 and n.index == 2) or (n.label == "37b" and n.index in (3, 4)))
        if not carried and k >= 58 and (11 <= bar <= 25 or 50 <= bar <= 55 or 75 <= bar <= 89
                        or bar in (37, 38, 41, 42, 102, 103, 106, 107)):
            if not n.joined:
                start_weight = 1 - ease((age + 17) / min(43, length * 0.43))
                p *= 1 - 0.55 * start_weight
                h *= 1 - 0.14 * start_weight
            if length > span:
                lift = ease((t - until + min(20, span * 0.34)) / min(47, span * 0.65))
                p *= 1 - (0.74 if bar in (19, 20, 21, 83, 84, 85) else 0.55) * lift
            force *= 0.91
        yield 48, ports, round(p), min(650, round(h, 2)), round(force, 5), max(0, round(support, 5)), half_hole


def commands(track):
    for count, ports, pa, um, force, support, shade, *aux in track:
        line = f"{count} {ports} {pa} {um * 1e-6:.9f} {force} {support} {shade}"
        yield line + (" " + " ".join(map(str, aux)) if aux else "")


def perform(vent=False, *, start=LEAD, end=END):
    """Leave the A speaker open for the experimental performance.

    The port's ordinary pad travel still applies. Nothing changes the
    fingering, timing, embouchure or pressure on the rest of the column.
    """
    times, notes = reading()
    # Reserve enough time to release the blowing pressure and reseat
    # the lips. The first half has an especially long run after m.33.
    # In the development the replies leave room for lighter breaths.
    breaths = []
    for left, right in zip(notes, notes[1:]):
        bar = int(left.label.rstrip("b"))
        room = right.start - left.stop + separation(left, right)
        if room > 375 and bar in (5, 10, 18, 29, 33, 46, 48, 52, 55, 61, 62, 63, 69, 74, 82, 92, 94, 98):
            finish = right.start - 110
            full = room > 600 and bar not in (48, 62)
            # The long cello replies make room for slow breaths.
            # Spread those draws across the rest. Take the shorter
            # breaths through open corners before the next attack.
            duration = {29: 1480, 48: 1040, 62: 1030, 94: 1510}.get(bar, 920 if full else 490)
            length = min(duration, room - 215)
            effort = {10: 155, 18: 134, 29: 165, 46: 164, 48: 122, 61: 153,
                      62: 145, 63: 145, 74: 178, 82: 144, 94: 141}.get(bar, 118)
            # In exposed rests draw through the corners, keeping the
            # round embouchure. Open farther to replenish in the long
            # rests. The gap unit here is a 3 mm opening on either side.
            lips = {18: 2.18, 46: 1.84, 48: 2.41, 61: 2.46, 63: 1.55,
                    82: 2.10, 92: 2.64}.get(bar, 4.92 if full else 3.72)
            breaths.append((finish - length, finish, effort, lips))
    j = 0
    for t, (count, ports, *rest) in enumerate(gestures(times, notes, start=start, end=end), start):
        while j < len(breaths) and t >= breaths[j][1]:
            j += 1
        area, suction, release = 0., 0, 0.
        if j < len(breaths) and t >= breaths[j][0]:
            first, last, strength, opening = breaths[j]
            phase = (t - first) / (last - first)
            draw = ease(phase / 0.245) * ease((1 - phase) / 0.32)
            draw *= 1 - 0.055 * ease((phase - 0.27) / 0.47)
            # Keep a broad inlet while the muscles let go.
            area = round(opening * draw**0.38, 5)
            suction = round(strength * draw)
            release = ease(phase / 0.25) * ease((1 - phase) / 0.50)
        relax = (0.0021, 0.0017, 0.0012, 0.0026, 0.0018, 0.0011, 0.001, 0.0013, 0., 0.)
        raised = [round(h * release, 7) if release else 0 for h in relax]
        yield count, ports | (4 if vent else 0), *rest, suction, area, *raised


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--vent", action="store_true", help="hold the A speaker open")
    action.add_argument("--score", action="store_true", help="export the recital clock for the web player")
    options = cli.parse_args()
    if options.score:
        times, notes = reading()
        print(json.dumps({
            "duration": END - LEAD,
            "bars": [[key, ticks[0] - LEAD] for key, ticks in times.items()],
            "part": notation(times),
            "notes": [[n.start - LEAD, n.stop - LEAD, n.midi, int(n.joined), int(n.short)] for n in notes],
            "keys": {key: list(vars(f).values()) for key, f in chart().items()},
        }, separators=(",", ":")))
    else:
        for line in commands(perform(options.vent)):
            print(line)
