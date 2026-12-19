"""Lower the public-domain BWV 1013 to physical gestures for the native voice."""

import csv
import json
import math
import sys
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCORE = ROOT / "data/instruments/phrases/bwv1013.tsv"
REED = ROOT / "data/instruments/descriptions/oboe/description-conservatoire-v1.tsv"
RATE = 48_000

# Rehearsal card by concert MIDI number. Each entry is open-pad bits,
# breath pressure (Pa), unloaded slit (µm) and lip support. Pressures
# start from Ob2's mf to ff arpeggios. The valve's own oscillation and
# register under repeated change of keys govern the final fingering.
FINGER = {
    62: (8126464, 5467, 272, 0.22),
    63: (7733248, 5040, 282, 0),
    64: (3473408, 6400, 368, 0),
    65: (7667712, 5366, 282, 0),
    66: (7675904, 4940, 284, 0),
    67: (7725056, 5766, 265, 0.33),
    68: (7694336, 5899, 287, 0.22),
    69: (7681024, 5971, 297, 0.22),
    70: (7698176, 6243, 274, 0.33),
    71: (7696512, 6040, 329, 0),
    72: (7697792, 6310, 293, 0.33),
    73: (7697856, 6413, 295, 0.33),
    74: (7602208, 6100, 330, 0),
    75: (7602180, 6466, 288, 0),
    76: (7667716, 6923, 379, 0),
    77: (7405572, 7946, 319, 0.33),
    78: (7438340, 8707, 337, 0.66),
    79: (7696388, 8309, 405, 0.33),
    80: (7698436, 8491, 391, 0.33),
    81: (7697409, 8672, 391, 0.33),
    82: (7698441, 8854, 355, 0.33),
    83: (7693441, 9363, 374, 0.66),
    84: (7698465, 9242, 337, 0.66),
    85: (7698052, 9745, 246, 1),
    86: (7697489, 9615, 292, 1),
    87: (7692833, 10100, 244, 1),
    88: (7696436, 10200, 248, 1),
    93: (7696388, 11400, 157, 2.25),
}
DANCES = [("Allemande", 4), ("Corrente", 3), ("Sarabande", 3), ("Bourrée Angloise", 2)]

# Tempo and support marks at the beginning of numbered bars. Lightness in the
# middle of repeated figures, breadth before cadences. Tempo is in quarters.
PLAN = {
    1: [
        (1, 67, 0.56),
        (3, 70, 0.35),
        (6, 65, 0.79),
        (8, 67, 0.40),
        (10, 66, 0.51),
        (13, 63, 0.67),
        (15, 70, 0.81),
        (17, 64, 0.35),
        (18, 69, 0.59),
        (20, 64, 0.48),
        (21, 50, 0.81),
        (22, 66, 0.32),
        (25, 65, 0.63),
        (27, 69, 0.38),
        (30, 72, 0.77),
        (32, 71, 0.51),
        (35, 66, 0.39),
        (37, 68, 0.82),
        (39, 63, 0.49),
        (41, 65, 0.42),
        (43, 72, 0.9),
        (44, 64, 0.71),
        (45, 60, 0.5),
        (46, 62, 0.78),
        (47, 65, 0.71),
    ],
    2: [
        (0, 109, 0.53),
        (2, 101, 0.8),
        (4, 96, 0.47),
        (5, 106, 0.24),
        (9, 108, 0.8),
        (11, 101, 0.34),
        (14, 102, 0.59),
        (17, 92, 0.87),
        (18, 106, 0.34),
        (21, 104, 0.65),
        (22, 84, 0.43),
        (23, 99, 0.56),
        (26, 94, 0.73),
        (29, 102, 0.28),
        (33, 96, 0.84),
        (35, 91, 0.48),
        (39, 99, 0.68),
        (42, 87, 0.39),
        (44, 91, 0.9),
        (47, 88, 0.36),
        (51, 94, 0.71),
        (53, 98, 0.54),
        (56, 94, 0.81),
        (57, 83, 0.55),
        (59, 95, 0.38),
        (61, 91, 0.72),
        (62, 75, 0.79),
    ],
    3: [
        (1, 54, 0.34),
        (3, 58, 0.66),
        (4, 50, 0.31),
        (5, 56, 0.29),
        (7, 62, 0.69),
        (10, 54, 0.55),
        (14, 59, 0.74),
        (16, 48, 0.41),
        (17, 56, 0.25),
        (20, 59, 0.56),
        (23, 62, 0.76),
        (26, 55, 0.42),
        (28, 56, 0.50),
        (30, 52, 0.76),
        (32, 58, 0.53),
        (34, 46, 0.35),
        (35, 51, 0.30),
        (38, 60, 0.65),
        (41, 56, 0.42),
        (44, 59, 0.63),
        (45, 52, 0.42),
        (46, 44, 0.29),
    ],
    4: [
        (0, 109, 0.64),
        (3, 104, 0.34),
        (6, 111, 0.81),
        (9, 109, 0.42),
        (12, 105, 0.61),
        (15, 111, 0.29),
        (20, 108, 0.82),
        (22, 99, 0.61),
        (24, 106, 0.33),
        (27, 102, 0.58),
        (30, 110, 0.41),
        (33, 107, 0.78),
        (34, 95, 0.32),
        (36, 104, 0.51),
        (39, 97, 0.31),
        (42, 107, 0.62),
        (46, 94, 0.81),
        (48, 92, 0.53),
        (50, 99, 0.25),
        (52, 103, 0.72),
        (56, 105, 0.39),
        (60, 98, 0.77),
        (63, 106, 0.49),
        (66, 101, 0.79),
        (69, 85, 0.74),
        (70, 66, 0.52),
    ],
}

# Places to release the breath, given as the incoming bar and seconds.
RESTS = {
    1: {
        5: 0.22,
        8: 0.38,
        10: 0.64,
        13: 0.29,
        17: 0.45,
        21: 0.37,
        22: 1.28,
        25: 0.18,
        27: 0.9,
        30: 0.77,
        32: 0.5,
        36: 0.21,
        39: 0.25,
        42: 0.62,
        45: 0.64,
    },
    2: {
        5: 0.63,
        11: 0.23,
        15: 0.14,
        18: 0.36,
        23: 1.18,
        27: 0.25,
        32: 0.18,
        35: 0.59,
        39: 0.21,
        43: 0.76,
        47: 0.32,
        51: 0.24,
        54: 0.24,
        58: 0.84,
        61: 0.2,
    },
    3: {
        5: 0.55,
        9: 0.29,
        12: 0.18,
        14: 0.13,
        17: 0.7,
        21: 0.22,
        24: 0.19,
        27: 0.41,
        29: 0.27,
        32: 0.23,
        35: 0.72,
        37: 0.20,
        41: 0.34,
        44: 0.19,
    },
    4: {
        5: 0.20,
        8: 0.16,
        15: 0.19,
        21: 0.21,
        25: 0.12,
        29: 0.19,
        35: 0.48,
        41: 0.27,
        47: 0.54,
        52: 0.15,
        57: 0.25,
        61: 0.27,
        65: 0.18,
        69: 0.27,
    },
}


def mark(dance, position, column):
    knots = PLAN[dance]
    for lo, hi in pairwise(knots):
        if position <= hi[0]:
            alpha = max(0, (position - lo[0]) / (hi[0] - lo[0]))
            return lo[column] + (hi[column] - lo[column]) * alpha
    return knots[-1][column]


def schedule():
    with SCORE.open() as data:
        score = list(csv.DictReader((s for s in data if not s.startswith("#")), delimiter="\t"))
    assert len(score) == 2117
    notes, dances = [], []
    cursor = 0.0
    for j, (name, meter) in enumerate(DANCES, 1):
        rows = [
            r
            for r in score
            if int(r["movement"]) == j and not (j == 1 and 72 <= float(r["start"]) < 76)
        ]
        dances.append([name, round(cursor * RATE)])
        cursor += 0.32
        for i, row in enumerate(rows):
            midi, bar = int(row["midi"]), int(row["bar"])
            beat = (float(row["start"]) - (0.5 if j in (2, 4) else 0)) % meter
            if not i and j == 1:
                cursor += 0.21
            beginning = not i or bar != notes[-1][3]
            breath = RESTS[j].get(bar, 0) if beginning else 0
            cursor += breath
            bpm = mark(j, bar + beat / meter, 1)
            length = float(row["duration"]) * 60 / bpm
            # Weight the bass of a broken chord and the second beat in a sarabande.
            shape = 1.10 if beat % 1 == 0 else 0.96
            if j == 3:
                shape = 1.12 if beat == 1 else 1.035 if beat == 0 else 0.96
            if j == 4:
                shape = 1.08 if beat == 0 else 0.98
            if j == 1 and midi <= 71 and i and notes[-1][2] - midi >= 7:
                shape *= 1.28
            if bar == 1 and j == 1:
                shape = [
                    1.98,
                    1.29,
                    0.81,
                    0.92,
                    0.85,
                    0.88,
                    1,
                    1.63,
                    1,
                    0.9,
                    0.84,
                    0.85,
                    0.85,
                    0.88,
                    0.93,
                ][i]
            if bar == 1 and j == 3 and beat == 0:
                shape = 1.65
            if len(rows) - i <= 8:
                shape *= 1 + 0.019 * (9 - len(rows) + i) ** 1.5
            if j == 1 and bar == 47 and beat == 1.75:
                shape = 3.38
            length *= shape
            if i == len(rows) - 1:
                length = [0, 2.43, 1.61, 3.34, 2.26][j]
            prior = notes[-1][2] if i else midi
            leap = abs(midi - prior)
            joined = (
                i
                and not breath
                and leap
                and (
                    row["slur"] == "1"
                    or (j == 1 and beat % 2 and (leap <= 5 or (bar <= 2 and leap <= 7)))
                    or (j == 2 and beat % 1 and leap <= 4)
                    or (j == 3 and beat and leap <= 5)
                    or (j == 4 and beat % 1 and leap <= 2 and beat < 1)
                )
            )
            if (midi <= 65 and prior > 65) or (j == 2 and 64 <= midi <= 67 and prior != midi):
                joined = False
            t = round(cursor * RATE)
            cursor += length
            notes.append([t, round(cursor * RATE) - t, midi, bar, j, bool(joined)])
        cursor += 3
    return notes, dances, math.ceil(cursor)


def events(notes):
    # upper auxiliary and count, Shapiro's trills and short upper mordents
    turns = {
        (2, 4, 80): (81, 9),
        (2, 10, 71): (72, 9),
        (3, 6, 76): (77, 3),
        (3, 8, 74): (76, 3),
        (3, 36, 76): (77, 3),
    }
    previous_bar = None
    for t, d, m, b, j, join in notes:
        sign = turns.get((j, b, m))
        # Both Corrente trills sit on the downbeat. The same pitch
        # returns as an unmarked sixteenth later in each bar.
        if j == 2 and previous_bar == (j, b):
            sign = None
        previous_bar = j, b
        if not sign:
            yield t, d, m, b, j, join
            continue
        high, n = sign
        tr = min(0.102 * RATE, d / (n + 1))
        for r in range(n):
            start = round(t + r * tr)
            end = round(t + (r + 1) * tr) if r < n - 1 else t + d
            yield start, end - start, high if r % 2 else m, b, j, bool(r or join)


def unloaded_compliance():
    """Reference lip load, micrometres of static closure per pascal."""
    with REED.open() as source:
        next(source)  # description format
        rows = {row["key"]: row for row in csv.DictReader(source, delimiter="\t")}
    gap = rows["reed.rest_opening_m"]
    pressure = rows["reed.closing_pressure_pa"]
    assert gap["unit"] == "m" and pressure["unit"] == "Pa"
    return 1e6 * float(gap["value"]) / float(pressure["value"])


def gestures(notes, seconds, cantabile=False):
    result = []
    clock = 0
    track = list(events(notes))
    opening_per_pa = unloaded_compliance() / 0.46 if cantabile else 0
    shading = {63: " 17 0.61", 64: " 16 0.586"}
    if not cantabile:
        shading.update({62: " 18 0.55", 70: " 8 0.53"})

    def until(t, k, p, g, u, f, shade=""):
        nonlocal clock
        assert t >= clock
        if t > clock:
            result.append(
                f"{t - clock} {k} {round(max(0, min(12000, p)))} {g * 1e-6:.9f} {f:.5f} {u:.5f}{shade}\n"
            )
        clock = t

    def position(i):
        _, _, m, b, j, _ = track[i]
        k, p, g, z = FINGER[m]
        # In the Corrente the tongue cuts across G to reach F. Give
        # the blades room to reopen before that upper mode takes over.
        if m == 65 and j == 2:
            g = 300
        if m == 68 and j == 2 and not track[i][5]:
            k, p, g, z = 7682048, 5899, 293, 0.22
        if m == 67 and j == 2:
            k, p, g, z = 7725056, 6030, 353, 0
        if m == 70:
            k, p, g, z = 7698176, 6010, 303, 0.20
        if m == 71 and track[i][5]:
            k, p, g, z = 7689344, 6040, 330, 0
        if cantabile:
            # Leave hole 19 clear on the normal low D fingering. On
            # B-flat use the fork without hole 10, leaving 9 fully open.
            if m == 62:
                k, z = 7602176, 0
            if m == 70:
                k = 7697664
            if m == 76 and j in (1, 3):
                g += 12
        arc = mark(j, b, 2) - 0.5
        power = 1 + 0.20 * arc
        gap = 296 if cantabile and m == 62 else g * (1 + 0.13 * arc)
        return k, p * power, gap, z

    def lead(i):
        t, _, m, _, _, joined = track[i]
        if not i or t > track[i - 1][0] + track[i - 1][1]:
            return 6000
        return round(RATE * (0.005 if joined else 0.012 if m > 73 else 0.030 if m <= 65 else 0.020))

    for i, (t, d, m, b, j, join) in enumerate(track):
        k, p, g, z = position(i)
        span = d / RATE
        # On A, B-flat and sustained C the old lip motion excited competing
        # registers. The player aims for 46% of static closure under the
        # applied wind. No feedback from the sounding note.
        yield_lips = cantabile and (m in (69, 70) or (m == 72 and span > 0.4))
        if yield_lips:
            g, z = opening_per_pa * round(p), 0
        end = t + d
        rest = i + 1 == len(track) or track[i + 1][0] > end
        stop = end if rest else end - lead(i + 1)
        lead_frames = lead(i)
        touch = 0.70 if lead_frames == 6000 or m <= 65 else 0.44 if j in (2, 4) else 0.22
        if m in (65, 67) and j == 2:
            touch = 0.70
        fermata = cantabile and m == 93
        if fermata:
            touch, z = 0.34, 2.10
        if t - lead_frames > clock:
            until(t - lead_frames, k, 0, g, z, 0)
        until(t, k, p, g, z, 0 if join else touch)
        # Shape a pressure arch across the sustain and let vibrato grow from it.
        other = position(i + 1) if not rest else None
        singing = cantabile and j in (1, 3) and span > 0.4 and m in (69, 76, 88, 93)
        prepare_leap = cantabile and m == 88 and not rest and track[i + 1][2] == 93
        support = z
        for f in range(t, stop, 240):
            v = (f - t) / d
            cycles = (4.85 + 0.36 * v) * (f - t) / RATE
            if singing:
                # Carry the breath pulse across finger changes. Let its rate
                # drift with the phrase rather than retriggering at each key.
                sec = f / RATE
                cycles = 5 * sec - 0.12 * math.cos(math.tau * sec / 2.7)
            pulse = (
                math.sin(math.tau * cycles)
                * math.sin(math.pi * v) ** 0.7
                * min(1, span * 1.6)
            )
            target = p * (1 + 0.018 * math.cos(math.pi * v) + 0.025 * pulse)
            opening = g * (1 + 0.008 * math.cos(math.pi * v) - 0.006 * pulse)
            arch = math.sin(math.pi * v)
            # Sustain high slurs across finger changes. A separate breath
            # arch on tongued notes lends weight to the beginning of a group.
            if m >= 75:
                pressure = 0.08 if not join else 0.05
                target *= 1 + pressure * (arch - 0.58) + 0.022 * pulse
                opening *= 1 - 0.017 * arch + 0.014 * pulse
            # Lean into the second beat. Relax wind and embouchure
            # together on the retreat from the Sarabande's long F.
            if span > 0.43 and j == 3 and (m == 65 or (m == 69 and not cantabile)):
                swell = math.sin(math.pi * (v**0.8))
                scale = 1 - 0.12 * v + 0.05 * swell if m > 66 else 0.92 - 0.18 * v + 0.075 * swell
                target *= scale
                opening *= scale
                if m == 65:
                    z = 0.10 * swell
                    target *= 1 - 0.011 * pulse
            # On a long tone the lips move with the wind. Return to the
            # note's load at each zero crossing without accumulating a drift.
            if singing:
                # The lips yield slightly as the breath rises. Opening and
                # support are separately slew-limited in the native voice.
                depth = 1 if m >= 88 else 0.55
                z = max(0, support - 0.16 * depth * pulse)
                target *= 1 + 0.012 * depth * pulse
                opening *= 1 + 0.025 * depth * pulse
            elif span > 0.4:
                depth = 1 if m in (69, 88, 93) else 0.4
                if m != 65:
                    z = max(0, min(2.5, support + 0.12 * depth * pulse))
                target *= 1 + 0.035 * depth * pulse
                opening *= 1 - 0.05 * depth * pulse
            if rest:
                target *= min(1, (end - f) / min(0.31 * RATE, d * 0.4))
            else:
                dp = 0 if j == 3 and m == 65 and span > 0.43 else other[1] - target
                ahead = max(0.024, abs(dp) / (29000 if dp < 0 else 79000))
                target += dp * max(0, 1 - (end - f) / (RATE * ahead))
            if yield_lips:
                # Yield with the breath pulse, but stop closing the jaw
                # when the air falls away at the end of the phrase.
                opening = opening_per_pa * round(max(target, 0.85 * p))
                z = 0
            elif cantabile and m == 62:
                opening, z = g, 0
            tongue = 0
            if prepare_leap:
                # Let go of the high E before the final leap in the Allemande.
                target *= 1 - 0.24 * max(0, min(1, (0.155 - (end - f) / RATE) / 0.14))
            if fermata:
                # Park leaves daylight between E and A. Hold the reed with
                # the tongue, then roll the lip forward as the breath rises.
                # This modulates the player's input, never the bore pressure.
                elapsed = (f - t) / RATE
                tongue = touch if elapsed < 0.16 else 0
                envelope = min(elapsed / 0.75, 1, (span - elapsed) / 0.5)
                roll = math.sin(math.tau * (4.6 + 0.21 * elapsed) * elapsed) * envelope
                z = 2.1 + 0.37 * roll
                opening = FINGER[m][2] * (1 + 0.09 * roll)
                target = min(12000, target * (0.96 + 0.08 * roll))
                target *= 1 - 0.25 * max(0, min(1, (elapsed - 1.675) / 0.5))
            # Sound the low notes with the key clear, then shade the open
            # hole. Limit the actuator stroke, leaving travel to the solver.
            shade = ""
            if f - t > RATE * (0.021 if m == 64 and join else 0.075 if m == 64 else 0.045):
                shade = shading.get(m, "")
                if m == 71 and join:
                    shade = " 7 0.75"
            until(min(stop, f + 240), k, target, opening, z, tongue, shade)
    until(seconds * RATE, k, 0, g, z, 0)
    return "".join(result).encode()


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--cantabile"):
        sys.exit("usage: oboe.py NEW_FOLDER [--cantabile]")
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    notes, dances, seconds = schedule()
    assert len(list(events(notes))) == 2109 + 2 * 8 + 3 * 2
    controls = gestures(notes, seconds, cantabile=len(sys.argv) == 3)
    (folder / "gestures").write_bytes(controls)
    (folder / "score.json").write_text(
        json.dumps(
            {
                "notes": notes,
                "dances": dances,
                "seconds": seconds,
                "score": sha256(SCORE.read_bytes()).hexdigest(),
                "controls": sha256(controls).hexdigest(),
            },
            separators=(",", ":"),
        )
    )
    print(len(notes), seconds, dances)
