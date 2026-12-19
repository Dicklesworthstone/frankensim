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


def schedule(soaked=False):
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
            if soaked and j == 2 and bar == 54 and beginning:
                # Carry the last D into the B without taking a breath.
                # Give that time back to the twelve sixteenths of bar 53.
                # The next downbeat stays in place for every player.
                extra = round(breath * RATE / 12)
                for step, note in enumerate(notes[-12:]):
                    assert note[3:5] == [53, 2]
                    note[0] += step * extra
                    note[1] += extra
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
            if soaked and prior == 64 and midi == 65 and not breath:
                # Carry the lower mode through the E–F turn without a tongue stop.
                joined = True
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


def soaked_stiffness_ratio():
    """Static change felt by the player at the same lip position."""
    blade = ROOT / "data/instruments/geometry/oboe-conservatoire-loree-authored-v1/reed-blade-derivation.tsv"
    stock = ROOT / "data/matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/properties.tsv"
    with blade.open() as source:
        next(source)
        values = {r["parameter"]: r for r in csv.DictReader(source, delimiter="\t")}
    with stock.open() as source:
        [wet] = [r for r in csv.reader(source, delimiter="\t") if r[:2] == ["scalar", "e-l-untreated-wet"]]
    assert wet[5] == values["E_L_wet"]["unit"] == "Pa"
    bend, arch = [float(values[key]["value"]) for key in ("k_bend_single", "k_shell_single")]
    return (bend * float(wet[4]) / float(values["E_L_wet"]["value"]) + arch) / (bend + arch)


def gestures(notes, seconds, cantabile=False, soaked=False, *, bass_reply=False):
    if bass_reply and not soaked:
        raise ValueError("The bass reply uses the soaked reed and its opening fingerings")
    result = []
    clock = 0
    track = list(events(notes))
    cantabile = cantabile or soaked
    stiffness = soaked_stiffness_ratio() if soaked else 1
    compliance = unloaded_compliance() / stiffness if soaked else 0
    # Open-pad masks and the fraction of static closure the player aims
    # to use. The vibrating gap is still solved, including contact.
    low = {
        64: (7667712, 0.43),
        65: (7634944, 0.46),
        67: (7696384, 0.43),
        68: (7698432, 0.445),
        69: (7697408, 0.46),
        71: (7697536, 0.44),
        72: (7697600, 0.44),
    } if soaked else {}
    opening_per_pa = unloaded_compliance() / 0.46 if cantabile else 0
    shading = {63: " 17 0.61", 64: " 16 0.586"}
    if soaked:
        # Leave the bell vent open and shade hole 17 only after E speaks.
        shading[64] = " 16 0.70"
    elif not cantabile:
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
        p *= power
        if soaked:
            if m < 75:
                p *= stiffness
            if m == 73:
                # Open the side G sharp key under the C sharp fingering.
                k |= 1 << 11
            if m == 76:
                # Vent E through the low C sharp key as well. This gives
                # the upper voice room to carry over the bass in a slur.
                k |= 1 << 19
                p *= 0.98
                z += 0.06
            if 77 <= m <= 84:
                p *= 1.03
                gap *= 0.98
                z += 0.10
            if m == 84:
                # Use the second octave C fingering with the side
                # G sharp key open, instead of venting through hole 6.
                k = 7699649
            if m == 93:
                # Fork high A on the B fingering. Open the C vent (7)
                # with the lower octave vent (3) to break the low mode,
                # and vent the lower joint through low C sharp as on E.
                k, gap = 7693508 | (1 << 19), 171
            if m in low:
                k, fraction = low[m]
                if m == 69:
                    # Fork the low A with hole 17 closed.
                    k &= ~(1 << 16)
                if m == 67 and track[i][1] >= 0.4 * RATE:
                    # Hold the low B key down on sustained Gs. The short
                    # figures use the straight fingering and a firmer lip.
                    k &= ~(1 << 20)
                if m == 68:
                    p = 6200
                if m in (71, 72):
                    p = min(p, 5400 if m == 71 else 5200)
                gap, z = compliance * p / fraction, 0
        return k, p, gap, z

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
        yield_lips = cantabile and m not in low and (m in (69, 70) or (m == 72 and span > 0.4))
        if yield_lips:
            g, z = opening_per_pa * round(p), 0
        end = t + d
        rest = i + 1 == len(track) or track[i + 1][0] > end
        rising = soaked and not rest and track[i + 1][2] - m >= 4
        stop = end if rest else end - lead(i + 1)
        lead_frames = lead(i)
        touch = 0.70 if lead_frames == 6000 or m <= 65 else 0.44 if j in (2, 4) else 0.22
        if m in (65, 67) and j == 2:
            touch = 0.70
        if soaked and m == 68:
            touch = 0.22
        short_sharp = soaked and m == 66 and span < 0.5
        if short_sharp:
            touch = 0.70
        fermata = cantabile and m == 93
        if fermata:
            touch, z = 0.34, 2.23 if soaked else 2.10

        attack_pressure = 0

        def deliver(frame, pressure, height, support, tongue, shade=""):
            nonlocal attack_pressure
            if soaked and m == 88:
                # Advance the lip clamp on high E and keep enough wind
                # for the leap. The existing breath release still applies.
                pressure *= 1.10
                height *= 0.96
                support += 0.30
            elif soaked and pressure and m <= 84:
                # Breath continues across fingers. The jaw follows a
                # little later. Let the long notes develop on their own
                # breath without a fresh accent at every pulse.
                sec = clock / RATE
                phase = math.tau * (5.1 * sec + 0.22 * math.sin(sec * 3))
                swell = 0.018 * math.sin(math.tau * (sec * 0.36 - 0.15 * math.cos(sec * 0.75)))
                depth = max(0, min(1, ((clock - t) / RATE - 0.25) / 0.45))
                if m not in (65, 69, 71, 72):
                    depth = 0
                if m == 69:
                    # Use one breath pulse on A. The jaw follows that same
                    # pulse, with a smaller, slightly later movement. A
                    # second note-local oscillation can repeatedly throw
                    # the blades into and out of beating on sustained As.
                    pulse = (0.009 + 0.009 * depth) * math.sin(phase)
                    # On a held A, gradually roll the lip forward on
                    # the stronger part of that pulse, easing off before
                    # the next attack or breath.
                    roll = max(0, min(1, (clock - t) / (0.55 * RATE), (end - clock) / (0.34 * RATE)))
                    roll *= math.sin(phase)
                    support = max(0, support + 0.02 + 0.07 * roll)
                    pressure *= (1 + swell + pulse) * (1 + 0.03 * roll)
                    height *= (1 + swell + 0.75 * pulse - 0.003 * depth * math.cos(phase)) * (1 + 0.014 * roll)
                else:
                    pressure *= 1 + swell + (0.024 + 0.022 * depth) * math.sin(phase)
                    height *= 1 + swell + (0.009 + 0.036 * depth) * math.sin(phase + 0.35)
                if m in (69, 71, 72):
                    pressure *= 1.06
                    if m == 69:
                        height *= 1.015
                    else:
                        support += 0.06
                if m == 67:
                    if span < 0.4:
                        pressure *= 1.09
                        support += 0.05
                    else:
                        # Keep the two resonances locked as the breath
                        # eases. A wider slit permits a beating G here.
                        pressure *= 1.03
                        height *= 0.97
                if m == 68:
                    # Ease wind and jaw together once G sharp speaks.
                    age = min(1, max(0, (clock - t + lead_frames) / (0.060 * RATE)))
                    release = 1 - 0.08 * age**2 * (3 - 2 * age)
                    pressure *= 1.045 * release
                    height *= 0.97 * release
            if soaked and pressure:
                if m == 63:
                    # Leave the blades further apart on low E flat.
                    pressure *= 1.10
                    height *= 1.05
                    support += 0.03
                elif m == 66:
                    # Short F sharps overblow with the same breath and
                    # lip aperture needed to sustain a long slur.
                    pressure *= 1.14 * (0.97 if short_sharp else 1)
                    height *= 0.96 * (1.02 if short_sharp else 1)
                    support += 0.13
                elif m == 73:
                    pressure *= 1.07
                    # Carry the quarter-note C sharps over the bass in
                    # the Bourrée. Pinching instead can extinguish the
                    # note before the player takes the next breath.
                    if j == 4 and span >= 0.25:
                        pressure *= 1.04
                    support += 0.095
                elif m == 74:
                    # Hold the breath through the half-hole change. This
                    # helps D speak after a slurred E or a leap from G.
                    pressure *= 1.05
                elif m == 82:
                    # Carry the short B flat over the descending leap.
                    pressure *= 1.13
                    height *= 0.92
                    support += 0.08
                elif m == 83 and i and track[i - 1][2] <= 74:
                    # A short B after a low note needs a narrower gap
                    # while the air column is changing register.
                    pressure *= 1.08
                    height *= 0.93
                    support += 0.04
                elif m == 84 and (not i or track[i - 1][2] > 74):
                    pressure *= 0.97
                    height *= 1.02
                    support -= 0.045
                elif m == 85:
                    pressure *= 1.08
                    height *= 0.95
                    support += 0.58
                elif m == 86:
                    pressure *= 1.10
                    support += 0.18
                elif m == 87:
                    # The high D sharp can start on the lower C resonance
                    # after the leap. Roll the lip forward as on high E
                    # and sustain the wind through the change of register.
                    pressure *= 1.08
                    height *= 0.96
                    support += 0.62
                if j == 2 and b in (53, 54, 55) and m in (79, 81, 84):
                    # Keep the upper voice singing over the detached bass.
                    # As the wind eases before the leap down, close the jaw
                    # by half the fractional fall from the attack pressure.
                    # Use the command only, never the measured pressure.
                    if not attack_pressure:
                        attack_pressure = pressure
                    fall = max(0, attack_pressure - pressure)
                    height *= 1 - 0.5 * fall / attack_pressure
                    # Keep some wind under each descent until the key
                    # change. An early release can silence the upper note.
                    pressure += 0.3 * fall
                if rising:
                    # Prepare lip support over the last 50 ms of a leap.
                    # The fingers still move on their own clock. The lip
                    # actuator limits the actual speed of the change.
                    remaining = (end - clock) / RATE
                    advance = max(0, 1 - remaining / 0.050)
                    support += 1.3 * advance * max(0, other[3] - support)
                    if j == 1 and b == 1 and m == 76 and track[i + 1][2] == 81 and advance:
                        # Slur the two opening E–A fourths. Moving the lip
                        # all the way before the fingers kills the E early.
                        # Stay halfway back toward its light support while
                        # bringing the breath up under the change.
                        support = 0.5 * (support + 0.08)
                        pressure += 1200 * advance
            pads = k
            if soaked and j == 1 and i:
                previous = track[i - 1][2]
                age = (clock - t) / RATE
                if m == 69 and previous == 76:
                    # Vent both B-flat holes through the tongue release.
                    # The keys take another 10 ms to travel to their seats.
                    if age < 0.015:
                        pads |= (1 << 8) | (1 << 9)
                    ease = 0.85 if age < 0.015 else 1
                    if bass_reply and b in (1, 2):
                        # Let the wind return over 75 ms as the jaw opens.
                        # The second A answers more quietly.
                        u = min(1, max(0, (age - 0.015) / 0.075))
                        level = 0.90 if b == 1 else 0.865
                        ease = 0.833 + (level - 0.833) * u * u * (3 - 2 * u)
                    pressure *= ease
                    height *= ease
                if bass_reply and b in (2, 3) and m == 68 and previous == 77:
                    # On the descent from F5, briefly leave holes 9–11
                    # open above the G-sharp key to break the upper mode.
                    if age < 0.015:
                        pads |= (1 << 8) | (1 << 9) | (1 << 10)
                    pressure *= 0.85
                    height *= 0.85
            if soaked and j == 3 and b == 32 and m >= 80:
                # Echo the high phrase over a different bass. Bring the
                # jaw in with the wind so the high D still speaks.
                pressure *= 0.79
                height *= 0.79
            if soaked and j == 4 and b in (41, 42):
                # Echo the preceding descent. Back off the wind and close
                # the jaw together, keeping more support under the bass.
                piano = 0.88 if m in (67, 69) else 0.755
                pressure *= piano
                height *= piano
                if m == 83 and track[i - 1][2] == 67:
                    support -= 0.08
                    height *= 1.02
                if not rest and 0 < end - clock <= 0.039 * RATE:
                    _, _, _, next_bar, _, slurred = track[i + 1]
                    if not slurred and next_bar in (41, 42):
                        tongue = 0.32
            until(frame, pads, pressure, height, support, tongue, shade)

        if t - lead_frames > clock:
            until(t - lead_frames, k, 0, g, z, 0)
        other = position(i + 1) if not rest else None
        deliver(t, p, g, z, 0 if join else touch)
        # Shape a pressure arch across the sustain and let vibrato grow from it.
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
            if soaked and m == 69:
                # Keep only the phrase and the release here. The vibrato
                # lives on the continuous player clock in deliver().
                target = p * (1 + 0.018 * math.cos(math.pi * v))
            elif singing:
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
            if m in low:
                fraction = low[m][1]
                if m == 68:
                    # Start with a supported entrance and let the wind
                    # subside as the lips give way on a held G sharp.
                    relax = max(0, min(1, ((f - t) / RATE - 0.15) / 0.18))
                    target = p - 710 * relax
                    fraction += 0.015 * relax
                elif m in (71, 72):
                    target = min(target, 5400 if m == 71 else 5200)
            if rest:
                target *= min(1, (end - f) / min(0.31 * RATE, d * 0.4))
            else:
                dp = 0 if j == 3 and m == 65 and span > 0.43 else other[1] - target
                ahead = max(0.024, abs(dp) / (29000 if dp < 0 else 79000))
                if rising and dp > 0:
                    # Anticipating the whole rise under the low fingering
                    # drives the blades into contact before the key moves.
                    dp *= 0.5
                target += dp * max(0, 1 - (end - f) / (RATE * ahead))
            if m in low:
                # Stop following the wind as the player takes a breath.
                opening = compliance * max(target, 0.70 * p) / fraction
                z = 0
                if m == 65:
                    z = 0.04 * (1 + 0.5 * pulse)
                    opening *= 1 - 0.55 * z
                elif m in (71, 72) and span > 0.4:
                    opening *= 1 - 0.018 * pulse
            elif yield_lips:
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
                lip_roll = 0.44 * roll if soaked else roll
                z = support + 0.37 * lip_roll
                opening = (g if soaked else FINGER[m][2]) * (1 + 0.09 * lip_roll)
                target = min(12000, target * (0.96 + 0.08 * roll))
                target *= 1 - 0.25 * max(0, min(1, (elapsed - 1.675) / 0.5))
            # Sound the low notes with the key clear, then shade the open
            # hole. Limit the actuator stroke, leaving travel to the solver.
            shade = ""
            if f - t > RATE * (0.021 if m == 64 and join else 0.075 if m == 64 else 0.045):
                shade = shading.get(m, "")
                if m == 71 and join and not soaked:
                    shade = " 7 0.75"
            deliver(min(stop, f + 240), target, opening, z, tongue, shade)
    until(seconds * RATE, k, 0, g, z, 0)
    return "".join(result).encode()


if __name__ == "__main__":
    modes = ("--cantabile", "--soaked", "--bass-reply")
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in modes):
        sys.exit("usage: oboe.py NEW_FOLDER [--cantabile|--soaked|--bass-reply]")
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=False)
    mode = sys.argv[2] if len(sys.argv) == 3 else None
    soaked = mode in ("--soaked", "--bass-reply")
    notes, dances, seconds = schedule(soaked=soaked)
    assert len(list(events(notes))) == 2109 + 2 * 8 + 3 * 2
    controls = gestures(notes, seconds, cantabile=bool(mode), soaked=soaked, bass_reply=mode == "--bass-reply")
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
