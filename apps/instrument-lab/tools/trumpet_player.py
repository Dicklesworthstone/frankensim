#!/usr/bin/env python3
"""The declared trumpeter: a list of notes becomes orders to a body.

    trumpet_player.py NOTES.tsv ORDERS.f64 [--seconds 80.6] [--metal gold]

NOTES is data/instruments/phrases/trumpet-voluntary.tsv, whose columns the note
beside it explains. ORDERS receives rows of 13 little-endian doubles for
`Stream::order` of crates/fs-valve-column-live: how many frames the row lasts,
the breath asked of the lungs (Pa, negative to draw breath), tongue, nose,
glottis, the lips' mass, stiffness and rest, and which pistons are wanted down.
tools/trumpet-solve.mjs plays them.

Nothing here moves a body or hears the result. Lungs, jaw, tongue and fingers
follow the orders by their own muscles and masses, in fs-biomech, and pitch,
tone and loudness come out of the lips and the tube. The numbers below are the
player's habits. Each says where it comes from: a measurement, or a choice made
by the solved notes themselves or by listening.
"""

import argparse
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfilt

FRAMES = 48            # audio frames in a millisecond
STRIDE = 12            # frames between two steps of the body
WIDTH = 13             # numbers in a row of orders

SEMITONE = dict(C=0, Db=1, D=2, Eb=3, E=4, F=5, Gb=6, G=7, Ab=8, A=9, Bb=10, B=11)

# Note: valves, harmonic of the tube, the lips' own frequency over the note's
# (chosen within 5 % so that the note speaks at once over the widest range of
# breath). A prime marks another fingering: D5 beside a high F, and the B flat
# of a turn between two C's, where one harmonic serves all the notes.
CHART = {
    "F4": ("", 3, 1.02), "A4": ("2", 4, 0.95), "Bb4": ("", 4, 0.98),
    "C5": ("1", 5, 1.00), "D5": ("", 5, 1.01), "Eb5": ("1", 6, 0.98),
    "E5": ("2", 6, 0.99), "F5": ("", 6, 1.00), "G5": ("12", 8, 0.99),
    "D5'": ("12", 6, 0.97), "Bb4'": ("23", 5, 0.95),
}

# --- Breath -----------------------------------------------------------------
# Pa for each hertz of a note of strength 0. Breath in proportion to pitch is
# what Fletcher and Tarnopolsky (1999) measured on trumpeters. How much was chosen
# by listening from the player's side, for the call that opens the piece and for
# the tune after it. The call is played with lighter lips (LIGHT, below), which
# are as loud with less breath: it was heard at 11.7, 12.9 and 14, the tune at
# 17.5, 19.25 and 21.
EFFORT, CALL_ENDS = (12.9, 19.25), 6.3
# Over or under that rule, for the level of an anechoic trumpet (University of
# Iowa) at the solved bell: .34 dB more for each semitone at one written dynamic.
EVEN = {
    "F4": 1.22, "A4": 0.96, "Bb4": 0.915, "Bb4'": 0.915, "Eb5": 0.975,
    "E5": 1.02, "F5": 0.965,
}
# The list's dB: harmonics 3 to 10 of the solved note grew by this many dB for
# one dB of breath at 13 Pa for each hertz, where the list was begun. At today's
# breath they grow by 1.8 to 3.1, so a step in the list is about half of one in
# the sound. The list was read against the solved sound again since.
STEP = {
    "F4": 4.5, "A4": 3.0, "Bb4": 5.5, "Bb4'": 6.4, "C5": 4.25, "D5": 4.25,
    "D5'": 5.0, "Eb5": 5.0, "E5": 5.1, "F5": 5.6, "G5": 6.0,
}
# The push as the tongue lets go, a part of the breath, and s until it is
# spent: up to E flat 5, at F5, and for G5 the time alone. Without one the high
# notes speak 75 ms late.
PUSH = (0.35, 0.04), (0.70, 0.035)
PUSH_TOP_S = 0.06
# A short tongued note: the part of the breath that is still to come at its
# onset, in the call and in the tune, and s until it is there. In the tune's
# short notes the recording's highest harmonics grow for some 16 ms; with .03
# ours were full after 9. Then it spends its weight: the breath falls by this
# part from s after the onset to the end (both read off the recording).
OPEN = (0.03, 0.10), 0.03
FADE = (0.14, 0.02)
# A held one opens this many dB under its later level where the list says
# nothing, and is full after this many s. Asking for x dB gives -1.07 + .45 x.
BLOOM, FULL = 1.9, 0.08
ASK = (1.07, 0.45)
# It leans on the breath early: part of it, s after the onset, width in s.
LEAN = (0.036, 0.12, 0.10)
HELD = 0.45                # s from which a note counts as held
# Letting go: the breath falls over this part of the note, but over at most
# this many s (the second where the list holds the note's swell), and is gone
# this many s after the written end.
LET, LET_S, LET_READ_S, GONE_S = 0.40, 0.22, 0.16, 0.060
# s of silence from which the breath and not the tongue ends a note, unless the
# list says shut=1, and s from which the player draws breath: with this suction
# in Pa in a hurry, and with less of it where there is a second for it.
BREATH_ENDS, BREATHE, DRAW, CALM = 0.10, 0.28, 2200.0, 990.0
# s of a rest long enough to breathe through the nose, and s in which the last
# full breath before the entry is taken.
LONG, LAST_BREATH = 3.0, 1.1

# --- Tongue -----------------------------------------------------------------
# s between the tongue's release and the sound: a player times the sound.
AHEAD = {
    "F4": 0.027, "A4": 0.018, "Bb4": 0.023, "Bb4'": 0.022, "C5": 0.017,
    "D5": 0.017, "D5'": 0.017, "Eb5": 0.025, "E5": 0.027, "F5": 0.027, "G5": 0.029,
}
SPEAK = 0.024
# s the tongue stays up before a note 0, 1 or more harmonics away, so that the
# tube forgets the last one.
HUSH = (0.012, 0.040, 0.060)
# A stroke, in s: how long it is told to take to shut and to let go; from the
# order until it seals the breath in, and until it touches, which is enough where
# the breath goes on; how long before a note's end it starts up, and at the
# latest before the next release, more before the same note again; and how much
# later than the list says it lets go.
# The tip moves 5.5 mm. In MRI films the tips of accomplished horn players move
# at about 25 cm/s, some 15 mm in 60 ms (Iltis and others 2015), and in speech a
# "t" lets go at 10 to 16 cm/s (Isaieva and others 2020).
PLAIN = dict(shut=0.022, go=0.024, seal=0.031, touch=0.023, up=0.0195, same=0.051, other=0.037, late=0.0)
# With it the opening call and the lyrical verse were put behind the same notes
# struck harder. There the tip takes 12 ms, 46 cm/s, which is faster than those
# films show: a choice made by listening. In the verse it lets go more softly.
CALL = dict(shut=0.012, go=0.012, seal=0.021, touch=0.013, up=0.0145, same=0.041, other=0.027, late=0.0045)
OPENING, VERSE = (0.0, 7.2), (40.5, 50.6)
DAH = 0.020

# --- Lips -------------------------------------------------------------------
GLOTTIS = 8e-5             # m^2, half closed, as trained players hold it (Mukai 1992)
# kg, the moving part of both lips at B flat 4. It falls as one over the pitch
# (Adachi and Sato 1996): the lips roll in to climb.
LIP = 1.7e-4
# Half the gap at rest at D5, m, going as one over frequency to the power 1.5;
# and how far the lips reach into the cup at F4 and for each semitone more.
GAP = 4.5e-5
REACH = (1.0e-3, 1.29e-4)


class Lips(NamedTuple):
    mass: float            # part of LIP that moves
    own: float             # the lips' own frequency over the note's
    even: float            # breath over EFFORT's, as in EVEN
    step: float            # as in STEP
    bend: float            # as in BEND
    follow: float          # as in FOLLOW
    push: float            # part of PUSH
    gap: float = 1.0       # part of GAP's rule
    reach: float = 1.0     # part of REACH's rule


# The tune's low F is played with lips that rest farther apart, and reach
# farther into the cup, than the rules of GAP and REACH say. On the solved
# trumpet that brings its steady tone nearer to a trumpet recorded in a dead room
# (University of Iowa). Five other notes were tried so and did not gain. That the
# low F is played so was chosen by listening.
WIDE = {"F4": (2.0, 1.3)}
# With LIP's rule alone some of the tune's notes are duller than the notes beside
# them and some brighter, set against the same notes of that trumpet at its
# loudest (harmonics 9 to 18, less what all of them have in common). So a note of
# the tune has this part of the rule. The amounts are fitted to that recording.
HEFT = {"F4": 1.13, "D5": 0.85, "Eb5": 1.12, "E5": 1.10, "F5": 0.92}
# In the call about a third of that mass moves: .06 g at B flat 4, what a strip 7
# mm wide, 2 mm tall and 2 mm thick from each lip weighs. The rows were found on
# the solved trumpet alone, as the tune's were: each note in tune, and about as
# loud as heavier lips make it with 20 Pa for each hertz. Lips as light as these
# speak without a push of breath. That the call has them and the tune has not was
# chosen by listening. Light lips play the low F a third of a semitone flat, so
# it keeps the others, with 26.9 Pa for each hertz and their push.
LIGHT = {
    "F4": Lips(1.0, 1.02, 2.0855, 4.5, 1.98, -0.87, 1.0),
    "Bb4": Lips(0.35, 1.0269, 1.0112, 4.5325, 2.0841, 0.0, 0.0),
    "C5": Lips(0.35, 1.0545, 1.1653, 3.3546, 2.7026, 0.0, 0.0),
    "D5": Lips(0.35, 1.0347, 1.0534, 3.8752, 4.0737, 0.0, 0.0),
    "Eb5": Lips(0.35, 0.9856, 0.9869, 3.9802, 4.2007, 0.0, 0.0),
    "F5": Lips(0.35, 0.9916, 0.9770, 5.0996, 5.0007, 0.0, 0.0),
}
# Where they wait behind the tongue, over the note's own place, and s after the
# release in which they settle on it.
AIM = {"Eb5": 1.06, "E5": 1.06, "G5": 1.05}
EASY = (0.020, 0.070)
SLUR = (0.008, 0.050)      # s by which their glide in a slur comes early, and lasts
# One embouchure for both notes of a shake, Hz, leaning this much to each; s
# the lean takes, and by which it comes before the finger. Meanwhile the gap
# and the breath are these times a note's own, and the moving mass is this many
# times LIP's rule. There are two ways to play one: with the finger, or, where
# the list says ahead=1, with lips that run ahead of it.
SHAKE, GIVE, SWING = 532.0, 0.030, (0.030, (0.010, 0.028))
SHAKE_GAP, SHAKE_BREATH, SHAKE_MASS = 0.45, (1.12, 1.17), 1.3
ONE_BREATH = 0.06          # s over which the breath of a shake is one

# --- Fingers ----------------------------------------------------------------
# s from the order to the middle of a piston's travel, down and up, by the metal
# of the pistons: the finger of fs-biomech rehearsed on the `button` record of
# recital.txt and of recital-gold.txt. A player's hand knows its instrument and
# starts that much earlier.
LAG = {"brass": (0.0145, 0.02025), "gold": (0.01625, 0.02475)}
SPREAD = 0.001             # s by which the way down is ordered before the way up

# --- Unsteadiness and vibrato -----------------------------------------------
# No muscle holds a force still. Asked for a constant one, healthy adults
# wander by 1.9 +- .5 % (Dideriksen et al. 2012), nearly all of it between .5
# and 4 Hz (Tracy 2007). The part was chosen by listening to the last note.
UNSTEADY = 0.04
HEARD = 0.12               # of the lips' wander is left: the player hears the rest and corrects it
JAW = 4.0                  # the jaw's wander, in units of its vibrato
# Nor do lips repeat themselves exactly. In healthy brass players one period of a
# held note differs from the next by 0.4 % (median, Morris et al. 2018). Lips told
# the same thing each time come to 0.1 % here. So their own pitch is uneven by
# this much, rms, between these rates in Hz: fitted to give the solved notes that
# 0.4 %. The band is a choice.
UNEVEN, RATES = 0.0055, (15.0, 240.0)
SEED = 1700
# Cents either way of a vibrato that the list does not hold, and the swing at
# the bell over the one that is left in the church.
CENTS, SMEAR = 6.0, 1.25
# Cents by which 1 % of the lips' tension bends the note; and the part of their
# movement that the breath follows so that the tone pulses least. Both read off
# the solved notes, B flat 4 and F5 once more at the tune's breath of today.
BEND = {
    "F4": 1.98, "A4": 2.12, "Bb4": 2.7, "C5": 2.3, "D5": 2.43, "Eb5": 3.67,
    "E5": 3.34, "F5": 3.55, "G5": 3.35,
}
FOLLOW = {
    "F4": -0.87, "A4": -0.59, "Bb4": 1.05, "C5": 0.65, "D5": 1.33, "Eb5": -1.25,
    "E5": -0.05, "F5": 1.55, "G5": -0.31,
}


def hz(name):
    name = name.rstrip("'")
    letter = name.rstrip("0123456789")
    midi = SEMITONE[letter] + 12 * (int(name[len(letter):]) + 1)
    return 440 * 2 ** ((midi - 69) / 12)


def ease(t, a, b):
    """0 before a, 1 after b, smooth between: how a limb is told to move."""
    x = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return x * x * x * (10 - 15 * x + 6 * x * x)


def lips_for(name, on):
    """The lips that play this note at this place in the piece."""
    if on < CALL_ENDS:
        return LIGHT[name]
    plain = name.rstrip("'")
    return Lips(HEFT.get(plain, 1.0), CHART[name][2], EVEN.get(name, 1.0), STEP[name], BEND[plain], FOLLOW[plain],
                1.0, *WIDE.get(name, (1.0, 1.0)))


def louder(lips, db):
    """The part of a note's breath that makes it `db` stronger."""
    return 10 ** (np.asarray(db) / lips.step / 20)


def read(path):
    """The notes of a list, with what its later columns hold."""
    notes = []
    for line in Path(path).read_text().splitlines():
        cells = [w.strip() for w in line.split("#")[0].split("\t")]
        if len(cells) < 4 or not cells[0]:
            continue
        cells += [""] * (8 - len(cells))
        note = dict(on=float(cells[0]), name=cells[1], how=cells[2], stop=float(cells[3]))
        note["lips"] = lips_for(note["name"], note["on"])
        note["push"] = float(louder(note["lips"], float(cells[4] or 0)))
        pairs = [w.split(":") for w in cells[5].split()]
        note["swell"] = [tuple(map(float, p)) for p in pairs]
        note["opens"] = float(cells[6]) if cells[6] else None
        for word in cells[7].split():
            key, value = word.split("=")
            if key in ("vib", "loose"):
                note[key] = [tuple(map(float, q.split(":"))) for q in value.split(";")]
            elif key in ("puff", "early", "near", "aim", "back", "hold", "mass", "reach"):
                note[key] = float(value)
            elif key in ("ahead", "shut"):
                note[key] = int(value)
            else:
                raise ValueError(f"{path}: {key}")
        notes.append(note)
    return notes


def swell(t, note):
    """dB inside a note: at times of its own, or through the middles of equal
    parts of it, with level ends and no overshoot."""
    q = np.array(note["swell"])
    if q.shape[1] == 2:
        x, v = note["on"] + q[:, 0], q[:, 1]
        inside = np.clip(t, x[0], x[-1])
    else:
        a, b, v = note["on"] + 0.12, note["stop"] - 0.08, q[:, 0] - q[:, 0].mean()
        x = a + (np.arange(len(v)) + 0.5) * (b - a) / len(v)
        inside = np.clip(t, a, b)
    return PchipInterpolator([x[0] - 9, *x, x[-1] + 9], [v[0], *v, v[-1]])(inside)


def wander(n, who, rates=(0.5, 4.0)):
    """A muscle wandering about the force asked for, rms 1, each millisecond."""
    band = butter(2, rates, "band", fs=1000, output="sos")
    course = sosfilt(band, np.random.default_rng(SEED + who).standard_normal(95_000))
    return (course / course[5000:].std())[5000:5000 + n]


def unwritten(course, t, notes):
    """What of a wandering the list does not hold already. A note's strength
    and swell were read off a player whose own muscles wandered, so the mean
    over each stretch that was read belongs to the reading."""
    edges = []
    for n in notes:
        if n["swell"] and len(n["swell"][0]) == 2:
            x = [n["on"] + q[0] for q in n["swell"]]
            e = [n["on"], *((u + v) / 2 for u, v in zip(x, x[1:])), n["stop"]]
            edges += zip(e, e[1:])
            continue
        a, b, parts = n["on"], max(n["stop"], n["on"] + 0.03), 1
        if n["swell"]:
            a, b, parts = n["on"] + 0.12, n["stop"] - 0.08, len(n["swell"])
        edges += [(a + j * (b - a) / parts, a + (j + 1) * (b - a) / parts) for j in range(parts)]
    spans = [(a, b, m) for a, b in edges for m in [(t >= a) & (t < b)] if m.sum() > 9]
    x, c = np.array([(a + b) / 2 for a, b, _ in spans]), np.zeros(len(spans))

    def through():
        return PchipInterpolator([x[0] - 99, *x, x[-1] + 99], [c[0], *c, c[-1]])(t)

    for _ in range(8):
        left = course - through()
        c += [left[m].mean() for *_, m in spans]
    return course - through()


def stroke(n):
    """How the tongue moves at a note."""
    if OPENING[0] <= n["on"] < OPENING[1]:
        return CALL
    if VERSE[0] <= n["on"] < VERSE[1]:
        return CALL if CHART[n["name"]][1] > 7 else dict(CALL, go=DAH)
    return PLAIN


def timed(notes):
    """Copies of the notes with the moments at which the tongue lets go."""
    notes = [dict(n, tongued=n["how"] == "T") for n in notes]
    for n in notes:
        late = stroke(n)["late"] if n["tongued"] else 0.0
        n["release"] = n["on"] - (n.get("early", AHEAD[n["name"]]) - late)
    for n, m in zip(notes, notes[1:]):
        # The recording's gaps are read through the echo, which fills the
        # shortest. The tongue is up at least so long before a new harmonic.
        leap = min(2, abs(CHART[m["name"]][1] - CHART[n["name"]][1]))
        up = HUSH[leap] + m["on"] - m["release"] - SPEAK
        if m["tongued"] and m["on"] - n["stop"] < up:
            n["stop"] = max(n["on"] + 0.6 * (m["on"] - n["on"]), m["on"] - up)
    for n, m in zip(notes, [*notes[1:], None]):
        n["room"] = m["on"] - n["stop"] if m else 9.0
    for n, m in zip(notes, [None, *notes]):
        n["gap"] = n["on"] - m["stop"] if m else 9.0
    return notes


def shaped(t, n):
    """The course of one note's breath, 1 for its own strength."""
    length = n["stop"] - n["on"]
    if n["swell"]:
        shape = louder(n["lips"], swell(t, n))
    elif length > 0.16:
        shape = 1 - 0.06 * ease(t, n["on"] + 0.3 * length, n["stop"])
    else:
        shape = np.ones_like(t)
    if length > HELD:
        shape = shape * (1 + LEAN[0] * np.exp(-0.5 * ((t - n["on"] - LEAN[1]) / LEAN[2]) ** 2))
    if not n["tongued"]:
        return shape
    if length < 0.28:
        to_come = OPEN[0][n["on"] > CALL_ENDS]
        begin = 1 - to_come * (1 - ease(t, n["on"] - 0.01, n["on"] + OPEN[1]))
        spent = (t - n["on"] - FADE[1]) / max(length - FADE[1], 0.02)
        begin = begin * (1 - FADE[0] * np.clip(spent, 0, 1))
    else:
        under = -BLOOM
        if n["opens"] is not None:
            under = min(6.0, max(-9.0, (n["opens"] + ASK[0]) / ASK[1]))
        begin = louder(n["lips"], under * (1 - ease(t, n["on"] - 0.01, n["on"] + FULL)))
    high = np.log(hz(n["name"]) / hz("Eb5")) / np.log(hz("F5") / hz("Eb5"))
    high = min(1.0, max(0.0, high))
    puff, back = (a + (b - a) * high for a, b in zip(*PUSH))
    if hz(n["name"]) > 740:
        back = PUSH_TOP_S
    puff, back = n.get("puff", n["lips"].push * puff), n.get("back", back)
    return shape * begin * (1 + puff * (1 - ease(t, n["release"], n["release"] + back)))


def one_breath(notes):
    """The breath's muscles follow nothing faster than some four changes a
    second, so the fingers change the note of a shake and the breath goes on.
    Its last note, where it is held, has its own again."""
    i = 0
    while i < len(notes):
        j = i
        while j < len(notes) and notes[j]["how"] == "R":
            j += 1
        run = notes[i:j]
        if len(run) > 2:
            if run[-1]["stop"] - run[-1]["on"] > 0.15:
                run = run[:-1]
            middle = np.array([(n["on"] + n["stop"]) / 2 for n in run])
            long = np.array([n["stop"] - n["on"] for n in run])
            force = np.log([n["force"] for n in run])
            for n, x in zip(run, middle):
                w = long * np.exp(-0.5 * ((middle - x) / ONE_BREATH) ** 2)
                n["force"] = math.exp((w * force).sum() / w.sum())
        i = max(j, i + 1)


def breath_and_tongue(t, notes):
    """Pressure asked of the lungs, how far the tongue is lowered (0 to 1), and
    the rests in which breath can be drawn: from, until the next release."""
    breath, lowered, rests, sealed = np.zeros_like(t), np.zeros_like(t), [], -9.0
    for n, m in zip(notes, [*notes[1:], None]):
        # After a breath-ended note the breath comes back behind a closed tongue.
        lo = max(n["release"] - 0.070, sealed) if n["tongued"] else n["on"] - 0.012
        rise = max(0.014, min(0.055, n["release"] - 0.002 - lo)) if n["tongued"] else 0.024
        breath += (n["force"] * shaped(t, n) - breath) * ease(t, lo, lo + rise)
        shut, tongue = None, stroke(n)
        # Where the list says shut=1 the tongue ends the note, however long the
        # rest, and the breath waits behind it.
        if n["room"] > BREATH_ENDS and not (m and n.get("shut")):
            gone = min(GONE_S, 0.4 * (m["release"] - n["stop"] if m else 9.0))
            fall = min(LET_READ_S if n["swell"] else LET_S, LET * (n["stop"] - n["on"]))
            keep = 0.0 if n["room"] > 0.45 else 0.18
            breath *= 1 - (1 - keep) * ease(t, n["stop"] - max(fall, 0.8 * gone), n["stop"] + gone)
            shut = n["stop"] + gone + 0.002
            sealed = shut + tongue["seal"]
        elif m and m["tongued"]:
            # It touches, and the tube rings on for a moment. The same note again
            # needs a longer touch: nothing else tells the two apart.
            touch = tongue["same" if m["name"] == n["name"] else "other"]
            shut = min(max(n["stop"] - tongue["up"], n["on"] + 0.030), m["release"] - touch)
            sealed = shut + tongue["touch"]
        if n["tongued"]:
            lowered = np.maximum(
                lowered * (t < n["release"]), ease(t, n["release"], n["release"] + tongue["go"]))
        if shut is not None and (m is None or m["tongued"]):
            lowered = np.where(t >= shut, 1 - ease(t, shut, shut + tongue["shut"]), lowered)
        if n["room"] > BREATHE:
            begin = n["stop"] + min(0.040, 0.4 * n["room"]) + 0.02
            rests.append((begin, m["release"] if m else t[-1] + 1))
    return breath, lowered, rests


def drawn(t, rests):
    """Suction in Pa, the nose's opening, and how far the tongue lies down for
    it: the breaths between phrases, all over before the next note."""
    suction, nose, down = (np.zeros_like(t) for _ in range(3))
    for a, b in rests:
        last = min(b, t[-1] + 1) - 0.110
        if b - a > LONG:
            # The breath goes out by itself, then small ones through the nose.
            quiet = (t > a) & (t < b - LAST_BREATH - 0.05)
            nose = np.where(quiet, np.minimum(1, (t - a) / 0.25), nose)
            turn = np.mod(t - a - 1.6, 3.7)
            taken = quiet & (t > a + 1.6) & (turn < 1.35) & (t < b - LAST_BREATH - 0.15)
            suction = np.where(taken, 420 * np.sin(np.pi * turn / 1.35), suction)
            a = b - LAST_BREATH
        if last - a > 0.06:
            course = ease(t, a, a + 0.045) * (1 - ease(t, last - 0.03, last))
            suction = np.maximum(suction, (DRAW if b - a < 1 else CALM) * course)
            down = np.maximum(down, ease(t, a, a + 0.04) * (1 - ease(t, last - 0.01, last + 0.03)))
    return suction, nose, down


def lips(t, notes):
    """Frequency, half gap, moving mass and reach that the lips are set to:
    where the next note will be, reached as the tongue lets go. One note can be
    played by lips of another pitch, mass or reach than its name's: `hold`,
    `mass` and `reach` in the list are parts of those. `loose` moves the mass
    while the note lasts, as parts of it at seconds after the onset."""
    moves = []                               # from, to, and what they go to
    for n in notes:
        f = hz(n["name"])
        ratio = n["lips"].own * n.get("hold", 1.0)
        place = [f * ratio, GAP * (hz("D5") / f) ** 1.5 * n["lips"].gap, LIP * n["lips"].mass * hz("Bb4") / f,
                 (REACH[0] + REACH[1] * 12 * math.log2(f / hz("F4"))) * n["lips"].reach]
        place[2] *= n.get("mass", 1.0)
        place[3] *= n.get("reach", 1.0)
        if n["how"] == "R":
            way = n.get("ahead", 0)
            place[0] = SHAKE * (1 + (GIVE if f > SHAKE else -GIVE))
            place[1] *= SHAKE_GAP
            place[2] *= SHAKE_MASS / n["lips"].mass     # one embouchure for both notes
            middle = n["on"] - SWING[1][way]
            moves.append((middle - SWING[0] / 2, middle + SWING[0] / 2, place))
        elif not n["tongued"]:
            middle = n["on"] - SLUR[0]
            moves.append((middle - SLUR[1] / 2, middle + SLUR[1] / 2, place))
        else:
            wait = list(place)
            wait[0] *= AIM.get(n["name"], 1.0) * n.get("aim", 1.0)
            wait[1] *= n.get("near", 1.0)
            span, at = min(0.045, max(0.024, n["gap"] - 0.010)), n["release"] - 0.006
            half = span / 2 if span <= 0.035 else 0.0
            moves.append((at + half - span, at + half, wait))
            moves.append((n["release"] + EASY[0], n["release"] + EASY[1], place))
    courses = [np.full_like(t, x) for x in moves[0][2]]
    for a, b, place in moves[1:]:
        move = ease(t, a, b)
        for course, x in zip(courses, place):
            course += (x - course) * move
    for n in notes:
        if "loose" in n:
            x, v = np.array(n["loose"]).T
            x = n["on"] + x
            part = PchipInterpolator([x[0] - 9, *x, x[-1] + 9], [v[0], *v, v[-1]])(np.clip(t, x[0], x[-1]))
            inside = ease(t, n["on"] - 0.045, n["on"] - 0.005) * (1 - ease(t, n["stop"], n["stop"] + 0.04))
            courses[2] *= 1 + inside * (part - 1)
    return courses


def strokes(notes, metal):
    """(s, piston, down) for each order to a finger: in the gap before the
    note, if there is one, and as much earlier as the finger is slow."""
    orders, down, (falls, rises) = [], set(), LAG[metal]
    for n in notes:
        need = set(CHART[n["name"]][0])
        lead = 0.0 if n["how"] == "S" else min(0.060, max(0.004, 0.6 * n["gap"]))
        for v in sorted(need ^ down):
            press = v in need
            early = falls + SPREAD if press else rises - SPREAD
            orders.append((n["on"] - lead - early, int(v), press))
        down = need
    return orders


def vibrato(t, notes):
    """The jaw's swing, in units of CENTS: the crests and troughs that the list
    holds, or four a second, the first a third of a second in."""
    beat = np.zeros_like(t)
    for i, n in enumerate(notes):
        d, s = n["stop"] - n["on"], t - n["on"]
        if n.get("vib"):
            first = [] if n["vib"][0][0] <= 0.011 else [(0.0, 0.0)]
            q = np.array(first + [x for x in n["vib"] if x[0] < d - 0.03] + [(d, 0.0)])
            u = np.clip(s, 0, d)
            j = np.clip(np.searchsorted(q[:, 0], u, "right") - 1, 0, len(q) - 2)
            w = np.clip((u - q[j, 0]) / np.maximum(q[j + 1, 0] - q[j, 0], 1e-6), 0, 1)
            cents = q[j, 1] + (q[j + 1, 1] - q[j, 1]) * (1 - np.cos(np.pi * w)) / 2
            beat += cents / CENTS * ((t >= n["on"]) & (t <= n["stop"]))
        elif d > HELD:
            grow = ease(s, 0.10, min(0.75, 0.8 * d)) * (1 - ease(t, n["stop"] - 0.10, n["stop"]))
            rate = 4.05 + 0.15 * math.sin(2.4 * i + 0.7)
            turn = 2 * np.pi * (rate * (s - 0.28) + 0.10 * np.sin(2 * np.pi * 0.9 * s + i))
            uneven = 1 + 0.42 * np.sin(2 * np.pi * 0.55 * s + 1.7 * i)
            beat += grow * np.sin(turn) * min(1, 0.6 + 0.3 * d) * uneven
    return beat


def play(notes, seconds, metal="brass"):
    """What the player asks for: times each millisecond, the courses of all
    orders but the fingers', and the fingers' strokes."""
    t = np.arange(int(round(seconds * 1000)) + 1) / 1000
    notes = timed(notes)
    for n in notes:
        effort = EFFORT[n["on"] > CALL_ENDS]
        n["force"] = effort * n["push"] * n["lips"].even * hz(n["name"])
        if n["how"] == "R":
            n["force"] *= SHAKE_BREATH[n.get("ahead", 0)]
    one_breath(notes)
    breath, lowered, rests = breath_and_tongue(t, notes)
    pitch, gap, mass, reach = lips(t, notes)

    breath *= 1 + UNSTEADY * unwritten(wander(len(t), 1), t, notes)
    pitch *= 1 + HEARD * UNSTEADY * wander(len(t), 2) + UNEVEN * wander(len(t), 4, RATES)
    beat = vibrato(t, notes) + JAW * UNSTEADY * wander(len(t), 3)
    bend, follow = np.full_like(t, 2.4), np.zeros_like(t)
    for n in notes:
        inside = (t >= n["on"]) & (t <= n["stop"])
        bend[inside], follow[inside] = n["lips"].bend, n["lips"].follow
    window = np.hanning(41)
    pull = SMEAR * CENTS * beat / bend / 100
    pitch *= 1 + pull
    breath *= 1 + np.convolve(follow, window / window.sum(), "same") * pull

    suction, nose, down = drawn(t, rests)
    courses = np.stack([
        np.where(suction > 0, -suction, np.where(nose > 0, 0.0, breath)),
        (1 - np.clip(lowered, 0, 1)) * (1 - down), nose, np.full_like(t, GLOTTIS),
        mass, mass * (2 * np.pi * pitch) ** 2, reach, gap,
    ], 1)
    return t, courses, strokes(notes, metal)


def rows(courses, orders):
    """Rows for the engine: one a millisecond, cut in two where a finger is
    told to move, because a row's fingers are ordered as it begins."""
    end = (len(courses) - 1) * FRAMES
    told = {}
    for at, piston, press in sorted(orders):
        frame = min(end, max(0, round(at * 1000 * FRAMES / STRIDE) * STRIDE))
        told.setdefault(frame, []).append((piston, press))
    out, now, begin = [], [0.0] * 4, 0
    for frame in sorted({*range(0, end + 1, FRAMES), *told}):
        if frame > begin:
            i, part = divmod(frame, FRAMES)
            here = courses[i]
            if part:
                here = here + (courses[i + 1] - here) * part / FRAMES
            out.append([frame - begin, *here, *now])
        begin = frame
        for piston, press in told.get(frame, ()):
            now[3 - piston] = float(press)          # from the valve end: third, second, first
    return np.array(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("notes", type=Path)
    parser.add_argument("orders", type=Path)
    parser.add_argument("--seconds", type=float, default=80.6)
    parser.add_argument("--metal", choices=LAG, default="brass")
    args = parser.parse_args()
    _, courses, fingers = play(read(args.notes), args.seconds, args.metal)
    table = rows(courses, fingers)
    with args.orders.open("xb") as file:
        file.write(table.astype("<f8").tobytes())
    print(f"{len(table)} rows, {table[:, 0].sum() / FRAMES / 1000:.3f} s, "
          f"{len(fingers)} strokes, at most {table[:, 1].max():.0f} Pa")


if __name__ == "__main__":
    main()
