#!/usr/bin/env python3
"""One breath line, lips and tongue for a reed player: a second pass over the gestures of a score.

usage: reed_breath.py STUDY EMBOUCHURE.json PHRASING.tsv OUT

STUDY holds `gestures` and `score.json` as oboe.py --intake writes them. The fingerings, the shadings and the places
where the player inhales are kept. So are the slurs and tongue strokes of the edition, except where PHRASING gives a
stroke: there the tongue stays on the reed for that long, also between two notes that the edition slurs. OUT is a new
folder for the same two files. This pass decides the rest:

BREATH. Each note asks for a loudness: the phrase, its accent, one swell per slur, a little less as a slurred finger
moves. EMBOUCHURE holds the range map of this reed and bore, computed with the solver that plays the piece: which
breath gives which loudness on each fingering, and which lips keep it in tune. The lungs join the requests into one
line and cannot jump.
LIPS follow the breath, note by note, a little closer behind the tongue. Under a slur the slit, which sets the pitch,
goes with the finger; the support of the lips comes after it, as slowly as a muscle does. In a trill the FINGERS of one
stroke move together. Between E 5 and F 5 one finger trills, and lips and breath stay as they are. A soft F 5 takes the
E flat key. VIBRATO is breath and jaw together, on notes long enough for it, one wave through a slur that opens and dies
away, and bends the pitch by a few cents.

Only the timing and the course of the phrase are read from the recording. Nothing here reads or changes a sound.
A gesture row is: frames pads pressure_Pa opening_m tongue_N support [hole stroke].
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

FS = 48000
HOP = 240  # 5 ms, the step of every slow control

# Breath
MIDDLE = -19.5  # dBA at the player's near microphone for a phrase mark of 0.6
PHRASE, ACCENT, SWELL = 1.15 * 7, 2.6, 2.0  # dB for the full range of marks, for an accent, for one slur
OWN = 1.4  # how far the player asks a long note to grow; the chest and the hall blur it to about 60 % of the recording's
COURSE = 0.1  # s between the readings of the longest notes
TAPER = 4.0  # dB a detached note eases before the tongue returns; nothing below 0.14 s, all of it from 0.34 s
LAND = 1.5  # dB softer after a slurred fall of a fifth
ROOM = 0.04, 0.03  # share of the range left unused at the soft end, above and up to G sharp 4
FULL = 11900.0, 11990.0  # Pa, the hardest a player blows an oboe: the steady line, and with vibrato
SMOOTH = 0.065  # s, how fast the chest can change the line
AHEAD = 0.022  # s the breath leads the fingers

# Lips and tongue
LIPS = 0.010  # s
SLIT = 0.010  # s, how fast the reed's opening follows a slurred finger: it sets the pitch
MUSCLE = 0.040  # s, how slowly the support of the lips follows where the new note wants more of it
LOOSE = 0.008  # s, how fast they let go for a note that wants less
HELP = 0.2  # share by which the lips close at a slur to a note that speaks slowly, let out again in 40 ms
JAW = 0.02  # s before the fingers, slurring down to F sharp 4 or below
LIGHT = 0.272  # N, the tip of the tongue on the reed
PINCH, LETTING_GO = 0.11, 0.06  # the reed is held this much closer behind the tongue, and let out in this time (s)

# Vibrato
WIDTH, CENTS = 1.1, 4.5  # dB and cents either way, whichever is smaller
RATE = 4.8, 0.7  # Hz, and Hz more where the phrase is full
WAIT, OPENING = 0.30, 0.38  # s
FADE = 0.20  # s, the pulse dies away over the end of a breath of notes
NOD = 0.055  # share by which the jaw closes the slit at the top of the pulse, and lets it out at the bottom

# One fingering each for E 5 and F 5. The other F, with hole 16 open, sounds a semitone sharp with the lips of a held
# note. With the lips of an E it is in tune, so a trill or a turn on E uses it: one finger moves and the lips stay. The
# forked F goes flat on little breath, 34 cents below 4.5 kPa. There the E flat key helps it, as oboists do. D sharp 6 and E 6 take
# the first finger off or roll it: the cross fingerings of the edition left them with hardly any second harmonic.
USUAL = {"7667716": "8192004", "8224772": "7405572", "7692833": "7495712", "7696436": "7890976 5 0.25"}
SOFT_F = 177  # 77 with the E flat key
FORK, TRILL_F = "7405572", "8224772"
LOW_B = 1 << 21  # for C 4 the low B hole stays open; the edition's hand closed it, and the note started an octave up
# The breath hardly gives as a slurred finger moves. With 3 dB the sound sank before the finger did, and every note of a
# slur seemed to start anew.
EASE, INTO, OUT = 0.5, 0.028, 0.013  # dB, s before the change, s after it
HAND = 0.0015  # s, spread of a finger's timing
INHALE = 1500.0  # Pa
UNSTEADY = 0.010
TRILL = 4800.0  # Pa, the least breath through an E–F trill or turn: with less the F does not speak on the lips of the E
CARRY = 5600.0  # Pa, the least breath under a slur down to A 4 or lower; at 4000 the reed went out


def bell(sigma, half):
    k = np.exp(-0.5 * (np.arange(-half, half + 1) * HOP / FS / sigma) ** 2)
    return k / k.sum()


def smooth(x, k):
    return np.convolve(np.pad(x, len(k) // 2, "edge"), k, "valid")


def read(study):
    score = json.loads((study / "score.json").read_text())
    low = [(n[0] - 0.06 * FS, n[0] + n[1] + 0.01 * FS) for n in score["notes"] if n[2] == 60]
    rows, start = [], []
    t = 0
    for line in (study / "gestures").read_text().splitlines():
        r = line.split()
        if r[1] in USUAL:  # with the hole that this fingering half covers, if any
            r[1], *r[6:] = USUAL[r[1]].split()
        if any(a <= t < b for a, b in low):
            r[1] = str(int(r[1]) | LOW_B)
        start.append(t)
        rows.append(r)
        t += int(r[0])
    return np.array(start), rows, t, score


def finger_fs(start, end, rows, notes, helped, pads):
    """Which F each F 5 is: the forked one, the forked one with the E flat key, or the one for ornaments on E.
    Returns the notes with such an ornament."""
    turned = np.zeros(len(notes), bool)
    at = np.r_[start, end]
    on = np.array([n[0] for n in notes])
    fork = np.array([r[1] == FORK for r in rows])
    for a, b in np.flatnonzero(np.diff(np.r_[False, fork, False])).reshape(-1, 2):
        i = np.searchsorted(on, (at[a] + at[b]) / 2, "right") - 1
        turned[i] |= notes[i][2] == 76 and at[a] > on[i] + 0.01 * FS
        for k in range(a, b):
            j = np.searchsorted(on, at[k], "right") - 1
            j = min(j + (notes[j][2] != 77), len(notes) - 1)  # the finger may be down before the note
            if turned[i]:
                rows[k][1] = TRILL_F
            elif notes[j][2] == 77 and helped[j]:
                rows[k][1] = pads
    return turned


def finger_changes(start, rows, notes, slur, practised, end, behind):
    """When each key moves. A practised slur opens, closes and works the octave key in the order that keeps the
    reed going, as nearly as a hand can."""
    times, keys = [], []
    for t, r in zip(start, rows):
        k = (r[1], tuple(r[6:]))
        if not keys or keys[-1] != k:
            times.append(t)
            keys.append(k)
    times = np.array(times)
    # Where the tongue comes between two notes that the edition slurs, the fingers fall on a low note as the tongue
    # lands. One that comes down with the note leaves a hole open just long enough to start it an octave up.
    for i, touch in behind.items():
        if notes[i][2] <= 64 and notes[i - 1][2] > notes[i][2]:
            q = np.flatnonzero((times > touch) & (times < notes[i][0] + 0.01 * FS))
            times[q] = touch + 1 + np.arange(len(q))
    # Inside a trill or a turn the fingers of one stroke move together.
    begins = np.array([n[0] for n in notes])
    k = 1
    while k < len(times):
        n = k
        while n + 1 < len(times) and times[n + 1] - times[n] <= 0.008 * FS:
            n += 1
        i = np.searchsorted(begins, times[k], "right") - 1
        if n > k and times[k] > begins[i] + 0.03 * FS and times[n] < begins[i] + notes[i][1] - 0.03 * FS:
            times[k : n + 1] = int(times[k : n + 1].mean()) + np.arange(n + 1 - k)
        k = n + 1
    hand = np.random.default_rng(23)
    keep = np.ones(len(times), bool)
    new = []
    for i in range(1, len(notes)):
        order = practised.get(f"{notes[i - 1][2]}>{notes[i][2]}")
        if not slur[i] or not order:
            continue
        spread, octave = order
        on, length, before = notes[i][0], notes[i][1], notes[i - 1][1]
        first, last = on - min(1500, 0.4 * before), on + min(700, 0.35 * length)
        q = np.flatnonzero(keep & (times > first) & (times < last))
        if not len(q) or q[0] == 0:
            continue
        (old, _), (target, shade) = keys[q[0] - 1], keys[q[-1]]
        middle = times[q].mean()
        old, target = int(old), int(target)
        # Where most of the hand was moving before this window opened, the movement stays whole, in its own time.
        ahead = q[0]
        while ahead and times[ahead] - times[ahead - 1] <= 0.012 * FS:
            ahead -= 1
        whole = q[0] - ahead <= len(q)
        keep[q] = not whole
        moves = []
        for hole in range(24):
            opens = (target >> hole) % 2
            if (old >> hole) % 2 == opens:
                continue
            t = 48.0 * octave if hole < 3 else 48.0 * spread if opens else -48.0 * spread
            when = (middle + t + FS * HAND * np.clip(hand.standard_normal(), -2, 2), hole, opens)
            if whole:
                moves.append(when)
        now = old
        for t, hole, opens in sorted(moves):
            now += (1 << hole) if opens else -(1 << hole)
            new.append((int(np.clip(round(t), first, on + 0.45 * length)), (str(now), shade if now == target else ())))
        if whole and not moves:
            new.append((int(middle), (str(target), shade)))
    all_ = sorted([(int(a), b) for a, b, k in zip(times, keys, keep) if k] + new, key=lambda x: x[0])
    return np.array([a for a, _ in all_]), [b for _, b in all_]


def play(study, embouchure, phrasing, out):
    start, rows, end, score = read(study)
    notes = score["notes"]
    card = json.loads(embouchure.read_text())
    reed = {int(m): c for m, c in card["range"].items()}
    helped = card["soft_f5"]  # the forked F with the E flat key
    reed[SOFT_F] = helped
    table = [line.split("\t") for line in phrasing.read_text().splitlines() if line and line[0] not in "#s"]
    marks = np.array([[float(x) for x in line[:10]] for line in table])
    course = {i: np.array([float(x) for x in line[10].split(",")]) for i, line in enumerate(table) if "," in line[10]}
    if len(marks) != len(notes) or (marks[:, 1] != [n[2] for n in notes]).any():
        sys.exit("reed_breath: the phrasing does not belong to this score")
    slur = np.array([bool(n[5]) for n in notes])
    slur[0] = False
    count = len(notes)
    on = np.array([n[0] for n in notes])
    dur = np.array([n[1] for n in notes])
    midi = np.array([n[2] for n in notes])
    steps = end // HOP
    grid = np.arange(steps) * HOP
    row = np.searchsorted(start, grid, "right") - 1
    column = lambda k: np.array([float(r[k]) for r in rows])[row]
    written, opening0, tongue = (column(k) for k in (2, 3, 4))
    note = np.clip(np.searchsorted(on, grid + HOP // 2, "right") - 1, 0, None)
    strokes = [(int(on[i] - marks[i, 7] * FS / 1000), int(on[i])) for i in np.flatnonzero(marks[:, 7] > 0)]
    behind = dict(zip(np.flatnonzero(marks[:, 7] > 0).tolist(), (a for a, _ in strokes)))
    slur[marks[:, 7] > 0] = False
    for a, b in strokes:
        k = slice(int(np.ceil(a / HOP)), int(np.ceil(b / HOP)))
        tongue[k] = np.maximum(tongue[k], LIGHT)
    # Before a few notes the tongue lets go early. From there on the breath and the lips are the new note's.
    for i in np.flatnonzero(~slur)[1:]:
        k = int(on[i] // HOP)
        near = max(k - int(0.04 * FS / HOP), 0)
        down = np.flatnonzero(tongue[near:k] >= 0.05)
        if len(down):
            go = min((near + down[-1] + 1) * HOP, on[i])
            dur[i] += on[i] - go
            dur[i - 1] = min(dur[i - 1], go - on[i - 1])
            on[i] = go
    note = np.clip(np.searchsorted(on, grid + HOP // 2, "right") - 1, 0, None)
    rng = np.random.default_rng(5)

    # Where the player blows, and where the breath rises or stops.
    nominal = np.ones(count)
    for i in range(count):
        q = written[(note == i) & (tongue < 0.05)]
        nominal[i] = np.percentile(q[q > 0], 60) if (q > 0).any() else 1.0
    blow = written > 0
    waiting = blow & (tongue >= 0.05)  # pressure stands behind the tongue
    gate = np.where(waiting, 1.0, np.clip((np.clip(written / nominal[note], 0, 1) - 0.12) / 0.45, 0, 1))
    gate = gate * gate * (3 - 2 * gate)

    # The loudness asked for, dBA.
    first = np.flatnonzero(~slur)
    group = np.cumsum(~slur) - 1
    stop = np.zeros(len(first))
    np.maximum.at(stop, group, on + dur)
    span = (stop - on[first])[group[note]] / FS
    x = np.clip((grid - on[first][group[note]]) / FS / np.maximum(span, 0.05), 0, 1)
    swell = (np.sin(np.pi * x**0.8) ** 1.5 - 0.45) * np.clip((span - 0.22) / 0.7, 0, 1)
    phrase = np.interp(grid / FS, marks[:, 0], marks[:, 2])
    length = dur / FS
    age = (grid - on[note]) / FS
    x = np.clip(age / np.maximum(length[note], 0.05), 0, 1)
    rise, arch = marks[:, 8], marks[:, 9]  # a long note has a shape of its own, read over its middle 55 %
    shaped = (rise != 0)[note]
    phrase = np.where(shaped, marks[:, 2][note], phrase)
    own = (rise[note] * (x - 0.5) / 0.55 + arch[note] * (1 - ((x - 0.5) / 0.275) ** 2).clip(-1, 1))
    swell = np.where(shaped, OWN * own, SWELL * swell)
    for i, c in course.items():  # the longest notes go somewhere more than once
        swell[note == i] = OWN * np.interp(age[note == i], COURSE * (np.arange(len(c)) + 0.5), c)
    asked = MIDDLE + PHRASE * card["phrase_step_db"] * (phrase - 0.6) + ACCENT * marks[:, 3][note] + swell
    alone = np.r_[~slur[1:], True] * (rise == 0) * (dur < 0.5 * FS) * np.clip((length - 0.14) / 0.2, 0, 1)
    asked = asked - TAPER * alone[note] * np.clip((x - 0.25) / 0.65, 0, 1)

    # A soft F takes the E flat key.
    way = midi.copy()
    for i in np.flatnonzero(midi == 77):
        q = asked[(note == i) & blow]
        if len(q) and np.median(q) < np.interp(helped["below"], reed[77]["P"], reed[77]["L"]):
            way[i] = SOFT_F
    turned = finger_fs(start, end, rows, notes, way == SOFT_F, str(helped["pads"]))

    # The breath each fingering can use, Pa.
    soft, loud = np.zeros(count), np.zeros(count)
    for i, m in enumerate(way):
        a, b = reed[m]["P"][0], reed[m]["P"][-1]
        soft[i], loud[i] = a * (b / a) ** ROOM[int(m <= 68)], b
    loud = np.minimum(loud, FULL[0])
    # A slur that falls onto the longer tube needs the breath that starts a reed, not only the breath that keeps one going.
    down = np.r_[False, slur[1:] & (midi[1:] < midi[:-1]) & (midi[1:] <= 69)]
    soft = np.where(down, np.maximum(soft, CARRY), soft)
    soft = np.where(turned, np.maximum(soft, TRILL), soft)

    # Under a slur the breath is shaped for the group. A lower note takes over from the one above.
    wide = bell(0.04, 80)
    even = asked.copy()
    edges = np.flatnonzero(np.r_[True, np.diff(group[note]) != 0, True])
    for a, b in zip(edges[:-1], edges[1:]):
        if len(np.unique(note[a:b])) < 2:
            continue
        even[a:b] = smooth(asked[a:b], wide)
        for j in np.unique(note[a:b])[1:]:
            if midi[j] < midi[j - 1]:
                k = np.flatnonzero(note[a:b] == j) + a
                before = even[k[0] - 1] if k[0] else even[k[0]]
                fall = LAND * min((midi[j - 1] - midi[j]) / 7, 1.0)
                even[k] = np.minimum(even[k], before - fall + 14.0 * (k - k[0]) * HOP / FS)

    def blown(j, level):
        """log breath that gives note j this loudness"""
        j = np.atleast_1d(j)
        level = np.broadcast_to(np.atleast_1d(level), j.shape)
        p = np.zeros(j.shape)
        for m in np.unique(way[j]):
            k = way[j] == m
            p[k] = np.interp(level[k], reed[m]["L"], np.log(reed[m]["P"]))
        return np.clip(p, np.log(soft[j]), np.log(loud[j]))

    target = blown(note, even)
    for k in np.flatnonzero(waiting)[::-1]:  # behind the tongue, blow for the note to come
        j = note[k]
        if j + 1 < count and on[j + 1] - grid[k] < 0.16 * FS:
            target[k] = blown(j + 1, even[min(k + int((on[j + 1] - grid[k]) / HOP) + 1, steps - 1)])[0]
    coming = np.zeros(steps, bool)
    for j in range(1, count):  # a tongued leap down: the breath is falling before the high note ends
        at = int(on[j] // HOP)
        if midi[j - 1] - midi[j] >= 9 and (tongue[max(0, at - 8) : at + 1] >= 0.05).any():
            a = max(int(on[j - 1] // HOP) + 4, at - int(0.055 * FS / HOP))
            b = min(at + int(0.06 * FS / HOP), steps)
            q = blown(np.full(b - at, j), even[at:b] - 3.0)
            coming[a:at] = True
            target[a:at] = np.minimum(target[a:at], q[0])
            target[at:b] = q
    g = np.exp(-0.5 * (np.arange(-60, 61) * HOP / FS / SMOOTH) ** 2)
    line = np.convolve(target * blow, g, "same") / np.maximum(np.convolve(blow * 1.0, g, "same"), 1e-9)
    breath = np.exp(np.where(blow, line, 0.0))
    q = int(round(AHEAD * FS / HOP))
    still = np.r_[blow[q:], np.zeros(q, bool)]
    breath = np.where(blow, np.where(still, np.r_[breath[q:], breath[-1:].repeat(q)], breath), 0.0)
    breath = np.clip(breath, np.where(coming, 0.0, soft[note] * 0.985), loud[note] * 1.02)
    k = np.ones(5) / 5
    near = np.maximum(np.convolve(blow * 1.0, k, "same"), 0.2)
    breath = np.where(blow, np.convolve(np.where(blow, breath, 0), k, "same") / near, 0)
    # Lips. Behind the tongue they are set for the coming note. In a slur they go with the fingers.
    lips = note.copy()
    for k in np.flatnonzero(tongue >= 0.05):
        j = note[k]
        if j + 1 < count and on[j + 1] - grid[k] < 0.08 * FS:
            lips[k] = j + 1
    for i in range(1, count):
        if slur[i] and midi[i] <= 66 and midi[i - 1] > midi[i]:
            k = int(on[i] // HOP)
            lips[max(0, k - int(round(JAW * FS / HOP))) : k] = i
    # A trill or a turn changes the fingering inside a written note. The lips belong to the note that sounds.
    times, keys = finger_changes(start, rows, notes, slur, card["practised_slurs_ms"], end, behind)
    which = np.maximum(np.searchsorted(times, grid + HOP // 2, "right") - 1, 0)
    pads_now = np.array([int(k[0]) for k in keys])[which]
    partly = np.array([bool(k[1]) for k in keys])[which]  # a key on its way down, not a fingering of its own
    plays = {}
    for i in range(count):
        plays.setdefault(int(pads_now[min(int((on[i] + 0.6 * dur[i]) // HOP), steps - 1)]), []).append(int(way[i]))
    usual = {k: max(set(m), key=m.count) for k, m in plays.items() if len(m) > 4}
    sounding = way[lips].copy()
    turns = np.flatnonzero(np.diff(pads_now)) + 1
    for a, b in zip(np.r_[0, turns], np.r_[turns, steps]):
        m, j = usual.get(int(pads_now[a])), note[b - 1]
        # The first stroke of a turn begins with the note: the lips are ready for it as early as for any other.
        opens = grid[a] < on[j] + 0.01 * FS
        if (m in reed and (b - a) * HOP >= 0.035 * FS and on[j] - 0.02 * FS < grid[a] and 0 < abs(m - way[j]) <= 4
                and not (opens and partly[a:b].any())):
            sounding[np.flatnonzero(lips == j)[0] if opens else a : b] = m
    logs = {m: np.log(c["P"]) for m, c in reed.items()}
    at_breath = lambda m, p, what: np.interp(np.log(p), logs[m], what)
    opening = smooth(np.array([np.exp(at_breath(m, p, np.log(reed[m]["G"])))
                               for m, p in zip(sounding, np.maximum(breath, 1000))]), bell(LIPS, 8))
    firm = smooth(np.array([at_breath(m, max(p, 1000.0), reed[m]["U"]) for m, p in zip(sounding, breath)]),
                  bell(0.010, 16))
    # Behind the tongue the lips have time to set. Under a slur their support arrives after the finger, except on the
    # lowest notes, which jump an octave when the lips are late. With a slit as slow as that the pitch hung 50 cents
    # toward the old note for 20 ms. Up to E 6 they must close by more than half their range, and there they go at once.
    part = opening / np.maximum(breath, 1000.0)
    a, b = np.log(part[0]), firm[0]
    for k in range(steps):
        quick = tongue[k] >= 0.05 or not blow[k] or midi[lips[k]] <= 66
        follow = lambda tau: 1.0 if quick else 1 - np.exp(-HOP / FS / tau)
        a += follow(SLIT) * (np.log(part[k]) - a)
        b += follow(MUSCLE if 0 <= firm[k] - b < 0.5 else LOOSE) * (firm[k] - b)
        opening[k], firm[k] = np.exp(a) * max(breath[k], 1000.0), b
    # W is the time (ms) a note took to speak in the rehearsal. The slower it is, the more the lips help it.
    for i in range(1, count):
        if slur[i] and midi[i] != midi[i - 1] and midi[i] > 66 and "W" in reed[way[i]]:
            k = int(round(on[i] / HOP))
            j = min(int((on[i] + dur[i]) // HOP), k + int(0.2 * FS / HOP), steps)
            waits = at_breath(midi[i], max(breath[min(k + 4, steps - 1)], 1000.0), reed[way[i]]["W"])
            opening[k:j] *= np.exp(-HELP * np.clip((waits - 20) / 40, 0, 1) * np.exp(-np.arange(j - k) * HOP / FS / 0.04))

    # Vibrato belongs to one breath of notes. It waits, opens while the slur goes on, and lets go before the
    # tongue comes back. It does not start again when a finger moves.
    def wander(tau):
        w = np.convolve(rng.standard_normal(steps), np.exp(-0.5 * (np.arange(-int(3 * tau * FS / HOP),
                        int(3 * tau * FS / HOP) + 1) * HOP / FS / tau) ** 2), "same")
        return w / w.std()

    since, left = np.zeros(steps), np.zeros(steps)
    for a, b in zip(edges[:-1], edges[1:]):
        since[a:b] = np.arange(b - a) * HOP / FS
        left[a:b] = np.arange(b - a, 0, -1) * HOP / FS
    invite = smooth(np.clip((length - 0.13) / 0.42, 0, 1)[note], bell(0.05, 40))
    full = smooth(phrase, wide)
    wave = (invite * (0.04 + (1 - np.exp(-np.clip(since - WAIT, 0, None) / OPENING))) * (0.55 + 0.75 * full)
            * np.clip(left / FADE, 0.15, 1))
    # A note of some length has a pulse of its own: there at once in one of a second, opening before the middle and
    # settling again in a longer one, and after a straight beginning in the longest.
    age, whole = (grid - on[note]) / FS, dur[note] / FS
    along = np.clip(age / whole, 0, 1)
    second = 1.25 * np.interp(age, [0, 0.12], [0.5, 1])
    longer = 1.35 * np.interp(along, [0, 0.15, 0.3, 0.45, 0.6, 0.75, 1], [0.45, 0.5, 0.75, 1, 0.85, 0.55, 0.4])
    longest = 0.9 * np.interp(along, [0, 0.2, 0.3, 0.4, 0.6, 1], [0.2, 0.3, 0.8, 1, 0.65, 0.5])
    shape = second + np.clip((whole - 1.05) / 0.35, 0, 1) * (longer - second)
    shape = shape + np.clip((whole - 1.7) / 0.6, 0, 1) * (longest - shape)
    mine = np.clip((whole - 0.6) / 0.2, 0, 1)
    wave = (1 - mine) * wave + mine * shape * (0.55 + 0.75 * full) * np.clip(left / 0.1, 0.4, 1)
    rate = RATE[0] + RATE[1] * full + 0.3 * wander(0.3) + 0.25 * np.clip(since - 0.3, 0, 1.2)
    phase = 2 * np.pi * np.cumsum(rate) * HOP / FS
    fresh = np.r_[False, (tongue[:-1] >= 0.05) & (tongue[1:] < 0.05)]
    grown, v = np.zeros(steps), 0.0
    for k in range(steps):
        v = (0.35 * v if fresh[k] else v) if blow[k] else 0.0
        v += HOP / FS / 0.13 * (wave[k] - v)
        grown[k] = v
    slope = lambda what, m, p: at_breath(m, max(p, 1000.0), reed[m][what])
    flat = np.ones(25) / 25
    db = smooth(np.maximum([slope("S", m, p) for m, p in zip(midi[note], breath)], 8.0), flat)
    cents = smooth(np.maximum([abs(slope("Q", m, p)) for m, p in zip(midi[note], breath)], 1.0), flat)
    width = np.minimum(np.minimum(WIDTH / db, CENTS / cents), 0.09)
    pulse = grown * (1 + 0.22 * wander(0.25)) * (np.sin(phase) + 0.12 * np.sin(2 * phase + 0.6))
    vibrato = width * pulse
    nod = np.clip(NOD * pulse, -0.08, 0.08)

    def drift(tau, amount):
        x = np.convolve(rng.standard_normal(steps), np.exp(-np.arange(int(5 * tau * FS / HOP)) * HOP / FS / tau))
        return amount * x[:steps] / x[:steps].std()

    # Under a slur the breath yields a little as the fingers move, over some 50 ms, and leans into the new note over
    # half that. Without it every note of the slur starts square.
    give = np.zeros(steps)
    for i in np.flatnonzero(slur):
        size = EASE * min(dur[i - 1] / FS / 0.2, dur[i] / FS / 0.2, 1.0)  # little in a quick run
        k = slice(max(0, int(on[i] // HOP) - 26), int(on[i] // HOP) + 14)
        x = (grid[k] - on[i]) / FS + 0.004
        give[k] = np.maximum(give[k], size * np.exp(-0.5 * (x / np.where(x < 0, INTO, OUT)) ** 2))
    breath = breath * np.exp(-give / np.clip(db, 10.0, 30.0))
    breath = np.minimum(breath, FULL[0])
    breath_out = breath * (1 + vibrato + drift(0.15, UNSTEADY)) * gate
    opening = opening * (1 + drift(0.12, 0.4 * UNSTEADY)) * (1 - nod)
    held = np.zeros(steps)
    for k in range(steps):
        if blow[k]:
            held[k] = 1.0 if tongue[k] >= 0.05 else held[k - 1] * np.exp(-HOP / FS / LETTING_GO) if k else 0.0
    # Not on the low notes: a pinched reed starts them in the upper octave.
    opening = opening * (1 - PINCH * held * np.clip((midi[lips] - 66) / 6, 0, 1))

    # In: open quickly, pull hard, stop before the tongue seats.
    draw = np.zeros(steps)
    e = np.flatnonzero(np.diff(np.r_[0, (written < 0).astype(int), 0]))
    for a, b in zip(e[::2], e[1::2]):
        k = np.arange(b - a)
        draw[a:b] = np.maximum(INHALE * np.clip(np.minimum(k + 1, b - a - k) * HOP / FS / 0.035, 0, 1), 1.0)

    when = np.unique(np.r_[grid, start, times, np.ravel(strokes).astype(int)])
    when = when[when < end]
    shade = [reed[m]["shade"] for m in midi[note]]
    lines, last, since_row = [], None, 0
    landing = np.array([a for a, _ in strokes] or [end])
    for t, r, k in zip(when, np.searchsorted(start, when, "right") - 1, np.minimum(when // HOP, steps - 1)):
        asked_pressure, force = float(rows[r][2]), rows[r][4]
        j = np.searchsorted(landing, t, "right") - 1
        if j >= 0 and t < strokes[j][1] and float(force) < LIGHT:
            force = str(LIGHT)
        pads, vent = keys[max(np.searchsorted(times, t, "right") - 1, 0)]
        i = lips[k]
        if pads == "7700480" and midi[i] == 65 and i and midi[i - 1] - 65 >= 9:
            pads, vent = "7634944", ()
        gap = opening[k] * 1e-6
        if asked_pressure < 0:
            p, gap = -max(draw[k], 1.0), opening0[k]
        else:
            p = min(breath_out[k], FULL[1]) if asked_pressure else 0.0
        if shade[k]:
            vent = shade[k].split() if (int(pads) >> int(shade[k].split()[0])) % 2 else ()
        state = " ".join([pads, f"{p:.0f}", f"{min(max(gap, 1e-4), 6.3e-4):.7f}", force, f"{firm[k]:.3f}", *vent])
        if state == last:
            continue
        if last:
            lines.append(f"{t - since_row} {last}\n")
        last, since_row = state, t
    lines.append(f"{end - since_row} {last}\n")
    out.mkdir()
    gestures = "".join(lines).encode()
    (out / "gestures").write_bytes(gestures)
    score["notes"] = [[*n[:5], bool(s)] for n, s in zip(notes, slur)]
    score["controls"] = hashlib.sha256(gestures).hexdigest()
    (out / "score.json").write_text(json.dumps(score, ensure_ascii=False))
    speaking = breath_out[blow & (gate > 0.9)]
    print(f"{count} notes, {slur.sum()} slurred; breath {speaking.min():.0f} to {speaking.max():.0f} Pa, "
          f"middle half {np.percentile(speaking, 25):.0f} to {np.percentile(speaking, 75):.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__.split("\n\n")[1])
    play(*map(Path, sys.argv[1:]))
