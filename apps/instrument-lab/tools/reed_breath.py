#!/usr/bin/env python3
"""One breath line, lips and tongue for a reed player: a second pass over the gestures of a score.

usage: reed_breath.py STUDY EMBOUCHURE.json PHRASING.tsv OUT

STUDY holds `gestures` and `score.json` as oboe.py --intake writes them. The fingerings, the shadings and the places
where the player inhales are kept. So are the slurs of the edition, except where PHRASING gives a tongue stroke between
two notes that the edition slurs, or slurs two that it separates (stroke_ms -1). OUT is a new folder for the same two files. This pass decides the rest:

CLOCK. PHRASING says when every note starts in the recording. The reed answers the tongue late, by a time that changes
with the key and with the note before, so the player tongues that much sooner and the note sounds in time. The lead of
each note was rehearsed on this model (`lead_ms`); without one it is the usual lead of its key (`slow_ms`). The score
still says when the notes sound.
TONGUE. PHRASING also says how long before the next note the player lets go of the old one, and the tongue stays on the
reed for that long. It comes down in its own time and leaves in its own time, but up to F sharp 4 it leaves at once:
those notes start an octave up on a reed that is let go slowly. The breath stands a little higher behind it, except up
to F 4: a pushed reed throws those an octave up. Blown hard, they start on looser lips. Each key has a least breath to
start on (`starts`); a note that was rehearsed with less of it, after the one before it, takes that share (`start_share`).
BREATH. Each note asks for a loudness: the phrase, its accent, one swell per slur, a little less as a slurred finger
moves. EMBOUCHURE holds the range map of this reed and bore, computed with the solver that plays the piece: which
breath gives which loudness on each fingering, as a listener in the hall hears it, and which lips keep it in tune. The
lungs join the requests into one line and cannot jump. What gathers behind the tongue for the next note stays out of the
one that still sounds, and a note that dies may sink below what a player can hold.
LIPS follow the breath, note by note. Under a slur the slit, which sets the pitch, goes with the finger; the support of
the lips comes after it, as slowly as a muscle does, but up into the high notes just before it. In a trill the FINGERS
of one stroke move together. Between E 5 and F 5 one finger trills, and lips and breath stay as they are.
VIBRATO is breath, jaw and lips together, in the mix that was rehearsed for each pitch on held notes (`bend`), and as
much of it as gives the depth that is wanted at that breath. PHRASING says how deep the player makes it in each third
of a note; where the recording gave no figure it opens through a slur and dies away.

Only the timing and the course of the phrase are read from the recording. Nothing here reads or changes a sound.
A gesture row is: frames pads pressure_Pa opening_m tongue_N support [hole stroke] [mouth area_m2 share volume_m3].
Negative pressure draws breath. `mouth` opens the lips for it. Without pressure the chest then lets go, at that share of its
passive pace, down to that volume above residual.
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
OWN = 2.4, 1.4  # how far the player asks a note to grow, below half a second and from 0.8 s; chest and hall blur it
# dB: up to F sharp 4 a tongued note starts on more breath than it goes on with. Asked for one level it fell 3.3 dB between
# 28 and 72 % of its length (31 notes at the instrument, 1.5 to 4.5; from G 4 up nothing), and 1 dB asked made 1.54.
# So the player blows against that, on notes of the lengths measured.
HOLDS = 3.3 / 1.54
COURSE = 0.1  # s between the readings of the longest notes
TAPER = 4.0  # dB a detached note eases before the tongue returns; nothing below 0.22 s, all of it from 0.42 s
LAND = 1.5  # dB softer after a slurred fall of a fifth
# A low tongued note under a light line. By what each key sounds like alone (`bright`), one that would stand STANDS phon over
# the notes round it is eased until it stands no more than LEFT over them, whole and above 2.7 kHz, by EASED dB at the most.
# Of twenty such notes at 4 phon and more, a blind listener heard seventeen stick out; softened under that, no gain was heard.
STANDS, LEFT, EASED = 4.0, (1.0, 0.0), 6.0
UNDER, NEAR, HELD = 5, 1.6, 0.9  # semitones it lies under them, s round it that count as its line, s from which it is the line itself
ROOM = 0.04, 0.03  # share of the range left unused at the soft end, above and up to G sharp 4
YIELDS = 0.03  # s in which the lips close again after they gave way at the tongue
SPEAKS, LETS = 0.08, 0.2  # s a note sounds before the breath may sink below what starts it, and s to get there
QUICK = 0.03, 0.06  # the same up to F sharp 4, where a note needs far more breath to start than to go on
LONG, LEAN = 0.6, 0.2  # s, a note that may sink though the next needs more breath, and s to lean into that one
FULL = 11900.0, 11990.0  # Pa, the hardest a player blows an oboe: the steady line, and with vibrato
# Pa by MIDI note, the least breath under a note that sounds: up to A 5 the mean of the softest two professionals blew
# there (Fuks & Sundberg 1996, Tables A5 and A6). On less the reed here hardly closed. From B flat 5 up it takes more.
SOFTEST = (62, 65, 70, 74, 77, 81, 82, 86), (3650.0, 3750.0, 3950.0, 4250.0, 4500.0, 4650.0, 5300.0, 5300.0)
DYING = 0.35  # share of a note after which it may sink below the softest breath that can be held
# How fast the chest goes from the breath of one slurred note to that of the next, and how fast it can change at all (s).
# With 0.25 s for the first, a slur came out on one breath and each key as loud as the reed makes it: note by note the
# loudness followed the wanted one at 0.59 (correlation), with these at 0.73, and the keys were 1.5 dB uneven, not 1.2.
CHEST, SMOOTH = 0.04, 0.04
AHEAD = 0.022  # s the breath leads the fingers
CHANGES = 0.025  # s, the time constant of a change of breath behind the tongue; 3 kPa then takes some 70 ms
OVER = 0.015  # the most breath too much, in log, that may be left when the tongue lets the reed go
WAITS = np.linspace(0, 8, 81)  # time constants of the chest, and how much of a change is still to come after them
REMAINS = -np.log((1 + WAITS) * np.exp(-WAITS))

# Lips and tongue
LIPS = 0.010  # s
SLIT = 0.010  # s, how fast the reed's opening follows a slurred finger: it sets the pitch
MUSCLE = 0.040  # s, how slowly the support of the lips follows where the new note wants more of it
# s: in a slur up to F sharp 5 or higher it goes this fast, and starts this far ahead of the finger. With the finger and
# at 40 ms, 35 such slurs were 24 cents flat 25 ms after the beat (the median), now 8. Starting 15 ms ahead bent the old
# note up by 11 to 22 cents.
PREPARED, AHEAD_OF = 0.010, 0.005
LOOSE = 0.008  # s, how fast they let go for a note that wants less
JAW = 0.02  # s before the fingers, slurring down to F sharp 4 or below
LIGHT = 0.272  # N, the tip of the tongue on the reed
# ms, the least it rests there between two notes: up to D 4, and above. After 14 ms the old note still rang when the reed
# opened, and D 4 could start with its octave on top; tried at 14 to 36 ms on five of them.
TOUCH = 26, 18
# s, how long the tongue takes to come down on the reed, and to leave it for notes up to the MIDI number given. Let go in
# one step the blades sprang open in 0.5 ms and sent a knock of 6 kPa down the bore ahead of the note. A clarinet's reed
# was filmed opening in about 9 ms (Almeida et al., ISMA 2019, Fig. 2). Which note bears how much was tried on the model:
# at 4 ms an A flat 4 after a loud E 5 hung on a higher register for 90 ms, whatever the lead. At 2 ms it speaks at once,
# and on less breath (4.5 kPa and not 5.5), so that a note that is to grow can start small.
LANDS = 0.008
LEAVES = (66, 0.0), (68, 0.002), (70, 0.004), (96, 0.008)
ROLL = 0.04, 0.045, 0.05  # s after the beat, a finger rolling back from a hole it covered whole
FRONT, SETTLES = 1.5, 0.025  # dB of breath behind the tongue above the note's own, and s in which it settles
LETTING_GO = 0.03  # s in which the lips take up the held note's grip once the tongue is off
READY = 0.04  # s in which breath and lips come back from the start of a slow note to the note itself
EASY = 0.16, 7200.0, 8200.0  # D 4 to F 4, where the breath is hard (Pa, from none to all of it), this much wider instead

# Vibrato
# The chest moves the breath and the jaw and lips move with it. On the high notes the pitch swing is nearly all theirs.
WIDTH, CENTS = 0.55, 3.0  # dB and cents either way, whichever is smaller: the chest's part
FULLY = 5.0  # cents either way for a full pulse where the recording gave no figure for the note
HALL = 1.33  # and where it did, this much more than was read there: the hall and the reading keep three quarters of a pulse
DEEP = 1.7  # the most the jaw and lips do in a pulse, against what is comfortable
RATE = 5.1, 0.7  # Hz, and Hz more where the phrase is full
WAIT, OPENING = 0.30, 0.38  # s
FADE = 0.20  # s, the pulse dies away over the end of a breath of notes

# The fingerings that this reed plays in tune, for those of the edition. Its cross fingerings for C sharp 5, E flat 5, F 5
# and F sharp 5 lie 50 to 85 cents flat on lips that suit their neighbours; the player had to pinch for each of them and
# let go again. On these the lips hardly move from D to G. A trill or a turn on E keeps the F with hole 16 shut, which is
# in tune on the lips of an E: one finger moves and the lips stay. D sharp 6 and E 6 take the first finger off or roll
# it: the cross fingerings of the edition left them with hardly any second harmonic.
F, TRILL_F = "7700484", "8224772"
USUAL = {"7667716": "8192004", "8224772": F, "7405572": F, "7438340": "7692292", "7699904": "7864352", "8126468": "7733252",
         "7692833": "7495712", "7696436": "7890976 5 0.25"}
LOW_B = 1 << 21  # for C 4 the low B hole stays open; the edition's hand closed it, and the note started an octave up
# The breath hardly gives as a slurred finger moves. With 3 dB the sound sank before the finger did, and every note of a
# slur seemed to start anew.
EASE, INTO, OUT = 0.5, 0.028, 0.013  # dB, s before the change, s after it
HAND = 0.0015  # s, spread of a finger's timing
INHALE = 2200.0  # Pa, a quick full breath: some 4 l/s through both corners of the mouth
# With SPARE s or more between blowing and blowing, the player gets rid of old air before drawing new. The mouth opens to
# GAPE (m²). From AFTER s past the note the chest falls back by itself, at the most to STALE of the vital capacity: the upper
# end of what wind players keep at the end of a phrase (Fuks & Sundberg 1998). It holds for HOLD s, and one half wave of effort
# fills it again in the time that the score gives a breath. A blind listener liked this better than the quick breath in seven
# of seven such rests. In shorter ones the quick breath won.
SPARE, GAPE, AFTER, STALE, HOLD = 1.0, 2.0e-4, 0.08, 0.52, 0.12
# m³ above residual left at the end of a phrase (3.7 to 3.9 litres before these rests in the take without this rule), and s
# that the chest loses in setting off and coming to rest.
REMAINING, SETS = 0.0038, 0.05
LUNGS = json.loads((Path(__file__).resolve().parents[3] / "data/anatomy/human/airway.json").read_text())
UNSTEADY = 0.010
TRILL = 4800.0  # Pa, the least breath through an E–F trill or turn: with less the F does not speak on the lips of the E
CARRY = 4600.0  # Pa, the least breath under a slur down to A 4 or lower; at 4000 the reed went out, at 5600 low ones came out 1 to 1.5 dB louder


def bell(sigma, half):
    k = np.exp(-0.5 * (np.arange(-half, half + 1) * HOP / FS / sigma) ** 2)
    return k / k.sum()


def smooth(x, k):
    return np.convolve(np.pad(x, len(k) // 2, "edge"), k, "valid")


def deep_breath(out, into):
    """A breath with `out` steps to let go in and `into` steps to draw in: the share of the chest's passive pace and the volume
    (m³) where it holds, so that it gets there in time, then the effort (Pa) and the opening of the mouth (m²) step by step.
    The effort is what fills the lungs again, by the law of `Thorax::inspiration`."""
    rest, tau, time = LUNGS["resting_m3"], LUNGS["release_s"], out * HOP / FS - SETS
    above = REMAINING - rest
    floor = max(STALE * LUNGS["vital_capacity_m3"], rest + above * np.exp(-time / tau))
    share = min(tau / time * np.log(above / (floor - rest)), 1.0)
    wave = np.sin(np.pi * (np.arange(into) + 0.5) / into)
    mouth = GAPE * np.where(np.arange(into) < into / 2, 1.0, np.minimum(3 * wave, 1.0))
    left, right = LUNGS["left_resistance_Pa_s_m3"], LUNGS["right_resistance_Pa_s_m3"]
    r = left * right / (left + right)
    low, high = 0.0, 5000.0
    for _ in range(30):
        p = (low + high) / 2 * wave
        drawn = (2 * p / (r + np.sqrt(r * r + 2 * 1.204 * p / (0.65 * mouth) ** 2))).sum() * HOP / FS
        low, high = (low, (low + high) / 2) if drawn > LUNGS["initial_m3"] - floor else ((low + high) / 2, high)
    return share, floor, high * wave, mouth


def recorded_clock(notes, starts):
    """From the study's time to the recording's. A note starts where the recording has it, the strokes close to
    a start keep their own pace, and the middle of the note gives way."""
    on = np.array([n[0] for n in notes], float)
    new = np.asarray(starts) * FS
    room = 0.35 * np.minimum(np.diff(on), np.diff(new))
    near = np.minimum(np.r_[room[0], room, room[-1]], 0.06 * FS)
    x = np.stack([on - near[:-1], on + near[1:]], 1).ravel()
    y = np.stack([new - near[:-1], new + near[1:]], 1).ravel()
    far = 1e9  # before the first note and after the last the clock runs on
    x, y = np.r_[x[0] - far, x, x[-1] + far], np.r_[y[0] - far, y, y[-1] + far]
    return lambda t: np.round(np.interp(t, x, y)).astype(int)


def read(study, marks, slow, own):
    """The study on the recording's clock, and how much sooner (s) the hand and the tongue go for each note."""
    score = json.loads((study / "score.json").read_text())
    starts = marks[:, 0]
    if len(starts) != len(score["notes"]):
        sys.exit("reed_breath: the phrasing does not belong to this score")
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
    # Some notes answer the tongue late. Tongue, fingers and breath go sooner by as much, and the note is in time.
    tongued = (np.array([not n[5] for n in score["notes"]]) | (marks[:, 7] > 0)) & (marks[:, 7] >= 0)
    early = np.array([own.get(i, slow.get(n[2], 0)) for i, n in enumerate(score["notes"])]) * tongued / 1000
    early = np.minimum(early, 0.3 * np.diff(starts, prepend=starts[0]))
    clock = recorded_clock(score["notes"], starts - early)
    for n in score["notes"]:
        n[0], n[1] = int(clock(n[0])), int(clock(n[0] + n[1]) - clock(n[0]))
    for dance in score["dances"]:
        dance[1] = max(int(clock(dance[1])), 0)
    score["seconds"] = int(np.ceil(clock(t) / FS))
    return np.maximum(clock(np.array(start)), 0), rows, score["seconds"] * FS, score, early


def trill_strokes(start, rows, notes, early, heard):
    """In these trills the finger moves when the recording's does, as often as that one. The study has the two fingerings
    and which comes first."""
    for i, ms in heard.items():
        on, off = notes[i][0], notes[i][0] + notes[i][1]
        q = np.flatnonzero((start >= on + 0.02 * FS) & (start < off - 0.02 * FS))
        held = {}
        for k in q:
            key = (rows[k][1], tuple(rows[k][6:]))
            held[key] = held.get(key, 0) + int(rows[k][0])
        first = (rows[q[0]][1], tuple(rows[q[0]][6:]))
        other = max((k for k in held if k != first), key=held.get)
        at = on + (early[i] + ms / 1000) * FS
        for t in at:  # a stroke falls between two steps of the study: the nearer one moves to it
            k = q[np.argmin(np.abs(start[q] - t))]
            start[k] = int(np.clip(t, start[k - 1] + 1, start[k + 1] - 1))
        for k in q:
            key = (first, other)[np.searchsorted(at, start[k] + 1) % 2]
            rows[k][1], rows[k][6:] = key[0], list(key[1])


def finger_turns(start, end, rows, notes):
    """Give trills and turns on E 5 the F that one finger plays. Returns the notes with such an ornament, and from when
    to when the finger moves in each."""
    turned = np.zeros(len(notes), bool)
    moves = {}
    at = np.r_[start, end]
    on = np.array([n[0] for n in notes])
    fs = np.array([r[1] == F for r in rows])
    for a, b in np.flatnonzero(np.diff(np.r_[False, fs, False])).reshape(-1, 2):
        i = np.searchsorted(on, (at[a] + at[b]) / 2, "right") - 1
        turned[i] |= notes[i][2] == 76 and at[a] > on[i] + 0.01 * FS
        for k in range(a, b):
            if turned[i]:
                rows[k][1] = TRILL_F
        if turned[i]:
            moves[i] = moves.get(i, (at[a],))[0], at[b]
    return turned, moves


def finger_changes(start, rows, notes, slur, practised, end, behind, joined, closer):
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
    # lands. One that comes down with the note leaves a hole open just long enough to start it an octave up. So do
    # fingers that are down before the tongue, on the last breath of the old note.
    for i, touch in behind.items():
        if notes[i][2] <= 64 and notes[i - 1][2] > notes[i][2]:
            q = np.flatnonzero((times > touch - 0.03 * FS) & (times < notes[i][0] + 0.01 * FS))
            times[q] = touch + 1 + np.arange(len(q))
    for i, (old, touch, off) in closer.items():
        if notes[i][2] > 64 or notes[i - 1][2] <= notes[i][2]:
            q, just = (times >= old) & (times < off), (times >= old - 0.02 * FS) & (times < old)
            times[q] = touch + (times[q] - old) * (off - touch) // (off - old)
            times[just] += touch - old
    # Where the edition has the tongue and the recording slurs, the fingers no longer go ahead behind it.
    for i in np.flatnonzero(joined):
        q = np.flatnonzero((times > notes[i][0] - 0.06 * FS) & (times < notes[i][0] + 0.01 * FS))
        if len(q):
            times[q] += int(round(notes[i][0] - 0.011 * FS - times[q].mean()))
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


def in_its_time(lines, on, midi):
    """The same rows with a tongue that comes and goes in its own time. Its force follows a straight line, centred where
    it used to jump, in steps of a millisecond. A stroke for a note that needs the quick tongue stays as it is."""
    rows = [line.split() for line in lines]
    at = np.cumsum([0] + [int(r[0]) for r in rows])
    down = np.array([float(r[4]) >= 0.05 for r in rows])
    edge = np.diff(np.r_[False, down, False].astype(int))
    lands, leaves = at[np.flatnonzero(edge > 0)], at[np.flatnonzero(edge < 0)]
    force = np.array([float(r[4]) for r in rows])
    ramps = []
    for n, (a, b) in enumerate(zip(lands, leaves)):
        i = int(np.argmin(np.abs(on - b)))
        takes = next(s for top, s in LEAVES if midi[i] <= top)
        if not takes or b >= at[-1]:
            continue
        before = leaves[n - 1] if n else 0
        after = lands[n + 1] if n + 1 < len(lands) else at[-1]
        for t, s, f, lo, hi in ((a, LANDS, (0, 1), before, (a + b) // 2), (b, takes, (1, 0), (a + b) // 2, after)):
            width = int(s * FS)
            x = max(t - width // 2, lo)
            if t > 0 and x < min(x + width, hi):
                ramps.append((x, min(x + width, hi), width, *f))
    cuts = np.unique(np.r_[at, [t for x, y, *_ in ramps for t in (*range(x, y, 48), y)]].astype(int))
    held = np.searchsorted(at, cuts[:-1], "right") - 1
    new = []
    n = 0
    for x, y, k in zip(cuts, cuts[1:], held):
        while n < len(ramps) and ramps[n][1] <= x:
            n += 1
        r = list(rows[k])
        r[0] = str(y - x)
        if n < len(ramps) and ramps[n][0] <= x:
            a, _, width, u, v = ramps[n]
            r[4] = f"{LIGHT * (u + (v - u) * min(((x + y) / 2 - a) / width, 1)):.4f}"
        new.append(" ".join(r) + "\n")
    return new


def play(study, embouchure, phrasing, out):
    card = json.loads(embouchure.read_text())
    reed = {int(m): c for m, c in card["range"].items()}
    # The player balances the keys by ear, in the hall: some arrive there louder than the reed alone would say.
    for m, louder in card.get("hall_db", {}).items():
        for c in (reed[int(m)], reed[int(m)].get("fade", {})):
            c.update({"L": [v + louder for v in c["L"]]} if c else {})
    for c in reed.values():
        c["starts"] = c.get("softest_start", c["P"][0])
        if "fade" in c:  # a reed that sounds keeps going on less breath than it needs to start
            more = c.pop("fade")
            more["S"] = [(c["L"][0] - more["L"][0]) / np.log(c["P"][0] / more["P"][0])] * len(more["P"])
            for k in {"P", "G", "L", "U", "S", "Q"} & c.keys():
                c[k] = more.get(k, [c[k][0]] * len(more["P"])) + c[k]
    table = [line.split("\t") for line in phrasing.read_text().splitlines() if line and line[0] not in "#s"]
    marks = np.array([[float(x) for x in line[:10]] for line in table])
    slow = {int(m): c["slow_ms"] for m, c in card["range"].items() if "slow_ms" in c}
    # Rehearsed on the model: how much sooner (ms) the tongue goes for this very note, after the one before it.
    own = {i: float(line[13]) for i, line in enumerate(table) if len(line) > 13 and line[13] != "-"}
    # Rehearsed on the model: how much of the key's usual starting breath this very note needs, after the one before it.
    eased = {i: float(line[14]) for i, line in enumerate(table) if len(line) > 14 and line[14] != "-"}
    start, rows, end, score, early = read(study, marks, slow, own)
    heard = {i: np.array([float(x) for x in line[12].split(",")]) for i, line in enumerate(table) if "," in line[12]}
    trill_strokes(start, rows, score["notes"], early, heard)
    joined = marks[:, 7] < 0
    rests = np.where(marks[:, 1] <= 62, *TOUCH)
    marks[:, 7] = np.where(marks[:, 7] > 0, np.maximum(marks[:, 7] - 1000 * early, rests), 0)
    notes = score["notes"]
    course = {i: np.array([float(x) for x in line[10].split(",")]) for i, line in enumerate(table) if "," in line[10]}
    deep = {i: np.array([float(x) for x in line[11].split(",")]) for i, line in enumerate(table) if "," in line[11]}
    if (marks[:, 1] != [n[2] for n in notes]).any():
        sys.exit("reed_breath: the phrasing does not belong to this score")
    slur = np.array([bool(n[5]) for n in notes]) | joined
    slur[0] = False
    count = len(notes)
    on = np.array([n[0] for n in notes])
    dur = np.array([n[1] for n in notes])
    midi = np.array([n[2] for n in notes])
    for i in np.flatnonzero(joined):  # the edition separates these and the recording slurs them
        for k in np.flatnonzero((start > on[i] - 0.08 * FS) & (start < on[i])):
            rows[k][4] = "0"
        dur[i - 1] = on[i] - on[i - 1]
    steps = end // HOP
    grid = np.arange(steps) * HOP
    row = np.searchsorted(start, grid, "right") - 1
    column = lambda k: np.array([float(r[k]) for r in rows])[row]
    written, opening0, tongue = (column(k) for k in (2, 3, 4))
    note = np.clip(np.searchsorted(on, grid + HOP // 2, "right") - 1, 0, None)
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
    strokes = [(int(on[i] - marks[i, 7] * FS / 1000), int(on[i])) for i in np.flatnonzero(marks[:, 7] > 0)]
    behind = dict(zip(np.flatnonzero(marks[:, 7] > 0).tolist(), (a for a, _ in strokes)))
    slur[marks[:, 7] > 0] = False
    # The study rests the tongue some 40 ms at every join. Where the recording says when the old note stops, the tongue
    # comes no sooner than that, and the fingers that moved behind it move behind the shorter stroke. Up to F sharp 4 it
    # keeps the study's rest: sooner, the air of a higher note before still rings, and the low one starts on its octave.
    closer = {}
    force = np.array([float(r[4]) for r in rows])
    for i, a in behind.items():
        r = np.searchsorted(start, on[i] - 1, "right") - 1
        if midi[i] <= 66 or force[r] < 0.05:
            continue
        while r > 0 and force[r - 1] >= 0.05:
            r -= 1
        if a - 0.05 * FS < start[r] < a:  # longer, and it waits for a new breath
            closer[i] = int(start[r]), a, int(on[i])
            for k in range(r, np.searchsorted(start, a)):
                rows[k][4] = "0"
            tongue[int(np.ceil(start[r] / HOP)) : int(np.ceil(a / HOP))] = 0
    for a, b in strokes:
        k = slice(int(np.ceil(a / HOP)), int(np.ceil(b / HOP)))
        tongue[k] = np.maximum(tongue[k], LIGHT)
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
    much = np.interp(length, [0.5, 0.8], OWN)[note]
    swell = np.where(shaped, np.clip(much * own, -9, 5), SWELL * swell)
    for i, c in course.items():  # the longest notes go somewhere more than once
        swell[note == i] = OWN[1] * np.interp(age[note == i], COURSE * (np.arange(len(c)) + 0.5), c)
    sinks = ~slur * np.r_[~slur[1:], True] * (midi <= 66) * np.interp(length, [0.22, 0.3, 0.6, 0.9], [0, 1, 1, 0])
    swell = swell + HOLDS * sinks[note] * (x - 0.5) / 0.44
    asked = MIDDLE + PHRASE * card["phrase_step_db"] * (phrase - 0.6) + ACCENT * marks[:, 3][note] + swell
    alone = np.r_[~slur[1:], True] * (rise == 0) * (dur < 0.5 * FS) * np.clip((length - 0.22) / 0.2, 0, 1)
    asked = asked - TAPER * alone[note] * np.clip((x - 0.25) / 0.65, 0, 1)

    turned, moves = finger_turns(start, end, rows, notes)

    # The breath each fingering can use, Pa.
    soft, loud = np.zeros(count), np.zeros(count)
    for i, m in enumerate(midi):
        a, b = reed[m]["slurred_Pa" if slur[i] and "slurred_Pa" in reed[m] else "starts"], reed[m]["P"][-1]
        soft[i], loud[i] = a * (b / a) ** ROOM[int(m <= 68)] * (1.0 if slur[i] else eased.get(i, 1.0)), b
    loud = np.minimum(loud, FULL[0])
    # A slur that falls onto the longer tube needs the breath that starts a reed, not only the breath that keeps one going.
    down = np.r_[False, slur[1:] & (midi[1:] < midi[:-1]) & (midi[1:] <= 69)]
    sounds = np.interp(midi, *SOFTEST)
    soft = np.maximum(np.where(down, np.maximum(soft, CARRY), soft), sounds)
    soft = np.where(turned, np.maximum(soft, TRILL), soft)
    # Once it sounds, the reed is let down below that. Before a slurred note it stays ready for the next.
    # A long one may sink, and leans into the next at its end.
    least = np.maximum([min(reed[m].get("holds_Pa", reed[m]["P"][0]), s) for m, s in zip(midi, soft)], sounds)
    ready = np.maximum(least, np.minimum(soft, np.r_[slur[1:], False] * np.r_[soft[1:], 0.0]))
    leans = np.where(length[note] < LONG, 1.0, np.clip((age - length[note]) / LEAN + 1.5, 0, 1))
    least = np.exp(np.log(least[note]) * (1 - leans) + np.log(ready[note]) * leans)
    settles = [reed[m].get("settles_s", QUICK if m <= 66 else (SPEAKS, LETS)) for m in midi]
    speaks, lets = np.array(settles)[note].T
    sunk = np.clip((age - speaks) / lets, 0, 1)
    least = np.exp(np.log(soft[note]) * (1 - sunk) + np.log(least) * sunk)
    # Those pressures were held. A note that dies before the tongue or a rest goes on through them, down to the least
    # on which the reed still beats in tune.
    dying = (np.r_[~slur[1:], True] & (length > 0.2))[note] * np.clip((x - DYING) / 0.5, 0, 1)
    faint = np.array([1.03 * reed[m]["P"][0] for m in midi])[note]
    least = np.exp(np.log(least) * (1 - dying) + np.log(np.minimum(faint, least)) * dying)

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

    def blown(j, level, low=None):
        """log breath that gives note j this loudness"""
        j = np.atleast_1d(j)
        level = np.broadcast_to(np.atleast_1d(level), j.shape)
        p = np.zeros(j.shape)
        for m in np.unique(midi[j]):
            k = midi[j] == m
            p[k] = np.interp(level[k], reed[m]["L"], np.log(reed[m]["P"]))
        return np.clip(p, np.log(soft[j] if low is None else low), np.log(loud[j]))

    # On more breath a reed gains brightness faster than loudness, and a low key more than a high one: struck on the same
    # request, a low note barks out of a light line. The player knows the keys and gives such a note less.
    began = (on // HOP).astype(int)
    first = np.array([even[a : a + max(1, int(min(d, 0.25 * FS) // HOP))].mean() for a, d in zip(began, dur)])
    swells = np.array([max(even[b : b + 50].mean() for b in range(a, max(a + 1, a + int(d // HOP) - 49), 10)) for a, d in zip(began, dur)])
    keeps = np.log(np.maximum([min(reed[m].get("holds_Pa", reed[m]["P"][0]), s) for m, s in zip(midi, soft)], sounds))

    def alone(j, level, low=None):
        """phon of note j in the hall, whole and above 2.7 kHz, played by itself on the breath for this loudness"""
        c = card["bright"].get(str(midi[j]))
        return np.array([np.interp(blown(j, level, low)[0], np.log(c["P"]), c[k]) for k in ("whole", "high")]) if c else np.full(2, np.nan)

    heard = np.array([alone(j, v) for j, v in enumerate(first)])
    ease = np.zeros(count)
    for j in np.flatnonzero(~slur & (midi <= 71) & (dur <= HELD * FS) & np.isfinite(heard[:, 0])):
        near = [i for i in range(max(0, j - 10), min(count, j + 11)) if i != j and abs(on[i] - on[j]) < NEAR * FS and np.isfinite(heard[i, 0])]
        if len(near) < 3 or max(np.median(midi[near]) - midi[j], midi[j - 1] - midi[j] if j else 0) < UNDER:
            continue
        line, most = np.median(heard[near], 0), max(first[j], swells[j])
        if alone(j, most, keeps[j])[0] - line[0] < STANDS:
            continue
        while ease[j] < EASED and (alone(j, most - ease[j], keeps[j]) > line + LEFT).any() and blown(j, most - ease[j], keeps[j])[0] > keeps[j] + 0.01:
            ease[j] += 0.25
    even = even - ease[note]

    target = blown(note, even, least)
    for k in np.flatnonzero(waiting)[::-1]:  # behind the tongue, blow for the note to come
        j = note[k]
        if j + 1 < count and on[j + 1] - grid[k] < 0.16 * FS:
            target[k] = blown(j + 1, even[min(k + int((on[j + 1] - grid[k]) / HOP) + 1, steps - 1)])[0]
    coming = np.zeros(steps, bool)
    for j in range(1, count):  # a tongued leap down, or a low note that is eased: the breath is falling before the high note ends
        at = int(on[j] // HOP)
        if (midi[j - 1] - midi[j] >= 9 or ease[j] > 0) and (tongue[max(0, at - 8) : at + 1] >= 0.05).any():
            a = max(int(on[j - 1] // HOP) + 4, at - int(0.055 * FS / HOP))
            b = min(at + int(0.06 * FS / HOP), steps)
            q = blown(np.full(b - at, j), even[at:b] - 3.0)
            coming[a:at] = True
            target[a:at] = np.minimum(target[a:at], q[0])
            target[at:b] = q
    # Within a slur the chest moves slower than the fingers: it goes from the breath of one note to that of the next in
    # its own time, and how loud a quick note comes out is the instrument's doing. What a note does inside stays.
    for a, b in zip(edges[:-1], edges[1:]):
        k = np.arange(a, b)[blow[a:b] & ~waiting[a:b]]
        if len(k) < 2 or note[k[0]] == note[k[-1]]:
            continue
        which = note[k] - note[k[0]]
        own = (np.bincount(which, target[k]) / np.maximum(np.bincount(which), 1))[which]
        target[k] += smooth(own, bell(CHEST, int(4 * CHEST * FS / HOP))) - own
        target[k] = np.clip(target[k], np.log(least[k]), np.log(loud[note[k]]))
    g = np.exp(-0.5 * (np.arange(-60, 61) * HOP / FS / SMOOTH) ** 2)
    # What stands behind the tongue belongs to the next note. The sounding one keeps its own line until the tongue
    # lands, and the chest changes over from there. Smoothed across the tongue, a dying note swelled into its stop.
    line = np.zeros(steps)
    lands = np.flatnonzero(waiting & ~np.r_[False, waiting[:-1]] & np.r_[False, blow[:-1]])
    parts = np.r_[0, lands, steps]
    for a, b in zip(parts[:-1], parts[1:]):
        some, what = blow[a:b] * 1.0, target[a:b] * blow[a:b]
        if b < steps and b - a > 1:  # carry its course on past the stop, so that a fall arrives with the tongue
            m = min(60, b - a - 1)
            what = np.r_[what, 2 * what[-1] - what[-2 : -2 - m : -1]]
            some = np.r_[some, some[-2 : -2 - m : -1]]
            what[b - a :] *= some[b - a :]
        size = np.convolve(what, g)[60 : 60 + b - a], np.convolve(some, g)[60 : 60 + b - a]
        line[a:b] = size[0] / np.maximum(size[1], 1e-9)
    for a in lands:
        after = np.arange(a, min(a + int(0.25 * FS / HOP), steps))
        excess, starts = line[a - 1] - line[a], a + int(round(AHEAD * FS / HOP))
        if excess > OVER:  # to less breath it goes in time: a reed let go on too much starts sharp, a low one an octave up
            lead = np.interp(np.log(excess / OVER), REMAINS, WAITS) * CHANGES * FS / HOP
            lead -= np.argmin(np.r_[waiting[after], False])
            starts -= int(np.clip(lead, 0, min(0.06 * FS / HOP, 0.4 * dur[note[a - 1]] / HOP)))
            x = np.arange(max(a - starts, 0)) * HOP / FS / CHANGES
            line[a - len(x) : a] -= excess * (1 - (1 + x) * np.exp(-x))
        x = np.maximum(after - starts, 0) * HOP / FS / CHANGES
        line[after] += excess * (1 + x) * np.exp(-x) * np.cumprod(blow[after])
        gone = after[~waiting[after]]
        if len(gone):  # as the tongue leaves there is at least the breath that starts the reed, and no longer than that
            j = note[gone[0]]
            k = after[(after >= gone[0] - 4) & (note[after] == j)]
            line[k] = np.maximum(line[k], np.log(least[k]))
    # The breath stands a little stronger behind the tongue than the note will need, and settles once it is off.
    front = np.zeros(steps)
    for k in range(steps):
        front[k] = 1.0 if waiting[k] else front[k - 1] * np.exp(-HOP / FS / SETTLES) if k else 0.0
    # Not on the lowest notes, which jump an octave when they are pushed.
    # How much breath those dB take is read from the key's own loudness where it is blown. At its loudest a reed hardly
    # answers more breath: by the slope there C sharp 5 began on half as much again.
    push = np.zeros(steps)
    for k in np.flatnonzero(front > 0.01):
        j = note[k]
        if waiting[k] and j + 1 < count and on[j + 1] - grid[k] < 0.16 * FS:
            j += 1
        c = reed[midi[j]]
        push[k] = FRONT * np.clip((midi[j] - 65) / 4, 0, 1) / np.interp(line[k], np.log(c["P"]), c["S"])
    line = line + push * front
    breath = np.exp(np.where(blow, line, 0.0))
    q = int(round(AHEAD * FS / HOP))
    still = np.r_[blow[q:], np.zeros(q, bool)]
    breath = np.where(blow, np.where(still, np.r_[breath[q:], breath[-1:].repeat(q)], breath), 0.0)
    breath = np.clip(breath, np.where(coming, 0.0, least * 0.985), loud[note] * 1.02)
    k = np.ones(5) / 5
    near = np.maximum(np.convolve(blow * 1.0, k, "same"), 0.2)
    breath = np.where(blow, np.convolve(np.where(blow, breath, 0), k, "same") / near, 0)
    # Lips. Behind the tongue they are set for the coming note. In a slur they go with the fingers.
    lips = note.copy()
    for k in np.flatnonzero(tongue >= 0.05):
        j = note[k]
        if j + 1 < count and on[j + 1] - grid[k] < 0.08 * FS:
            lips[k] = j + 1
    climbs = slur & (midi >= 78) & (np.r_[128, midi[:-1]] < midi)
    for i in range(1, count):
        if slur[i] and midi[i] <= 66 and midi[i - 1] > midi[i]:
            k = int(on[i] // HOP)
            lips[max(0, k - int(round(JAW * FS / HOP))) : k] = i
        elif climbs[i]:
            k = int(on[i] // HOP)
            lips[max(0, k - int(round(AHEAD_OF * FS / HOP))) : k] = i
    # A trill or a turn changes the fingering inside a written note. The lips belong to the note that sounds.
    times, keys = finger_changes(start, rows, notes, slur, card["practised_slurs_ms"], end, behind, joined, closer)
    which = np.maximum(np.searchsorted(times, grid + HOP // 2, "right") - 1, 0)
    pads_now = np.array([int(k[0]) for k in keys])[which]
    partly = np.array([bool(k[1]) for k in keys])[which]  # a key on its way down, not a fingering of its own
    plays = {}
    for i in range(count):
        plays.setdefault(int(pads_now[min(int((on[i] + 0.6 * dur[i]) // HOP), steps - 1)]), []).append(int(midi[i]))
    usual = {k: max(set(m), key=m.count) for k, m in plays.items() if len(m) > 4}
    sounding = midi[lips].copy()
    turns = np.flatnonzero(np.diff(pads_now)) + 1
    for a, b in zip(np.r_[0, turns], np.r_[turns, steps]):
        m, j = usual.get(int(pads_now[a])), note[b - 1]
        # The first stroke of a turn begins with the note: the lips are ready for it as early as for any other.
        opens = grid[a] < on[j] + 0.01 * FS
        if (m in reed and (b - a) * HOP >= 0.035 * FS and on[j] - 0.02 * FS < grid[a] and 0 < abs(m - midi[j]) <= 4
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
        support = PREPARED if climbs[lips[k]] else MUSCLE
        b += follow(support if 0 <= firm[k] - b < 0.5 else LOOSE) * (firm[k] - b)
        opening[k], firm[k] = np.exp(a) * max(breath[k], 1000.0), b
    # As the tongue leaves, the lips may give a little and close again: some notes then start in tune (`yields`).
    for i, m in enumerate(midi):
        if not slur[i] and "yields" in reed[m]:
            near = int(on[i] // HOP) + np.arange(-int(0.06 * FS / HOP), int(0.06 * FS / HOP))
            shut = near[tongue[np.clip(near, 0, steps - 1)] >= 0.05]
            k = np.arange(shut[0], min(shut[-1] + int(0.2 * FS / HOP), steps)) if len(shut) else near[:0]
            opening[k] *= np.exp(np.log1p(reed[m]["yields"]) * np.exp(-np.clip(k - shut[-1], 0, None) * HOP / FS / YIELDS)) if len(k) else 1

    # Vibrato belongs to one breath of notes. It waits, opens while the slur goes on, and lets go before the
    # tongue comes back. It does not start again when a finger moves.
    def wander(tau, noise=None):
        w = np.convolve(rng.standard_normal(steps) if noise is None else noise, np.exp(-0.5 * (np.arange(-int(3 * tau * FS / HOP),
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
    # How deep the player makes it is a choice for each note. Where the recording shows it, that is the pulse.
    builds = np.full(steps, 0.13)  # s, how soon the pulse is as deep as it is meant to be
    for i, c in deep.items():
        k = note == i
        builds[k] = 0.045
        wave[k] = HALL * np.interp(along[k], (np.arange(len(c)) + 0.5) / len(c), c) / FULLY * np.interp(age[k], [0, 0.1], [0.3, 1])
    # A finger that trills does it on still lips. Where a pulse let them go, the F came out half way to the E.
    for i, (a, b) in moves.items():
        k = (note == i) & (grid > a - 0.1 * FS) & (grid < b)
        wave[k], builds[k] = 0.0, 0.03
    rate = RATE[0] + RATE[1] * full + 0.85 * wander(0.3) + 0.25 * np.clip(since - 0.3, 0, 1.2)
    phase = 2 * np.pi * np.cumsum(rate) * HOP / FS
    fresh = np.r_[False, (tongue[:-1] >= 0.05) & (tongue[1:] < 0.05)]
    grown, v = np.zeros(steps), 0.0
    for k in range(steps):
        v = (0.35 * v if fresh[k] else v) if blow[k] else 0.0
        v += HOP / FS / builds[k] * (wave[k] - v)
        grown[k] = v
    slope = lambda what, m, p: at_breath(m, max(p, 1000.0), reed[m][what])
    flat = np.ones(25) / 25
    db = smooth(np.maximum([slope("S", m, p) for m, p in zip(midi[note], breath)], 8.0), flat)
    cents = smooth(np.maximum([abs(slope("Q", m, p)) for m, p in zip(midi[note], breath)], 1.0), flat)
    width = np.minimum(np.minimum(WIDTH / db, CENTS / cents), 0.09)
    # No two swings are alike. Where the recording gave the depth, one swing differs from the next and the note as a
    # whole keeps the depth it was given.
    noise, told = rng.standard_normal(steps), np.isin(note, list(deep))
    uneven = np.where(told, 0.25 * wander(0.07, noise), 0.35 * wander(0.25, noise))
    turn = (1 + uneven).clip(0.2) * (np.sin(phase) + 0.12 * np.sin(2 * phase + 0.6))
    vibrato = width * np.minimum(grown, 1.3) * turn
    # "bend" is what jaw, lips and breath do together in a pulse, and how many cents that gave on a held note at each
    # breath: once as far as is comfortable, once DEEP times that.
    jaw, grip, puff = np.array([[reed[m]["bend"][k] for k in ("jaw", "lips", "breath")] for m in midi])[note].T
    left_over = np.maximum(FULLY * grown - cents * width * np.minimum(grown, 1.3), 0)
    first, last = np.zeros(steps), np.zeros(steps)
    for m in np.unique(midi):
        k, b = midi[note] == m, reed[m]["bend"]
        first[k], last[k] = (np.interp(breath[k], b["P"], c) for c in b["cents"])
    more = np.clip((left_over - first) / np.maximum(last - first, 1.0), 0, 1) * (last > first)
    share = smooth(np.minimum(left_over / first, 1.0) + (DEEP - 1) * more, flat) * turn.clip(-1.3, 1.3)
    nod, grip = smooth(jaw, flat) * share, smooth(grip, flat) * share
    vibrato += smooth(puff, flat) * share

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
    firm = np.clip(firm + grip, 0, 2.5)  # as far as the lips can take hold
    held = np.zeros(steps)
    for k in range(steps):
        if blow[k]:
            held[k] = 1.0 if tongue[k] >= 0.05 else held[k - 1] * np.exp(-HOP / FS / LETTING_GO) if k else 0.0
    # The lips do not pinch behind the tongue: that let the high partials in before the note. Blown hard, the low notes
    # begin on lips a little looser than they will be, but for C 4, whose fundamental that drowns.
    hard = np.clip((breath - EASY[1]) / (EASY[2] - EASY[1]), 0, 1) * (midi[lips] >= 62) * (midi[lips] <= 65)
    opening = opening * (1 + EASY[0] * held * hard)
    # Some notes start slowly on this reed: their octave sounds first and the fundamental comes 20 to 50 ms behind it.
    # For those the player has a wider slit, more breath and firmer lips ready behind the tongue (`starts`, as shares of
    # the note's own slit and breath, and in lip support), and lets go of them once the tongue is off.
    # Where the tongue is off more than 10 ms before the fingers change, the reed starts on the note before: another
    # start is right there (`starts_ahead`).
    ready = np.array([(0, 0, 0) if s else (card.get("starts_ahead", {}) if e > 0.010 else {}).get(
        str(m), card["starts"].get(str(m), (0, 0, 0))) for m, s, e in zip(midi, slur, early)])[lips]
    held = 0.0
    for k in range(steps):
        held = (1.0 if tongue[k] >= 0.05 else held * np.exp(-HOP / FS / READY)) if blow[k] else 0.0
        wider, more_breath, firmer = ready[k] * held
        if more_breath > 0:  # no further than the map goes: a loud E 4 blown past it began on its octave
            share = np.clip((loud[lips[k]] / max(breath_out[k], 1.0) - 1) / more_breath, 0, 1)
            wider, more_breath = wider * share, more_breath * share
        opening[k], breath_out[k] = opening[k] * (1 + wider), breath_out[k] * (1 + more_breath)
        firm[k] = np.clip(firm[k] + firmer, 0, 2.5)

    # In: open quickly, pull hard, stop before the tongue seats.
    draw, mouth = np.zeros(steps), [""] * steps
    e = np.flatnonzero(np.diff(np.r_[0, (written < 0).astype(int), 0]))
    for a, b in zip(e[::2], e[1::2]):
        k = np.arange(b - a)
        draw[a:b] = np.maximum(INHALE * np.clip(np.minimum(k + 1, b - a - k) * HOP / FS / 0.035, 0, 1), 1.0)
        blown = np.flatnonzero(blow)
        silent = np.min(blown[blown >= b], initial=steps) - np.max(blown[blown < a], initial=-1) - 1
        goes = int(np.ceil((on[note[a]] + dur[note[a]] + AFTER * FS) / HOP))
        out_steps = a - int(HOLD * FS / HOP) - goes
        if silent * HOP < SPARE * FS or out_steps * HOP < 0.2 * FS:
            continue
        # A long rest: old air first, with the lips apart until the new breath is in.
        share, floor, effort, apart = deep_breath(out_steps, b - a)
        draw[a:b] = np.maximum(effort, 1.0)
        for j in range(goes, a):
            mouth[j] = f" mouth {GAPE * min((j - goes + 1) * HOP / FS / 0.06, 1):.7f} {share:.3f} {floor:.6f}"
        for j in range(a, b):
            mouth[j] = f" mouth {apart[j - a]:.7f} 0 0"

    # A finger slurring down to E 4 covers its hole whole and then rolls back to the share that keeps the note in tune.
    # Landing on that share, it left the octave on top for 90 ms after F 4.
    down = np.flatnonzero(slur & (midi == 64) & (np.r_[0, midi[:-1]] > 64))
    hole = int((reed[64]["shade"] or "0").split()[0])
    was = [int(keys[np.searchsorted(times, on[i] - 0.04 * FS, "right") - 1][0]) >> hole & 1 for i in down]
    falls = on[down[np.array(was, int) == 0]]
    rolls = (falls[:, None] + np.array(ROLL) * FS).astype(int).ravel()

    when = np.unique(np.r_[grid, start, times, np.ravel(strokes).astype(int), rolls])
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
        j = np.searchsorted(falls, t + 0.03 * FS, "right") - 1
        if vent and j >= 0 and int(vent[0]) == hole and t < falls[j] + ROLL[-1] * FS:
            back = np.searchsorted(ROLL, (t - falls[j]) / FS + 1e-9, "right") / len(ROLL)
            vent = (vent[0], f"{1 + (float(vent[1]) - 1) * back:.2f}") if back else ()
        state = " ".join([pads, f"{p:.0f}", f"{min(max(gap, 1e-4), 6.3e-4):.7f}", force, f"{firm[k]:.3f}", *vent]) + mouth[k]
        if state == last:
            continue
        if last:
            lines.append(f"{t - since_row} {last}\n")
        last, since_row = state, t
    lines.append(f"{end - since_row} {last}\n")
    lines = in_its_time(lines, on, midi)
    out.mkdir()
    gestures = "".join(lines).encode()
    (out / "gestures").write_bytes(gestures)
    # The score says when a note sounds, and the one before it lasts until then.
    late = np.round(early * FS).astype(int).tolist()
    meets = [e if a[0] + a[1] == b[0] else 0 for a, b, e in zip(notes, notes[1:], late[1:])] + [0]
    score["notes"] = [[n[0] + e, n[1] - e + m, *n[2:5], bool(s)] for n, e, m, s in zip(notes, late, meets, slur)]
    score["controls"] = hashlib.sha256(gestures).hexdigest()
    (out / "score.json").write_text(json.dumps(score, ensure_ascii=False))
    speaking = breath_out[blow & (gate > 0.9)]
    print(f"{count} notes, {slur.sum()} slurred; breath {speaking.min():.0f} to {speaking.max():.0f} Pa, "
          f"middle half {np.percentile(speaking, 25):.0f} to {np.percentile(speaking, 75):.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__.split("\n\n")[1])
    play(*map(Path, sys.argv[1:]))
