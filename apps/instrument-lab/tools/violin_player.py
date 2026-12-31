"""Interpret Bach's written voices as one right hand and four finger stops."""
from itertools import groupby
from pathlib import Path

import numpy as np

from bounded_travel import travel
from cello_prelude import even_bow, hair_plan

PHRASE_DATA = Path(__file__).resolve().parents[3]/"data/instruments/phrases"
SCORE = PHRASE_DATA/"bwv1004.tsv"
# One performance of the piece: when its beats fall, and how loud it is inside
# each held note and against the marks below. Read from the recital named in
# bwv1004.md, note by note. Each table says how.
PULSE = PHRASE_DATA/"bwv1004-chaconne-pulse.tsv"
SWELLS = PHRASE_DATA/"bwv1004-chaconne-swells.tsv"
# How far and how fast the finger rolls in it, note by note.
VIBRATO = PHRASE_DATA/"bwv1004-chaconne-vibrato.tsv"
OPEN = (55, 62, 69, 76)
# The two highest open pitches would break solid PX 0314 wires.
GOLD_OPEN = (55, 62, 64, 66)
# The stopped final D leaves the open D free to ring sympathetically.
# Continue integrating the same assembly after the hand has let go.
RING_MS = 5000
# One transfer between adjacent supports, including the 18 ms approach.
HANDOVER_MS = 32
# Askenfelt's two violinists bowed forte at 18 and 20 mm with 2.3 and 1.7 N,
# piano at 42 mm with .5 and .4 N. On the straight line between those means
# (in logarithms) a weight of .97 N belongs at 28 mm. The effort gives this
# plan that weight on average. They moved with the dynamics. One place for
# the whole piece is a simplification, and the weight an interpretation, not
# a measured force history.
CONCERT_STATION = .028
CONCERT_EFFORT = .83
# From rest a string answers with one release in every period only where
# F beta/(Z T a) is large enough: F its share of the weight, a the hair's
# acceleration, T the period, Z the wave impedance and beta the bow's place
# as a fraction of the string (Guettler). The recital cello aims at the same
# figure, inside the wedge mapped with this solver. So the arm's weight bounds
# the pull, to less than half on the G string of what a steel E can follow.
CATCH = 14.
ARM = 2.3                 # N, forte of Askenfelt's first player
# Steady weight F beta/(Z v) below which no draw is left. Violinists were
# measured at .6 to 1.8 (Schoonderwaldt 2009).
HELD = .8
SEATED, EASED = 14, 40    # ms the hair rests before a pull, and eases off after it
# Phrases: score bar, quarter notes/minute and intended draw speed (m/s).
# Performance choices of the matched study.
PHRASES = np.array([
    (1, 47, .255), (5, 50, .285), (9, 51, .24), (17, 53, .22),
    (25, 54, .29), (33, 51, .19), (41, 56, .25), (49, 54, .26),
    (57, 53, .21), (65, 56, .28), (73, 52, .31), (81, 48, .25),
    (85, 50, .25), (89, 49, .20), (97, 52, .26), (105, 54, .30),
    (113, 53, .22), (121, 50, .29), (129, 46, .28), (132, 41, .20),
    (133, 45, .17), (141, 49, .20), (153, 54, .24), (165, 51, .20),
    (177, 50, .25), (185, 53, .29), (193, 49, .27), (201, 51, .23),
    (207, 47, .29), (208, 39, .20), (209, 44, .175), (217, 51, .21),
    (229, 53, .26), (237, 55, .22), (245, 50, .32), (249, 45, .29),
    (253, 43, .25), (255, 40, .23), (257, 34, .16)])


def score():
    """One tick is 1/24 quarter. The first written bar starts on beat two."""
    for line in SCORE.read_text().splitlines():
        if line.startswith("#"):
            continue
        bar, *notes = line.split()
        yield int(bar), [tuple(map(int, token.split(","))) for token in notes]


def arpeggio(chord, *, bass_first=False):
    # Campanella. Keep the open D pedal on the middle string with
    # stopped F4 on G and A5 on A in Bach's written-out model.
    if len(chord) == 3 and chord[0] == 62 and 62 < chord[1] <= 67 and chord[2] >= 76:
        return [(chord[1], 0), (62, 1), (chord[2], 2), (62, 1)]
    first, _ = fingering(chord, 1)
    pattern = {1: [0], 2: [0, 1], 3: [0, 1, 2, 1] if bass_first else [1, 0, 1, 2],
               4: [0, 1, 2, 3, 2, 1, 2, 1]}[len(chord)]
    return [(chord[i], first+i) for i in pattern]


# A bowing edition. Intervals are [first attack, next bow) in score
# ticks, read from the slurs of the upper part in Dezelski's source.
# Where parts disagree this is the performer's choice. A few long
# chains are divided so the hand can recover hair.
SLURS = {
    4: [(48, 72)], 5: [(0, 12), (12, 24)], 16: [(24, 66)],
    26: [(12, 24)], 27: [(12, 24), (60, 72)], 29: [(0, 24), (24, 72)],
    30: [(24, 42)], 31: [(24, 42)], 32: [(0, 18), (48, 66)],
    37: [(24, 42)], 38: [(0, 18)], 39: [(0, 18), (30, 48), (48, 66)],
    40: [(24, 42)], 42: [(0, 18), (24, 42)], 43: [(48, 66)], 44: [(48, 66)],
    45: [(0, 24), (24, 72)], 47: [(0, 72)], 48: [(30, 42), (42, 54)],
    60: [(48, 60), (60, 72)], 65: [(6, 24), (54, 72)], 66: [(6, 24), (54, 72)],
    67: [(6, 24), (30, 48), (54, 72)], 68: [(0, 24), (24, 48), (54, 72)],
    69: [(6, 18), (48, 72)], 70: [(-24, 6), (6, 18), (48, 72)],
    71: [(-24, 6), (6, 18), (48, 72)], 72: [(3, 24), (24, 48), (48, 72)],
    73: [(0, 24), (24, 48)], 74: [(0, 24), (24, 48)],
    84: [(0, 12), (12, 24), (24, 36), (36, 48), (54, 66)],
    124: [(0, 18), (24, 42), (48, 66)], 125: [(0, 24), (24, 48)],
    134: [(24, 72)], 135: [(24, 72)], 138: [(24, 60)],
    149: [(24, 48)], 152: [(24, 48)], 153: [(24, 48)],
    178: [(0, 24)], 179: [(0, 24)], 180: [(0, 24)],
    213: [(48, 66)], 214: [(48, 72)], 215: [(48, 72)],
    216: [(48, 66)], 220: [(0, 24), (30, 48)], 224: [(0, 18), (54, 72)],
    225: [(54, 72)], 226: [(54, 72)], 227: [(6, 24), (30, 48), (54, 72)],
    228: [(6, 24), (30, 48), (48, 72)], 248: [(-4, 6), (6, 72)],
    249: [(-66, 12)], 252: [(48, 72)], 253: [(0, 12), (12, 24)], 255: [(0, 48)],
}
for first, last, arcs in [
    (49, 51, [(6, 54)]), (53, 56, [(54, 72)]),
    (75, 76, [(0, 24), (24, 48), (48, 72)]),
    (81, 83, [(0, 12), (12, 24), (24, 36), (36, 48)]),
    (85, 86, [(u, u+12) for u in range(0, 72, 12)]),
    (87, 88, [(0, 12), (12, 24), (24, 36), (36, 48), (48, 72)]),
    (121, 123, [(12, 66)]), (210, 212, [(24, 48)]),
    (217, 219, [(0, 24), (30, 48), (54, 72)]), (221, 223, [(12, 30), (36, 54)]),
    (241, 244, [(u, u+12) for u in range(0, 72, 12)]),
    (245, 247, [(4, 16), (16, 28), (28, 40), (40, 52), (52, 72)]),
]:
    SLURS.update(dict.fromkeys(range(first, last+1), arcs))


THEME_ECHO = {1: 2, 2: 3, 5: 2, 6: 3, 126: 3, 249: 2, 250: 3}


def events(*, concert=False):
    """Expand both arpeggio signs, preserving moving voices over tied notes."""
    for bar, notes in score():
        groups = [(t, sorted((k, n) for _, k, n in g))
                  for t, g in groupby(notes, lambda r: r[0])]
        for j, (t, notes_at_t) in enumerate(groups):
            end = groups[j+1][0] if j+1 < len(groups) else 72
            keys = [k for k, _ in notes_at_t]
            if bar == 89 and t < 24:
                yield bar, t, 3, keys, t % 6 == 0, {65: 0, 62: 1, 81: 2}[keys[0]]
                continue
            if (89, 24) <= (bar, t) < (121, 0) or (201, 0) <= (bar, t) < (208, 24):
                chord = sorted(set(k for u, k, n in notes if u <= t < u+n))
                # Continue the written bass, middle, top, middle figure
                # even after moving off the open D pedal in Concert.
                pattern = arpeggio(chord, bass_first=concert and bar <= 120)
                if (bar, t) == (91, 0):
                    # The edition has d,2 in the middle part and d2 in
                    # the bass. MIDI merges their unison. Keep the F-E-D
                    # descent on G distinct from the returning open D.
                    pattern = [(62, 0), (62, 1), (77, 2), (62, 1)]
                if (bar, t) == (201, 0):
                    # Hold the bass before springing up to F sharp.
                    yield bar, 0, 15, [62], True, 1
                    yield bar, 15, 6, [78], False, 2
                    yield bar, 21, 3, [62], True, 1
                    continue
                if bar >= 201 and end-t == 24 and len(chord) >= 3:
                    # Rock from bass pair to treble pair, touching one
                    # string on the return. Keep the quicker single notes
                    # where Bach changes harmony within a beat.
                    first, _ = fingering(chord, 1)
                    for j, rank in enumerate((0, 1, len(chord)-2, len(chord)-3)):
                        if j % 2 == 0:
                            yield bar, t+6*j, 6, chord[rank:rank+2], True, None
                        else:
                            yield bar, t+6*j, 6, [chord[rank]], False, first+rank
                    continue
                for i, u in enumerate(range(t, end, 3)):
                    key, plane = pattern[i % len(pattern)]
                    yield bar, u, 3, [key], u % 6 == 0, plane
                continue
            n = min(end-t, max(d for _, d in notes_at_t))
            if (bar, t) == (134, 24):
                # A3 and C#4 both require G. Break the bass before C# and F#.
                yield bar, t, 4, keys[:1], True, None
                yield bar, t+4, n-4, keys[1:], False, None
                continue
            if bar in (73, 74) and t == 60:
                # The two trills. Neighbour, main, neighbour, main in a
                # sixteenth. Stay on G so only the finger needs to move.
                for i, u in enumerate((0, 1.5, 3, 4.5)):
                    yield bar, t+u, 1.5, [keys[0]+(2 if i % 2 == 0 else 0)], i == 0, 0
                continue
            # Matched takes the echo one string below the open A/E.
            # Keep the closing D on the G string through the fermata.
            plane = 0 if bar == 257 or (bar, t) == (256, 60) else None
            if bar in THEME_ECHO and t == 60:
                if keys != [OPEN[THEME_ECHO[bar]]]:
                    raise ValueError(f"unexpected echo in bar {bar}")
                plane = THEME_ECHO[bar]-1
            yield bar, t, n, keys, not any(a < t < b for a, b in SLURS.get(bar, ())), plane


def fingering(keys, previous):
    # A chord lies on consecutive strings. Prefer a compact hand frame,
    # then a small shift and a nearby bow plane.
    choices = []
    for i in range(5-len(keys)):
        stops = [k-OPEN[i+j] for j, k in enumerate(keys)]
        if min(stops) < 0:
            continue
        pressed = [s for s in stops if s]
        reach = max(pressed, default=0)-min(pressed, default=0)
        shift = max(0, max(stops)-7)
        cost = (reach/5)**2 + shift + .08*sum(stops) + .3*abs(i-previous)
        choices.append((cost, i, stops))
    _, first, stops = min(choices)
    return first, stops


def ease(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3-2*t)


# Concert tempo landmarks (bar, tick in bar, seconds from the first attack).
# A reading of Perlman's phrasing. Approximate attack times and phrase
# boundaries from listening and the aligned note list (see bwv1004.md).
# Keep both visits to the opening and both mode changes independent. Only
# score time enters here. No recording is needed to rehearse or play.
CONCERT_PULSE = (
    (1, 24, 0), (1, 60, 2.455), (2, 0, 3.18), (2, 24, 4.93), (2, 60, 7.10),
    (3, 0, 7.80), (3, 24, 9.55), (3, 60, 11.70), (4, 0, 12.59),
    (4, 48, 15.26), (5, 0, 16.64), (5, 24, 18.21), (5, 60, 20.41),
    (6, 0, 21.06), (6, 24, 22.76), (6, 60, 25.00), (7, 0, 25.70),
    (7, 24, 27.47), (8, 0, 30.27), (9, 0, 35.08),
    (13, 0, 52), (17, 0, 69.8), (21, 0, 87.5), (25, 0, 104.5),
    (29, 0, 117.6), (33, 0, 131), (37, 0, 145.1), (41, 0, 157.5),
    (45, 0, 170.4), (49, 0, 183.2), (53, 0, 197.4), (57, 0, 210.45),
    (61, 0, 221.7), (65, 0, 233.08), (65, 6, 233.52),
    (65, 24, 234.15), (65, 54, 235.23), (66, 0, 235.83), (66, 54, 237.75),
    (67, 0, 238.35), (67, 54, 240.20), (68, 0, 240.81), (68, 48, 242.40),
    (69, 0, 243.3), (69, 48, 245.10), (70, 0, 245.92), (70, 48, 247.53),
    (71, 0, 248.34), (71, 48, 250.03), (72, 0, 250.87), (73, 0, 253.3),
    (77, 0, 265.6), (81, 0, 281.6), (85, 0, 297.1), (89, 0, 309.85),
    (93, 0, 322.5), (97, 0, 334.65), (101, 0, 345.7), (105, 0, 357.25),
    (109, 0, 369.4), (113, 0, 382.45), (117, 0, 396.55), (120, 0, 408),
    # A long low statement and a quick answer on one bow, three times.
    (121, 0, 411.75), (121, 12, 413.24), (121, 66, 415.51),
    (122, 0, 416.10), (122, 12, 417.13), (122, 66, 419.35),
    (123, 0, 419.92), (123, 12, 420.73), (124, 0, 423.50),
    # Give the first two semiquavers their full weight, then move
    # through the turn to the restatement. Space each bass separately.
    (125, 0, 428.15), (125, 6, 428.62), (125, 12, 429.05), (125, 24, 429.43),
    (125, 30, 429.75), (125, 48, 430.28), (125, 66, 430.97),
    (126, 0, 431.34), (126, 24, 433.10), (126, 60, 435.47),
    (127, 0, 436.19), (127, 24, 438.02), (127, 60, 439.95),
    (128, 0, 440.68), (128, 24, 442.02), (128, 48, 443.21),
    (129, 0, 444.5), (129, 24, 445.98), (129, 48, 447.51), (129, 60, 448.38),
    (130, 0, 448.89), (130, 24, 450.08), (130, 48, 451.73), (130, 60, 452.48),
    (131, 0, 453.07), (131, 24, 454.16), (131, 48, 455.78), (131, 60, 456.52),
    (132, 0, 457.28), (132, 12, 458.34), (132, 24, 459.24), (132, 60, 463.74),
    (133, 0, 464.8), (133, 24, 468.32), (134, 0, 471.16),
    (137, 0, 483.6), (141, 0, 498.95), (145, 0, 513.4), (149, 0, 528.7),
    (153, 0, 542.45), (157, 0, 554.85), (161, 0, 566.85), (165, 0, 579.35),
    (169, 0, 592.08), (170, 0, 594.76), (171, 0, 597.64), (172, 0, 600.60),
    (173, 0, 603.72), (174, 0, 606.98), (175, 0, 609.91), (176, 0, 613.12),
    (177, 0, 616.79), (178, 0, 622.23), (178, 24, 623.42), (179, 0, 625.25),
    # Lean on the downbeat, then move through the bass in short eighths.
    (181, 0, 632.55), (181, 12, 633.47), (181, 24, 634.18), (181, 60, 635.92),
    (182, 0, 636.51), (182, 12, 637.42), (182, 24, 638.03), (182, 60, 639.66),
    (183, 0, 640.20), (183, 24, 641.54), (184, 0, 644.29), (184, 24, 645.84),
    (184, 60, 648.19), (185, 0, 648.91), (185, 24, 651.28), (186, 0, 653.96),
    (186, 24, 655.34), (187, 0, 657.35), (187, 24, 659.38),
    (188, 0, 661.75), (188, 24, 663.30), (189, 0, 665.75),
    (193, 0, 682.2), (197, 0, 698.2), (197, 24, 700.18), (198, 0, 702.78),
    (198, 24, 704.43), (199, 0, 707.03), (200, 0, 711.08), (200, 24, 712.37),
    (201, 0, 715.26), (205, 0, 727.95),
    (208, 0, 738.7), (209, 0, 743.18), (209, 24, 747.33), (210, 0, 750.6),
    (213, 0, 764), (217, 0, 780.8), (221, 0, 794.6), (225, 0, 808.05),
    (229, 0, 821.85), (233, 0, 835.45), (237, 0, 848.55), (241, 0, 860.85),
    (245, 0, 871.2), (248, 0, 879.78), (248, 6, 879.96), (248, 12, 880.23),
    (248, 24, 880.62), (248, 42, 881.26), (248, 48, 881.51),
    (248, 60, 882.06), (249, 0, 882.78), (249, 12, 883.91), (249, 24, 884.46),
    (249, 60, 886.16), (250, 0, 887.0), (250, 24, 888.55), (250, 60, 890.60),
    (251, 0, 891.24), (251, 24, 893.10), (252, 0, 896.32), (253, 0, 900.35),
    (254, 0, 904.65), (255, 0, 911.15), (255, 6, 911.89),
    (255, 12, 912.14), (255, 18, 912.50), (255, 24, 912.89),
    (255, 30, 913.33), (255, 36, 913.89), (255, 42, 914.64),
    (255, 48, 915.36),
    (256, 0, 917.06), (256, 24, 918.91), (256, 60, 924.56),
    (257, 0, 927.76), (258, 0, 931.20),
)


def recital_pulse():
    """Seconds from the first attack at which each timed place, (measure, tick), falls in the recital."""
    rows = (line.split() for line in PULSE.read_text().splitlines() if not line.startswith("#"))
    return [((int(b), int(tick)), float(s)) for b, tick, s in rows]


def tempo(last_bar, concert=False, *, score_cues=False):
    if concert:
        # Keep the local dance pulse inside each span. Map on the half-tick
        # score grid of the complete study so a rehearsal ends at exactly
        # the same time as the corresponding bar of the complete piece.
        study = tempo(257)
        marks = recital_pulse() if score_cues else [((b, t), s) for b, t, s in CONCERT_PULSE]
        anchors = [2*(72*(b-1)+t-24) for (b, t), _ in marks]
        times = [1000*s for _, s in marks]
        clock = np.interp(study[:2*(72*last_bar-24)+1], study[anchors], times)
        return np.rint(clock).astype(int)
    # Rubato is a change of the beat shared by all voices. Lean on the
    # second beat of the dance, press through the middle of a variation,
    # then give time back to its cadence. The running figures have a
    # longer pulse. Integrate at half-tick resolution for the trills.
    ticks = np.arange(24, last_bar*72, .5)
    bar = ticks//72+1
    q = ticks % 72/24
    phase = ((ticks/72-1/3) % 4)/4
    dance = np.interp(bar, [1, 24, 33, 80, 89, 120, 126, 149, 157, 177, 200,
                             201, 209, 229, 248, 249], [1, .9, .4, .3, .18, .12,
                             1, .75, .28, 1, 1, .2, .9, .35, .18, 1])
    pulse = 1 + dance*(.068*np.cos(2*np.pi*(q-1.05)/3)+.036*np.cos(2*np.pi*q))
    pulse *= 1-.054*np.sin(2*np.pi*(phase-.11))
    for b, beats, amount in [(8, 1.2, .21), (24, .8, .24), (64, 1, .16), (88, .9, .32),
                              (120, 1.2, .22), (132, 2, .46), (148, 1, .17),
                              (176, .8, .16), (208, 1.6, .5), (248, .8, .21),
                              (252, 1, .18), (256, 1.8, .44)]:
        inside = bar == b
        pulse[inside] *= 1+amount*ease((q[inside]-3+beats)/beats)
    # Carry the run up into the arpeggio in a single breath. Give the
    # first of the two closing Ds time to speak before bowing it again.
    pulse[(bar >= 85) & (bar <= 88)] *= .85
    # Give the paired strokes momentum through the major variation.
    pulse[(bar >= 202) & (bar <= 207)] *= .91
    pulse[(bar == 256) & (q >= 2.5)] *= 1.64
    period = 60000/np.interp(bar+q/3, PHRASES[:, 0], PHRASES[:, 1])
    clock = np.rint(np.r_[0, np.cumsum(period*pulse/48)]).astype(int)
    # Let the first arpeggio gather speed in two-bar waves. Save
    # enough time for the turn without shifting the next downbeat.
    for b in range(89, min(121, last_bar), 2):
        start = 2*(72*(b-1)-24)
        pair = clock[start:start+289]
        v = np.arange(288)/288
        arc = .074*np.cos(2*np.pi*v)+.048*np.sin(4*np.pi*v+.37*b)
        dt = np.diff(pair)*(1+arc+.041*np.cos(12*np.pi*v-.45))
        pair[1:] = np.rint(pair[0]+np.cumsum(dt)*(pair[-1]-pair[0])/dt.sum())
    return clock


# A hook: two notes in one direction, with a small stop between them. It is the
# usual way to bow a long note with a short one, which would otherwise have to
# win back all of its hair. What it costs the plan, dB² s, against a change of
# direction, and how long, ms, the longer of the two notes at least is. The
# price is a choice of this player.
HOOK, HOOKED = 10., 400


def directions(draws, spans, limit, turned, within=None):
    """Turn points of the bow, m from the frog, planned with the hair of the whole piece.

    `turned` strokes always change direction. `within` lists for each stroke
    the shares of its draw at which the bow may only be so far from the frog.
    """
    long = np.array([z-a for a, z in spans]) >= HOOKED
    price = np.where((long | np.r_[False, long[:-1]]) & ~turned, HOOK, 1e6)
    # The planner measures from the tip, this player from the frog.
    places = hair_plan([d.sum()/1000 for d in draws], [z-a for a, z in spans], None, .003,
                       hair=(.055, .595), retake=price, reserve=0., nearest=.65-limit,
                       within=within and [[(s, .65-far) for s, far in m] for m in within])
    return .65-np.array(places)


def distribute(draws, *, concert=False, limit=.595, sign=None):
    """Choose all turn points together, including the start of each slur.

    Minimise squared departure from the intended travel with more weight
    per metre on short notes. Moving one turn adjusts the hair available
    on *both* adjacent strokes. Bounds include clearance at the frog
    and tip and the velocity ceiling of each individual profile.
    With the `sign` of every stroke given, the departures count as the
    ear takes them, in decibels squared times seconds.
    """
    wanted = np.array([min(.52, v.sum()/1000) for v in draws])
    ceiling = np.array([min(.54, .79*v.sum()/v.max()/1000) for v in draws])
    minimum = np.minimum(.32*wanted, .055)
    weight = 1/(.02+wanted)
    if sign is None:
        sign = np.where(np.arange(len(wanted)) % 2, -1., 1.)
    else:
        weight = np.array([len(v) for v in draws])/(.01+wanted)**2/1000
    if concert:
        # Both ends of a stroke at the speed limit must be able to
        # move together. A one-turn-at-a-time update can lock them.
        return travel(sign*wanted, np.where(sign > 0, minimum, -ceiling),
                      np.where(sign > 0, ceiling, -minimum), weight, .055, limit)
    # Preserve the original alternating turns in the matched study.
    x = np.full(len(draws)+1, .325)
    # A feasible zigzag avoids trapping a short stroke between two
    # initially coincident limits.
    for i, s in enumerate(sign):
        x[i+1] = x[i]+s*np.clip(.5*s*(.325-x[i])+.035, minimum[i], ceiling[i])
    for _ in range(150):
        for parity in (0, 1):
            k = np.arange(parity, len(x), 2)
            left = np.maximum(k-1, 0)
            right = np.minimum(k, len(draws)-1)
            wl, wr = weight[left]*(k > 0), weight[right]*(k < len(draws))
            direction = np.where(k % 2, 1., -1.)
            u = x[left]*direction
            v = x[right+1]*direction
            aim = (wl*(u+wanted[left])+wr*(v+wanted[right]))/(wl+wr)
            lo = np.maximum(np.where(wl, u+minimum[left], -1), np.where(wr, v+minimum[right], -1))
            hi = np.minimum(np.where(wl, u+ceiling[left], 1), np.where(wr, v+ceiling[right], 1))
            x[k] = np.clip(direction*np.clip(aim, lo, hi), .055, .595)
    if np.any(sign*np.diff(x) < minimum-1e-9) or np.any(abs(np.diff(x)) > ceiling+1e-9):
        raise ValueError("unplayable bow allocation")
    return x


def sweep(b, t, n, concert, *, score_cues=False):
    if concert:
        # The return after the rest strikes almost as a unit. Allow
        # more time on the bass at the first statement and the fifth.
        if b in (1, 5, 249) and t == 24:
            return {1: 145 if score_cues else 263, 5: 163, 249: 96}[b]
        if score_cues and (b, t) == (2, 24):
            return 270
        if (b, t) == (132, 24):
            return 480
        if score_cues and b in (23, 24) and n > 400:
            return 256
        if score_cues and (b == 197 or b == 198 and t):
            return min({0: 456, 24: 320, 60: 145}[t], n//3)
        if 185 <= b <= 200:
            return min(130 if t == 24 else 95, n//4)
        return min(285 if t == 24 else 202, n//4)
    return min(176 if t == 24 else 134, n//4)


# Right-hand dynamics. Relative intended travel per stroke, before
# distributing the available hair. Let the rush to the top carry farther
# than the echo. Recover near the heel before the next big ascent.
CONCERT_DRAW = np.array([
    (25, 1.), (29, 1.24), (33, .75), (37, 1.23), (44, 1.26), (48, 1.23),
    (49, .72), (52, .86), (56, 1.42), (62, 1.24), (65, .87), (69, 1.16),
    (72, 1.43), (74, 1.29), (77, .91), (81, .78), (82, .98), (86, 1.59),
    (88, 1.42), (89, .78), (91, .87), (93, 1.03), (94, .90), (96, .54),
    (97, .71), (98, .82), (99, 1.03), (100, 1.45), (101, .96), (103, 1.29),
    (105, 1.03), (108, 1.62), (110, 1.76), (112, 2.67), (114, 2.31), (116, 1.85),
    (117, 2.02), (119, 1.64), (120, 1.98), (121, 1.09),
    (122, 1.24), (124, 1.09), (129, 1.02),
    (132, .9), (133.33, .57), (134, .74), (137, .68), (143, 1.19),
    (147, 1.35), (149, 1.02), (155, 1.31), (157, .85), (160, 1.09),
    (165, .85), (170, 1.), (172, 1.25), (176, 1.4), (178, 1.),
    (184, 1.2), (189, 1.12), (193, 1.21), (197, 1.56), (199, 1.32),
    (201, 1.17), (202, 1.32), (204, 1.14), (207, 1.49), (209.33, .58),
    (210, .69), (214, 1.06), (217, 1.2), (221, 1.), (224, .77),
    (225, .86), (227, 1.34), (229, .78), (232, 1.12), (237, 1.38),
    (240, 1.46), (241, 1.14), (244, 1.48), (247, 1.23), (248, 1.65),
    (249, 1.27), (252, 1.26), (254, 1.13), (255, 1.22), (257, 1.),
])


# Concert choices. Roll onto the open fifth. Take most echoes open,
# stopping the first two replies in the recital. In the variations use a stopped fifth
# on the second beat. Fingerings belong to the score, independent of tempo.
STOPPED_FIFTH = {(10, 24), (14, 24), (191, 24)}
# Hair off the strings before the C sharp and B flat basses, in ms.
LIFT_BEFORE_BASS = {2: 360, 3: 250, 6: 350, 7: 250, 250: 390}
# Rebound on separate strokes only. The short runs in 67 and the
# phrases across the bar lines into 70 and 71 stay under one bow.
REBOUND = {
    65: (0, 24, 30, 36, 42, 48), 66: (0, 24, 30, 36, 42, 48), 67: (0, 24, 48),
    69: (0, 18, 24, 30, 36, 42), 70: (18, 24, 30, 36, 42), 71: (18, 24, 30, 36, 42),
}

# Lowest string of each group in the chorale. In 179 play B on D,
# then E-D on A, and A-G on D under the sustained C on A. For the
# answering chords in 181–182 come back from A/E to D/A. The middle
# note stays under the ribbon, the top is left to ring on its own.
CHORALE = {
    178: {0: 2, 12: 3, 24: 2, 36: 2, 48: 2, 60: 2},
    179: {0: 1, 12: 2, 24: 1, 36: 1, 48: 1, 60: 1},
    180: {0: 1, 12: 2},
    181: {0: 1, 12: 1, 24: 1, 36: 1, 48: 1, 60: 1},
    182: {0: 1, 12: 1, 24: 1, 36: 1, 48: 1, 60: 1},
    184: {24: 0, 60: 2},
    188: {24: 1, 36: 1, 48: 1, 60: 2},
    192: {24: 0, 36: 1, 48: 1, 60: 2},
    193: {0: 1, 12: 1},
    196: {24: 1, 48: 3},
    199: {0: 1, 12: 2},
    200: {0: 1, 12: 3, 24: 0, 36: 3, 48: 3, 60: 0},
}

# Stationary voice by (bar, tick) and written pitch. Keep its full
# score length through the neighbouring attacks, even across a turn.
EARLY_VOICES = {
    (18, 0): 73, (18, 24): 72, (19, 0): 71, (19, 24): 70,
    (22, 0): 73, (22, 24): 72, (23, 0): 71, (23, 24): 70,
    (24, 0): 69, (24, 24): 69,
}
SUSTAIN = {
    (132, 24): 64, (133, 24): 62,
    (178, 0): 74, (178, 24): 76, (179, 0): 71, (179, 24): 72, (180, 0): 67,
    (181, 0): 74, (181, 24): 74, (182, 0): 74, (182, 24): 73, (184, 24): 64,
    (188, 24): 74, (192, 24): 74, (193, 0): 74, (196, 24): 76, (199, 0): 83,
    (200, 0): 74, (200, 24): 73, (256, 0): 55,
}

# How loud each phrase of the recital is, read with a level meter from the same
# performance, beat by beat, and written as a player would mark a part:
# decibels against mezzo forte, with a hairpin between one mark and the next.
# A mark moves the hair, one decibel of it for each decibel written, and the
# weight follows the hair. Violinists also go nearer to the bridge to be loud
# (2.1 dB of speed and 2.6 of nearness from mezzo forte to forte, Schoonderwaldt
# 2009, figure 2.14). Here the bow keeps its place and the hair does it all.
# How loud the instrument then is comes out of the solve.
MEZZO_FORTE = .24
DYNAMICS = np.array([
    (1.5, -0.5), (3.83, 4), (4.83, 0.5), (12.83, 2), (13.5, -4), (15.83, 3), (16.83, 1.5),
    (17.5, -12), (18.5, -1), (19.5, -5.5), (22.5, 5), (23.5, -1), (24.5, 4.5), (25.17, -8),
    (26.17, -3), (29.83, -9), (30.5, -2.5), (32.17, -2), (33.17, -10.5), (34.17, -1), (36.5, -5.5),
    (36.83, -10.5), (38.5, -1), (48.17, -1.5), (49.83, -13), (50.5, -5), (51.83, -15), (52.5, -6.5),
    (53.17, -14.5), (54.5, -0.5), (55.5, -6.5), (56.5, 4.5), (57.83, -0.5), (58.17, 6.5),
    (59.83, -3.5), (60.5, 5), (61.5, -0.5), (62.5, 6), (67.83, -1), (76.17, 6), (77.17, 0),
    (78.5, 5), (81.17, -13), (82.17, -7.5), (84.17, -3.5), (84.5, -11), (85.83, -8.5),
    (86.83, -0.5), (88.5, -11), (94.5, -6), (96.5, -14.5), (99.5, -2.5), (101.5, -5), (102.17, 0.5),
    (105.5, -1), (111.5, 5), (123.17, 3.5), (123.5, 0), (124.83, 6), (127.5, 0), (130.17, 6),
    (131.17, 0), (132.17, 3.5), (133.17, -2), (133.5, -14), (139.17, -9), (140.17, -4.5),
    (141.17, -13), (142.17, -2.5), (147.83, 6), (151.17, 6.5), (153.5, -3), (154.83, 1.5),
    (162.17, -7), (163.83, -2), (164.5, -7.5), (166.17, 0), (168.5, -2), (169.17, -7.5),
    (169.83, 1), (171.5, 4.5), (176.83, 8), (177.5, 0.5), (180.5, 6), (182.17, 0.5), (183.5, 9),
    (184.5, 2.5), (188.17, 2.5), (188.5, -2), (192.17, 3.5), (193.17, -2), (196.17, 3.5),
    (208.17, 4.5), (209.5, -12.5), (214.83, -0.5), (215.5, -7.5), (216.5, -2.5), (217.17, -9),
    (219.5, -1.5), (221.17, -10.5), (221.83, -4), (224.5, -4.5), (224.83, -9), (228.17, -6),
    (229.5, -11), (232.83, -3), (233.5, -11), (234.83, -8), (236.83, 5), (240.83, 5), (241.5, -1.5),
    (242.5, 7.5), (243.83, 0.5), (245.83, 7), (257.17, -0.5), (257.5, -5.5),
]).T
# Two strings under one bow give 3 dB more than one. In the recital they are
# 1.4 dB louder than a single string under the same mark.
TOGETHER = .83


def readings():
    """The course inside each held note of the recital, dB at equal parts of it, and its accent, dB, by (measure, tick)."""
    rows = (line.split("\t") for line in SWELLS.read_text().splitlines() if not line.startswith("#"))
    return {(int(b), int(tick)): (np.array(levels.split(), float), float(accent)) for b, tick, levels, accent in rows}


def asked(told, clock, count):
    """Hair speed the recital asks for at each millisecond, m/s, and where a held note was read.

    `told` lists the first and last ms, measure and tick of every note. A reading
    leaves out the first 70 ms of its note and the last 50. The note keeps the
    level of its mark and accent as a whole and moves inside it as the reading does.
    """
    place = 1+(np.interp(np.arange(count), clock, np.arange(len(clock))/2)+24)/72
    speed = MEZZO_FORTE*10**(np.interp(place, *DYNAMICS)/20)
    read = np.zeros(count, bool)
    notes = readings()
    for a, z, b, tick in told:
        if (b, tick) not in notes:
            continue
        levels, accent = notes[b, tick]
        middles = a+70+(z-a-120)*(np.arange(len(levels))+.5)/len(levels)
        course = 10**(np.interp(np.arange(a, z)+.5, middles, levels)/20)
        speed[a:z] = course*10**(accent/20)*np.sqrt(np.mean(speed[a:z]**2)/np.mean(course**2))
        read[a:z] = True
    # The arm needs a few hundredths of a second to change its speed.
    window = np.hanning(63)[1:-1]
    return np.convolve(np.pad(speed, 30, mode="edge"), window/window.sum(), "valid"), read


def resistance(notes, frames, wires, tuning):
    """Z/beta [kg/s] of each string while it is played, and that times its period [kg]."""
    drag, inertia = np.zeros((2, frames, 4))
    for a, z, i, stop in notes:
        drag[a:z, i] = np.sqrt(wires[i, 1]*wires[i, 2])*2**(-stop/12)*wires[i, 0]/wires[i, 6]
        inertia[a:z, i] = drag[a:z, i]/(440*2**((tuning[i]+stop-69)/12))
    return drag, inertia


def gather(draws, spans, drag, inertia, limit, sign=None):
    """Turn points of a bow that gathers speed no faster than the arm can hold.

    Strings that start together share the arm's weight by what each needs.
    A draw that would pull them away harder comes up to speed later and
    spends its hair afterwards. Changes `draws` in place. Also returns the
    weight per unit of acceleration that each string needs in each stroke.
    """
    needs = []
    for a, z in spans:
        near = slice(a, min(a+60, z))
        leads = (drag[near] > 0).mean(axis=0) > .5
        needs.append(CATCH*inertia[near].max(axis=0)*leads)
    for _ in range(40):
        turns = distribute(draws, concert=True, limit=limit, sign=sign)
        rushed = False
        for j, ((a, z), need) in enumerate(zip(spans, needs, strict=True)):
            scale = 1000*abs(turns[j+1]-turns[j])/draws[j].sum()
            speed = np.minimum(scale*draws[j], ARM/np.maximum(HELD*drag[a:z].sum(axis=1), 1e-9))
            if need.any():
                # The least of every earlier speed and what can be gained since.
                gained = .001*ARM/need.sum()*np.arange(1, z-a+1)
                speed = gained+np.minimum(np.minimum.accumulate(speed-gained), 0.)
            if np.any(scale*draws[j] > 1.01*speed+1e-9):
                draws[j] = speed/scale
                rushed = True
        if not rushed:
            return turns, needs
    raise ValueError("The arm cannot hold this pull")


def pull(velocity, a, z):
    """Greatest acceleration [m/s^2] in which a draw starts, and the ms after which it is over."""
    gain = 1000*np.diff(abs(velocity[a:z]), prepend=0.)
    top = int(gain[:60].argmax())
    return gain[top], top+int((gain[top:] < gain[top]/3).argmax())


def press(force, velocity, drag, lifts, a, z, need):
    """Lay the hair on at rest, hold the weight of the pull until it is over, then ease off."""
    gain, over = pull(velocity, a, z)
    u = np.arange(z-a)
    for i in np.flatnonzero(need):
        weight = need[i]*gain
        # As long as this string is played in the stroke without a break.
        held = np.cumprod((drag[a:z, i] > 0) & ((lifts[a:z] > 0) | (u < 9))).sum()
        course = (1-ease((u-over)/EASED))*ease((held-u-2)/min(39, .16*held))
        # Roll over from a neighbouring string while the last draw dies away.
        # From a string farther off the hair can only land with the turn.
        before = np.arange(max(0, a-SEATED), a)
        if force[before][:, abs(np.arange(4)-i) > 1].any():
            course *= ease((u+1)/9)
        else:
            force[before, i] = np.maximum(force[before, i], weight*ease((before-a+SEATED+1)/SEATED))
        force[a:z, i] = np.maximum(force[a:z, i], weight*course)


def rehearsal(control, notes, wires):
    """Starts for the solver to try, and the share of the tried weight by the millisecond.

    A start is where a string gets the hair's weight again: at a new draw, at
    the next strings of a rolled chord, at a crossing. Each row holds when the
    hair is laid on, and one note that has to speak from there: its first and
    last ms, string, pitch, bow place and impedance. A note that goes on in the
    same contact only has to keep going.
    """
    force, velocity = control[:, :, 3], control[:, 0, 2]
    count, impedance = len(control)-1, np.sqrt(wires[:, 1]*wires[:, 2])
    way = np.sign(np.where(abs(velocity) < 1e-3, 0., velocity))
    turns = np.flatnonzero((way[1:] != 0) & (way[1:] != way[:-1]))+1
    begun, kept = [], []
    for a, b, i, stop in notes:
        b = min(b, count-1)
        loaded = np.flatnonzero(force[a:min(a+60, b), i])
        if not len(loaded):
            continue
        first = a+int(loaded[0])
        bare = np.flatnonzero(force[:first, i] == 0)
        laid = int(bare[-1])+1 if len(bare) else 0
        end = min(b, a+int(np.flatnonzero(force[a:b, i])[-1])+1)
        note = [max(a, laid, 1), end, i, 440*2**((OPEN[i]+stop-69)/12),
                wires[i, 6]/wires[i, 0]*2**(stop/12), impedance[i]]
        near = turns[abs(turns-a) < 25]
        if laid <= a-40 and len(near):
            # The bow turns with its hair on the string.
            laid = int(near[0])-SEATED
            note[0] = max(a, laid, 1)
        (begun if laid > a-40 else kept).append((max(1, laid), note))
    begun.sort(key=lambda start: (start[0], start[1][2]))
    draws = []
    for laid, note in begun:
        if draws and laid-draws[-1][0] <= SEATED+2:
            # A string of the same draw to which the bow has to jump lands
            # with the turn, the others before it.
            draws[-1][1].append(note)
        else:
            draws.append((laid, [note]))
    laid = [start for start, _ in draws]
    for _, note in kept:
        j = np.searchsorted(laid, note[0], "right")-1
        if j >= 0 and (note[1]-note[0])*note[3] >= 8000:
            draws[j][1].append(note)
    rows, share = [], np.zeros(count+1)
    for (start, parts), after in zip(draws, [*laid[1:], count]):
        # The lowest string leads. Judge the later notes in their order.
        parts.sort(key=lambda p: (p[0] >= start+60, p[2] if p[0] < start+60 else p[0]))
        parts = [p for p in parts if p[0] < after-1 and p[1] > p[0]]
        if not parts:
            continue
        rows += [(start, *p) for p in parts]
        begins, fading = parts[0][0], max(EASED, 8000/parts[0][3])
        last = begins+SEATED+30
        near = turns[abs(turns-begins) < 40]
        if len(near):
            last = max(last, near[-1]+pull(velocity, near[-1], min(count, near[-1]+400))[1])
        u = np.arange(start, min(count+1, int(last+fading)))
        course = np.minimum((u-start)/SEATED, (last+fading-u)/fading)
        share[u] = np.maximum(share[u], ease(course))
    return np.array(rows, float), share


def rolling(told, count):
    """Roll of the recital's left hand at each millisecond: cents either way, and its turns since the start.

    One hand rolls for every finger that is down. Between two notes that were
    read it goes over from one roll to the next.
    """
    rows = (line.split("\t") for line in VIBRATO.read_text().splitlines() if not line.startswith("#"))
    read = {(int(b), int(tick)): (np.array(cents.split(), float), float(rate)) for b, tick, cents, rate in rows}
    at, cents, rate = [], [], []
    for a, z, b, tick in told:
        widths, turns = read.get((b, tick), ((), 0.))
        for k, width in enumerate(widths):
            at.append(a+(z-a)*(k+.5)/len(widths))
            cents.append(width)
            rate.append(turns)
    ms = np.arange(count)
    # A wrist is no clock: its speed and its width wander as in the matched study.
    turned = np.cumsum(np.interp(ms, at, rate))/1000-.27*np.cos(.0024*ms)-.048*np.sin(.0061*ms)
    return np.interp(ms, at, cents)*(1+.25*np.sin(.0033*ms)-.12*np.cos(.0084*ms)), turned


def perform(wires, last_bar=257, pressure=1., tuning=OPEN, *, concert=False,
            score_cues=False, limits=None, answer=None):
    """The whole plan of both hands' timing: way and speed of the hair, weight and stops, by the millisecond.

    `answer` tells how loud the instrument speaks at each stop of each string,
    dB (`cello_prelude.voicing`). The recital's player then gives a weak stop more
    hair and a strong one less, so that the marks are heard as they are written.
    """
    bar, _, speed = PHRASES.T
    clock = tempo(last_bar, concert, score_cues=score_cues)
    bars = clock[2*np.maximum(0, 72*np.arange(last_bar+1)-24)]
    duration = int(clock[-1]+RING_MS)
    strokes, notes, told = [], [], []
    holds = {}
    if concert:
        sustain = SUSTAIN | EARLY_VOICES if score_cues else SUSTAIN
        for b, ns in score():
            for t, k, d in ns:
                if sustain.get((b, t)) == k:
                    holds[b, t, k] = d
    previous = 1
    rolls = {}
    reach = {}
    for b, t, n, keys, change, plane in events(concert=concert):
        if b > last_bar:
            break
        tick = 72*(b-1)+t-24
        a, z = clock[int(2*tick)], clock[int(2*(tick+n))]
        told.append((a, z, b, t))
        if concert and t == 60 and b in THEME_ECHO:
            plane = THEME_ECHO[b]
            if score_cues and b in (1, 2):
                # Answer open A on D and open E on A. Only the
                # answering note rocks under the hand in each pair.
                plane -= 1
        if concert and t in CHORALE.get(b, {}):
            plane = CHORALE[b][t]
        if score_cues and (b, t) == (17, 18):
            # Play the quiet E on A, then cross for F. The open steel
            # string can whistle on this light return.
            plane = 2
        if score_cues and b in (19, 23) and t == 24:
            # B flat on D keeps A free for E-D-C sharp.
            plane = 1
        if score_cues and b == 65 and t in (6, 24):
            # Catch A on D, then play the first low D on G.
            plane = 1 if t == 6 else 0
        if concert and (b, t) == (255, 36):
            # Keep E on A so the bow can roll back to G on D.
            plane = 2
        if score_cues and (b, t) in ((256, 60), (257, 0)) and keys == [62]:
            # One written D. Bow the open string and double it with
            # the fourth finger on G through both strokes. Only that
            # finger rocks. The open string rings into the release.
            plane, keys = 0, [62, 62]
        if plane is None:
            i, stops = fingering(keys, previous)
        else:
            i = plane
            stops = [key-OPEN[i+j] for j, key in enumerate(keys)]
        # Recover hair under the quick turns after the bass. Give the
        # high G in 248 and the last G of the climb in 255 a fresh bow.
        if concert and ((b, t) == (248, 42) or b == 47 and t in (30, 54)
                        or 121 <= b <= 123 and t in (30, 48)
                        or b == 255 and t in (12, 24, 36, 42)):
            change = True
        # Carry E through the resolution of C sharp to D and the quiet
        # bass D through the move from F sharp to G in the next bar.
        if concert and (b, t) in ((132, 60), (133, 60)):
            change = False
        if score_cues and b == 17 and t in (42, 45):
            # Finish F with G and A in the same bow.
            change = False
        if score_cues and b in (73, 74) and t in (12, 36):
            # Four notes per bow on each side of the turn.
            change = True
        if score_cues and (b, t) in ((16, 48), (124, 60)):
            # Of 38 held notes under a slur these two have the deepest dips
            # before them in the recording, 4.6 and 5.4 dB. One bow has not
            # the hair for either slur.
            change = True
        previous = i
        if change or not strokes or strokes[-1][1] != a:
            v = np.interp(b+t/72, bar, speed)
            # Sarabande weight on two. Bring out the climbing top of
            # each variation and the bass under the two arpeggio signs.
            contour = 1+.16*np.sin(2*np.pi*((b-1+t/72-1/3)/4-.085))
            accent = 1.19 if t == 24 else 1.06 if t == 0 else .97 if t % 12 == 0 else .86
            if 89 <= b <= 120 or 201 <= b <= 208:
                # With the left hand high on G and A, the long, open
                # D in between them offers considerably more resistance.
                # Spend more of the return stroke singing the top note.
                accent = ((.90, 1.28, .8, 1.17) if b <= 96 else (.83, 1.25, .77, 1.07))[t//6 % 4]
            if concert:
                accent *= np.interp(b+t/72, *CONCERT_DRAW.T)
            if score_cues:
                # The marks and readings of the recital say how fast.
                v, accent, contour = 1., 1. if len(keys) == 1 else TOGETHER, 1.
            strokes.append([a, z, v*accent*contour, len(keys), b, t])
        else:
            strokes[-1][1] = z
        # Pass over the chord in the same draw. The middle note of a
        # three-note chord remains in contact while the bow changes plane.
        # Play through the bass, then stay on the *pair* at the top of
        # the chord. The open A in the first bar has F underneath it.
        # A four-note chord rocks across three adjacent pairs.
        roll = sweep(b, t, z-a, concert, score_cues=score_cues)
        if concert and (b, t) in STOPPED_FIFTH:
            if keys != [61, 67, 69, 76] or z-a <= roll+42:
                raise ValueError(f"unplayable fifth in bar {b}")
            # Release the low pair and shift the D finger from G to A.
            # Stop the upper fifth with a single finger across D and A.
            # The gap on D is for the shift. The bow keeps travelling.
            notes.extend([(a, a+roll, 0, 61-tuning[0]),
                          (a, a+roll, 1, 67-tuning[1]),
                          (a+roll+42, z, 1, 69-tuning[1]),
                          (a+roll+42, z, 2, 76-tuning[2])])
            previous = 1
            continue
        if score_cues and (b, t) == (197, 0):
            # A grace note in this reading. Catch open A with D. Stop
            # A for F sharp just before arriving on the high D. Only
            # this first sweep has the open fifth under the chord.
            if i != 1 or keys != [62, 78, 86] or roll <= 51:
                raise ValueError("Unexpected chorale entrance")
            meet = a+roll-51
            notes.extend([(a, a+roll, 1, 0), (a, meet, 2, 0),
                          (meet, z, 2, 9), (a+roll, z, 3, 10)])
            continue
        inner = roll//2
        if score_cues and b == 176 and t >= 30:
            # Seven quick three-note turns. Keep the crossings in the
            # lower half of the bow so the wrist can come back in time.
            reach[a] = .245
        if score_cues and len(stops) == 4:
            # Leave the wrist time to cross the middle pair. In the
            # fast chords at 12 and 150 the old half-roll allowed just
            # 44 and 35 ms. Stay near the frog for a rapid turn. Aim
            # at 2.25 m/s at the grip for a cubic sweep through one
            # bridge interval (~0.28 rad). The loaded hand follows later.
            roll = max(roll, min(130, int(.33*(z-a))))
            # Ring out C sharp and move promptly over D/A to the open
            # fifth. The hand still crosses two distinct planes.
            inner = 70 if (b, t) == (2, 24) else max(70, roll//2)
            reach[a] = min(.595, 2.25*(roll//2)*.001/(1.5*.28))
        if (score_cues and notes and change and len(stops) == 1
                and abs(i-notes[-1][2]) == 3):
            # The outer strings need two clear intervals in flight.
            # Keep at least a third of each short note for speaking.
            start, end = notes[-1][:2]
            window = .001*(.66*(end-start)+.32*(z-a)+a-end)
            reach[a] = np.clip(2.25*window/(1.5*.56)-.04, .135, .595)
        for j, stop in enumerate(stops):
            start = a if j < 2 else a+roll+(j-2)*inner
            finish = z if j >= len(stops)-2 else a+roll+j*inner
            held = holds.get((b, t, keys[j]), n)
            if held > n:
                finish = clock[int(2*(tick+held))]
            if concert and 89 <= b <= 120:
                if 110 <= b <= 116:
                    # At the crest, roll each D/A or E/A stroke into
                    # a pair. The outside string leads by 42 ms. Use
                    # the actual arrival for the continuous finger below.
                    if t % 6 == 0:
                        finish = clock[int(2*(tick+6))]
                    else:
                        start = clock[int(2*(tick-3))]+42
                rolls[start] = tick
            # Keep the string choice and the score. Move the fingertip
            # by the open-pitch difference before planning the pressure.
            notes.append((start, finish, i+j, stop+OPEN[i+j]-tuning[i+j]))
    control = np.zeros((duration+1, 4, 4))
    control[:, :, :2] = 1.
    velocity = np.zeros(duration+1)
    draws = []
    lifts = np.ones_like(velocity)
    if score_cues:
        wish, read = asked(told, clock, duration+1)
        wide, turned = rolling(told, duration+1)
        if answer is not None:
            wish *= even_bow([(a, z, i, tuning[i]+stop, 0) for a, z, i, stop in notes], duration, answer, tuning)
    # Let the player change direction during a long written note without
    # adding another finger attack. Renew the pair once at the end
    # of the minor section and twice at the last cadence.
    spans = []
    for a, z, v, voices, b, t in strokes:
        if concert and (b, t) in ((132, 24), (256, 24)):
            changes = (a, a+2750, z) if b == 132 else (a, a+1480, a+2930, z)
            for start, end in zip(changes, changes[1:]):
                n = end-start
                u = np.arange(n)
                shape = ease(u/32)*ease((n-u)/42)
                if b == 132:
                    # Spare the middle of the outward draw. On the
                    # return let the sound bloom before D arrives.
                    if start == a:
                        shape *= 1.65-.97*ease((u-450)/780)
                    else:
                        shape *= .71+.86*ease(u/(n*.61))-.91*ease((u-.55*n)/(.32*n))
                else:
                    shape *= .74+1.16*np.exp(-u/250)+.56*ease((u/n-.52)/.4)
                if b == 256 and end == z:
                    lifts[start:end] = (ease((n-u-114)/88) if score_cues
                                        else ease((n-u-325)/105))
                    shape *= lifts[start:end]
                if score_cues:
                    shape = ease(u/32)*ease((n-u)/42)*lifts[start:end]*wish[start:end]
                spans.append((start, end))
                draws.append(v*shape if score_cues else .22*shape)
            continue
        spans.append((a, z))
        n = z-a
        u = np.arange(n)
        rock = sweep(b, t, n, concert, score_cues=score_cues)
        if concert:
            # A firm bite at the heel and an accelerating return. The
            # elbow turns quickly through each pair of strings. Draw
            # through the echo, then lift clear of the following bass.
            w = u/n
            echo = t == 60 and b in (1, 2, 3, 5, 6, 7, 249, 250, 251) and voices == 1
            rise = min(n*.17, 23 if voices >= 3 else 36)
            short_roll = score_cues and voices == 4 and n < 640
            if score_cues and (b == 1 or (b, t) == (2, 24)):
                rise = min(n*.17, 10)
            elif short_roll:
                rise = min(n*.17, 13)
            fall = min(.19*n, 620 if b == 257 else 28 if n < 500 else 54)
            shape = plain = ease(u/rise)*ease((n-u)/fall)
            if (b == 47 or 121 <= b <= 123 and t in (12, 30, 48)
                    or b == 255 and t < 48):
                # Keep the quick bow changes inside the sweep.
                shape = ease(u/16)*ease((n-u)/22)
                if b == 47:
                    shape *= 1.24-.41*ease(w) if t else .83+.34*ease(w)
                elif b == 255:
                    if t in (36, 42):
                        shape *= 1.16+.56*ease(w) if t == 36 else 1.8-.72*ease(w)
                    else:
                        shape *= 1+.56*ease((.34-w)/.3)+.42*ease(w)
                else:
                    shape *= 1.7-.88*ease(w/.33) if t == 12 else .94+.3*ease((w-.7)/.3)
            elif t in REBOUND.get(b, ()):
                # Spring off the separate low notes, carrying each
                # scale on one bow. Keep the full stroke on the leap.
                contact = .60 if t else .73
                lifts[a:z] = ease((contact-w)/.13)
                shape = ease(u/23)*ease((contact*n-u)/34)
            elif 169 <= b <= 175 or (b == 176 and t < 30):
                # Rebound on the four repeated bass strokes. Stay on
                # the string longer as the answering pairs broaden.
                contact = .82 if b == 176 else (.55 if 6 <= t <= 24 else .68) + .13*(b-169)/6
                lifts[a:z] = ease((contact-w)/.12)
                shape = ease(u/24)*ease((contact*n-u)/42)
                if score_cues:
                    # Lean on the beginning of each rebound. Gather
                    # through all four bass notes, then spend more hair
                    # on the two replies on E. Lift between high pairs.
                    pulse = ease((.44-w)/.30)
                    if b <= 171 and t in (30, 36):
                        shape *= 1.25+1.72*pulse
                    elif 6 <= t <= 24 and b != 176:
                        shape *= (.84+.98*pulse)*(.91+.19*(t-6)/18)
                    else:
                        shape *= .86+.74*pulse
                        if (b in (174, 175) and t >= 48) or b == 176:
                            lifts[a:z] *= ease((.63-w)/.16)
            elif b in (133, 209) and t == 0:
                # Leave room after the cadential octave before the new
                # mode. Come off more gradually before the major.
                lifts[a:z] = ease((n-540-u)/(640 if b == 133 else 360))
                shape *= 1.33-.86*ease((w-.16)/.48)
                shape *= (1.4-.9*w)*lifts[a:z]
            elif b in (133, 209) and t == 24:
                # Let the bass catch before drawing very quietly. In
                # the minor return play through the leading D on G.
                lifts[a:z] = ease(u/100)
                shape *= (.57+.087*ease(w) if b == 133 else .35+.27*ease(w))*lifts[a:z]
                if b == 209:
                    shape *= 1+1.4*ease((rock*1.33-u)/rock)
            elif b == 209 and t == 60:
                lifts[a:z] = ease((.91-w)/.19)
                shape *= (.58+.19*ease(w))*lifts[a:z]
            elif 185 <= b <= 200 and t == 0 and n >= 900:
                # Lift clear of the answering downbeat. Shorter where
                # the lower part is still moving in eighths.
                lifts[a:z] = ease((n-180-u)/90)
                shape *= lifts[a:z]
                if score_cues and b == 197:
                    shape *= .44+1.62*np.exp(-u/185)+.73*ease((w-.56)/.4)
            elif 89 <= b <= 120:
                # Carry the middle voice back from each outer note.
                throw = .14*np.sin(2*np.pi*(b+t/72)/2)
                shape = ease(u/24)*ease((n-u)/28)
                shape *= 1+throw*(1-2*ease((w-.29)/.34))
                if b <= 96:
                    shape *= .89 if t % 12 == 0 else 1.09
            elif score_cues and (b, t) == (196, 48):
                shape *= .82+.73*ease((w-.35)/.58)
            elif voices >= 3:
                # One sweep through the planes. Keep the arm moving
                # as the wrist turns, then save hair for the release.
                landing = rock*(voices-1)/2
                if score_cues and b == 1:
                    # One impulse at the heel. Carry the arm through
                    # the roll, then leave enough hair to accelerate
                    # through the end of F/A into the echo.
                    heel = 4.8*np.exp(-u/119)+1.2*ease((1.6*landing-u)/landing)
                    bloom = 1.55*ease((w-.04)/.14)*ease((.74-w)/.5)
                    shape *= 1.+heel+1.05*ease((w-.59)/.37)+.74*bloom
                elif score_cues and (b, t) == (2, 24):
                    # Carry the bass with a short push, then keep
                    # enough hair for the high pair and its answer.
                    shape *= .92+2.7*np.exp(-u/143)+.36*ease((w-.72)/.21)
                elif score_cues and b in (23, 24):
                    shape *= 1.+2.2*np.exp(-u/157)+.45*ease((w-.62)/.31)
                elif score_cues and (b == 197 or b == 198 and t):
                    shape *= .51+2.14*np.exp(-u/153)+.31*ease((w-.62)/.36)
                elif short_roll:
                    shape *= 1.65+.4*ease(w)+1.35*ease((1.45*landing-u)/landing)
                elif b == 1:
                    # Lean into the heel, then gather speed into the echo.
                    shape *= 1.04+1.94*ease((landing*1.88-u)/landing)+1.25*ease((w-.68)/.3)
                else:
                    shape *= .9+.32*ease(w)+1.55*ease((2.6*landing-u)/(1.6*landing))
                if (b, t) == (254, 48):
                    lifts[a:z] = ease((n-460-u)/90)
                    shape *= lifts[a:z]
                if t == 0 and b in LIFT_BEFORE_BASS:
                    # Let both upper notes ring as the arm comes off.
                    # Neither the bow nor the strings restart at the bass.
                    air = 220 if score_cues and b == 2 else LIFT_BEFORE_BASS[b]
                    lifts[a:z] = ease((n-air-u)/70)
                    shape *= lifts[a:z]
            elif (b, t) == (256, 60):
                if score_cues:
                    shape *= 1.26+2.87*np.exp(-u/185)+.56*ease((w-.41)/.44)
                else:
                    shape *= .68+1.7*np.exp(-u/260)+.64*ease((w-.48)/.45)
            elif b == 248 and t in (6, 42):
                # Gather speed towards the high G and take a new bow
                # at the summit. Save enough hair for the long low D.
                if t == 6:
                    shape *= .87+.66*ease((w-.31)/.55)
                else:
                    shape *= .80+1.32*ease((.42-w)/.33)+.54*ease((w-.64)/.30)
            elif score_cues and b == 17 and t == 24:
                # Save some hair for the turn, then spend it on the
                # two short notes before the change of direction.
                shape *= .91+.27*ease((.51-w)/.41)+.95*ease((w-.75)/.13)
            elif score_cues and b == 17 and t == 48:
                shape *= 1.16-.76*ease((w-.14)/.65)
                lifts[a:z] = ease((.89-w)/.12)
                shape *= lifts[a:z]
            elif echo and b == 1:
                lifts[a:z] = ease((n-u-70)/30)
                if score_cues:
                    shape = 1.4*ease(u/18)*(.71+1.37*ease((w-.17)/.58))*lifts[a:z]
                else:
                    shape = ease(u/23)*(.79+.86*ease(w/.77))*lifts[a:z]
            elif echo:
                lifts[a:z] = ease((.87-w)/.12)
                shape *= (.56+1.35*ease(w/.68))*lifts[a:z]
            else:
                shape *= .68+.69*np.sin(np.pi*w**(.62 if t == 24 else 1.32))
        else:
            attack = min(33 if voices >= 3 else 56, n*.20)
            release = min(410 if b == 257 else 118 if n > 680 else 48, .23*n)
            shape = ease((u-4)/attack)*ease((n-u)/release)
            point = .58 if 133 <= b <= 148 or t == 60 else .32
            shape *= .8+.47*np.sin(np.pi*(u/n)**(-np.log(2)/np.log(point)))
            if 89 <= b <= 96 and voices == 1:
                shape *= .72 + (1.20 if t % 12 else .65)*np.cos(np.pi*u/n*.85)**2*ease(1-u/n)
                shape *= 1-.57*ease((u/n-.34)/.22)
            if 85 <= b <= 88:
                shape *= 1+.36*(u/n-.5)
            if voices >= 3:
                shape *= (1+.68*np.exp(-((u-.43*rock)/(.38*rock))**2)
                          +.84*np.exp(-((u-1.58*rock)/(.34*rock))**2))
        if b == 257:
            shape *= .70+1.25*(1-u/n)**2+.35*np.cos(2*np.pi*u/n)
            if concert:
                # Release the first D before reversing. Leave the finger
                # down, then spend a little more hair on the second bite.
                if score_cues:
                    # Keep the two Ds connected by the stopped string.
                    # Let the hair off the string while the arm brakes.
                    lifts[a-50:a] = ease((np.arange(50, 0, -1)-17)/33)
                    lift = ease((n-u)/125)
                    lifts[a:z] *= lift
                    # Renew the D, save hair after the accent and let
                    # the last outward draw broaden into the release.
                    shape = ease(u/19)*lift*(.58+4.95*np.exp(-u/213)
                                              +.22*ease((w-.21)/.41)+.57*ease((w-.73)/.12))
                else:
                    lifts[a-129:a] = ease((np.arange(129, 0, -1)-90)/39)
                    shape *= 1+1.8*np.exp(-u/190)
        if score_cues:
            # A held note goes as it was read. The figure of a short one is the
            # player's, about the level of the mark.
            shape = (plain*lifts[a:z] if read[a:z].mean() > .5 else shape/np.sqrt(np.mean(shape**2)))*wish[a:z]
        draws.append(shape*v)
    bounds = np.array([reach.get(a, .595) for a, _ in spans]+[.595])
    within = None
    if limits is not None:
        # While it turns to another string the bow may only be so far out.
        # Where the stroke begins and ends is still free.
        within = []
        for (a, z), shape in zip(spans, draws, strict=True):
            held = np.flatnonzero(limits[a:z] < .595)
            within.append(list(zip((np.cumsum(shape)/shape.sum())[held], limits[a+held])))
    if concert:
        drag, inertia = resistance(notes, duration+1, wires, tuning)
        ways = None
        if score_cues:
            begun = {r[0] for r in strokes}
            planned = directions(draws, spans, bounds, np.array([a not in begun for a, _ in spans]), within)
            ways = np.sign(np.diff(planned))
            for j, moments in enumerate(within or ()):
                if moments:
                    # Both ends may move by what the plan leaves free there.
                    free = min(far-(1-s)*planned[j]-s*planned[j+1] for s, far in moments)
                    bounds[j:j+2] = np.minimum(bounds[j:j+2], planned[j:j+2]+max(free, 0.))
        turns, needs = gather(draws, spans, drag, inertia, bounds, ways)
    else:
        turns = distribute(draws, limit=bounds)
    for (a, z), shape, dx in zip(spans, draws, np.diff(turns), strict=True):
        velocity[a:z] = dx*1000*shape/shape.sum()
    position = turns[0]+np.cumsum(velocity)*.001
    control[:, :, 2] = velocity[:, None]
    starts = {r[0] for r in strokes}
    crossings = []
    seated = set()
    for i in range(4):
        string = [r for r in notes if r[2] == i]
        length, tension, mu = wires[i, :3]
        for j, (a, z, _, stop) in enumerate(string):
            row = control[:, i]
            ratio = 2**(-stop/12)
            legato = j and string[j-1][1] == a and a not in starts
            if j and string[j-1][3] != stop:
                width = 8 if legato else 19
                row[a-width:a, 1] *= 1-(.42 if legato else .96)*ease(np.arange(width)/(.72*width))
            if stop and (a, i) not in seated:
                # One left-hand gesture across repeated strokes of a
                # broken chord. The bass of a four-string figure comes
                # back after eight attacks. Don't span an absent beat.
                end = z
                k = j+1
                previous_tick = rolls.get(a)
                while k < len(string) and previous_tick is not None:
                    t, finish, _, next_stop = string[k]
                    if next_stop != stop or t not in rolls or rolls[t]-previous_tick > 24:
                        break
                    previous_tick = rolls[t]
                    seated.add((t, i))
                    end = finish
                    k += 1
                until = string[k][0] if k < len(string) else duration
                # Keep the final D stopped during free decay. Returning
                # abruptly to the open G here sounds a third note.
                release = min(until, end+260)
                if concert and last_bar == 257 and end == bars[-1]:
                    release = duration+1
                row[a:release, 0] = ratio
                row[a:release, 1] *= .989
                if release < until and until-release > 10:
                    row[release-55:release, 1] *= 1-.98*ease(np.arange(55)/36)
                running = bars[min(84, last_bar)] <= a < bars[min(96, last_bar)]
                span = end-a
                if span > (120 if running else 225):
                    u = np.arange(span)
                    # A single rocking wrist. Fixed physical excursion
                    # shrinks in high positions. Let the vibrato bloom
                    # behind the attack and narrow on the release.
                    envelope = (ease((u-16)/min(144, .38*span))*ease((span-u)/min(102, .34*span))
                                if running else ease((u-24)/144)*ease((span-u)/102))
                    rock = .0044*ratio**.6*envelope
                    phase = 5.7*(u+a)/1000-.29*np.cos((u+a)/740)
                    if concert:
                        # One changing wrist speed for all stopped notes.
                        # Centre the swing a little below the finger's
                        # arrival pitch, and ease into the shift from below.
                        s = (u+a)/1000
                        phase = (5.95*s-.27*np.cos(2.4*s)-.048*np.sin(6.1*s))
                        rock *= .83+.21*np.sin(3.3*s)-.10*np.cos(8.4*s)
                        if score_cues:
                            # As far as the recital's hand rolls in this note. The reading is a
                            # mean over the note, the roll itself blooms and narrows.
                            bloom = envelope/max(.6, envelope[min(45, span//4):-min(30, span//4)].mean())
                            rock = length*ratio*wide[a:end]*np.log(2)/1200*bloom
                            phase = turned[a:end]
                        scoop = 0 if legato or span < 420 else .0021*ratio*(1-ease(u/87))
                        if score_cues and i == 0 and last_bar == 257 and bars[-2] in (a, end):
                            # Keep the hand rocking across the bow change.
                            # Centre on open D, relax the wrist, then widen
                            # again before the two strings ring freely.
                            first = a if end == bars[-2] else string[j-1][0]
                            dt = u+a-bars[-2]
                            hold = ease((u+a-first-10)/185)*ease((bars[-1]-a-u)/160)
                            rock = .0055*ratio**.6*hold*(.55+.50*ease((650-dt)/550)+.42*ease(dt/3600))
                        else:
                            row[a:end, 0] += (.19*rock+scoop)/length
                    row[a:end, 0] += rock*np.sin(2*np.pi*phase)/length
            u = np.arange(z-a)
            touch = ease(u/min(14, .14*(z-a)))*ease((z-a-u-2)/min(39, .16*(z-a)))
            # Available string force scales with characteristic impedance,
            # speed and inverse fractional bowing distance.
            drive = np.sqrt(tension*mu)*ratio*length/wires[i, 6]
            if concert:
                # Seat the ribbon ahead of the change of speed. The hand
                # anticipates the peak by up to 32 ms on a long note.
                lead = min(32, (z-a)//8)
                ahead = np.minimum(u+lead, z-a-1)
                grip = drive*(.66*abs(velocity[a+ahead])+.43*abs(velocity[a:z]))
                # What the hand adds of itself. In a quiet draw it adds less.
                hand = min(1., abs(velocity[a:z]).max()/MEZZO_FORTE) if score_cues else 1.
                grip += .17*hand
                # Lean into a sustained draw but unload as bow speed
                # falls. A fixed extra weight can crush a slow double stop.
                # Scale the extra effort by the same string impedance
                # and fractional bow position as the underlying stroke.
                lean = ease((z-a-180)/420)*ease(u/92)*ease((z-a-u)/165)
                speed = abs(velocity[a:z])
                grip += np.minimum(.52, .42*drive*speed)*lean*ease(1-speed/.55)
                # Short pinch before a fresh stroke (Demoucron 2010).
                if a in starts:
                    grip += .46*hand*ease(1-u/min(90, .44*(z-a)))
                grip = np.maximum(grip, HELD/pressure*drive*abs(velocity[a:z]))
                row[a:z, 3] = pressure*touch*grip*lifts[a:z]
                if score_cues and a == 0:
                    # Let the index settle on G before turning towards
                    # F and open A. Limit the combined effort below.
                    if i == 0:
                        row[a:z, 3] *= 1.35
                    row[a:z, 3] *= 1.-.08*ease((275-u)/128)
            else:
                row[a:z, 3] = pressure*touch*(.14+1.18*drive*abs(velocity[a:z]))
            if legato:
                row[a-12:a+12, 3] = np.linspace(row[a-12, 3], row[a+12, 3], 24, endpoint=False)
    # Adjacent-string crossing in a single draw. Hand over one continuous
    # load, seating the new stop before the roll. Never bridge over a rest,
    # a skipped string or either side of an already rolling chord.
    for j, (a, z, i, _) in enumerate(notes[:-1]):
        t, end, k, _ = notes[j+1]
        if (z != t or t in starts or abs(k-i) != 1 or min(z-a, end-t) < 56
                or (j and notes[j-1][1] > t-24)
                or (j+2 < len(notes) and notes[j+2][0] < t+24)):
            continue
        if (t, k) not in seated:
            control[t-18:t, k, :2] = control[t, k, :2]
        crossings.append((t, i, k))
        region = control[t-18:t-18+HANDOVER_MS, :, 3]
        w = ease(np.arange(HANDOVER_MS)/(HANDOVER_MS-1))
        force = (1-w)*region[0, i]+w*region[-1, k]
        region[:, i] = (1-w)*force
        region[:, k] = w*force
        if concert and k == 1 and notes[j+1][3] == 0:
            # Skim across to open D in the same draw. Rolling the full
            # weight through the crossing can trap this long string
            # under the ribbon, especially in a very slow slur (248).
            # Ease off over 17 ms on each side of a 6 ms clearance.
            dt = np.arange(-20, 21)
            control[t-20:t+21, :, 3] *= ease((abs(dt)-3)/17)[:, None]
        elif concert and k == 1:
            # On the return of a high arpeggio the wrist can be near
            # rest. Unweight the short stopped D as the bow slows.
            dt = np.arange(end-t)
            lift = ease(dt/16)*ease((end-t-dt)/16)
            lift *= ease((.15-abs(velocity[t:end]))/.05)
            control[t:end, k, 3] *= 1-.28*ease(notes[j+1][3]/7)*lift
    # The printed forte stroke of Askenfelt's first player reached
    # 2.3 N. Limit hand effort across *both* contacts together, keeping
    # the changing pressure centre instead of clipping each string.
    force = control[:, :, 3]
    if concert:
        # Turn the wrist toward the singing voice after landing a chord.
        # Transfer part of the bass load without increasing hand force.
        # Work inside the overlap only, including at a change of pair.
        for a, z, _, voices, b, tick in strokes:
            if (b, tick) == (209, 0):
                # Tilt off the open D, keeping the stopped octave on A.
                force[a:z, 1] *= ease((.66-np.arange(z-a)/(z-a))/.26)
            if voices < 2 or z-a < 420:
                continue
            for i in range(3):
                bass, top = force[a:z, i:i+2].T
                both = np.flatnonzero((bass > 0) & (top > 0))
                if len(both) < 420:
                    continue
                t = np.arange(len(both))/len(both)
                give = .38*ease((t-.08)/.45)*ease((1-t)/.12)
                shift = give*ease(abs(velocity[a+both])/.28)*np.minimum(bass[both], top[both])
                bass[both] -= shift
                top[both] += shift
                if score_cues and i == 0 and (b, tick) in ((256, 60), (257, 0)):
                    # Lead with the fourth finger's singing D, then
                    # move the weight across the unison. Leave G
                    # stopped but lift the hair from it before D.
                    roll = ease((t-.80)/.145) if b == 257 else 0.
                    lean = .84*ease((.68-t)/.18)
                    turn = roll*bass[both]-lean*top[both]
                    bass[both] -= turn
                    top[both] += turn
                if score_cues and b == 1 and i == 1:
                    # Follow the roll onto the open A as soon as it
                    # reaches the ribbon. Ease back for the next draw.
                    turn = .4*ease(both/175)*ease((1.-t)/.14)*bass[both]
                    bass[both] -= turn
                    top[both] += turn
                if score_cues and (b, tick, i) == (2, 24, 2):
                    # Roll the hand onto E while A continues underneath.
                    turn = .32*ease(t/.06)*ease((1.-t)/.22)*bass[both]
                    bass[both] -= turn
                    top[both] += turn
                if i == 2:
                    # A stopped steel E takes less weight than its wound
                    # neighbour. Release part of the hand load rather
                    # than crushing the top note of a sustained pair.
                    stopped = ease((1-control[a+both, 3, 0])/.06)
                    top[both] *= 1-.28*stopped
        for (a, z), need in zip(spans, needs, strict=True):
            press(force, velocity, drag, lifts, a, z, need)
    force /= np.maximum(1., force.sum(axis=1)/ARM)[:, None]
    if np.any((force[:, 0] > 0) & (force[:, 3] > 0)) or np.any(force[:, :2]*force[:, 2:]):
        raise ValueError("non-adjacent stopped strings")
    if not (.054 <= position.min() <= position.max() <= .596):
        raise ValueError("stroke off the ribbon")
    if score_cues:
        return position, control, bars, notes, starts, crossings
    return position, control, bars, notes
