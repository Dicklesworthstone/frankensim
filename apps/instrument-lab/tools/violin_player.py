"""Interpret Bach's written voices as one right hand and four finger stops."""
from itertools import groupby
from pathlib import Path

import numpy as np

SCORE = Path(__file__).resolve().parents[3]/"data/instruments/phrases/bwv1004.tsv"
OPEN = (55, 62, 69, 76)
# The two highest open pitches would break solid PX 0314 wires.
GOLD_OPEN = (55, 62, 64, 66)
# The stopped final D leaves the open D free to ring sympathetically.
# Continue integrating the same assembly after the hand has let go.
RING_MS = 5000
# Phrases: score bar, quarter notes/minute and intended draw speed (m/s).
# Performance choices. No reference or receiver signal enters this module.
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


def arpeggio(chord):
    # Campanella. Keep the open D pedal on the middle string with
    # stopped F4 on G and A5 on A in Bach's written-out model.
    if len(chord) == 3 and chord[0] == 62 and 62 < chord[1] <= 67 and chord[2] >= 76:
        return [(chord[1], 0), (62, 1), (chord[2], 2), (62, 1)]
    first, _ = fingering(chord, 1)
    pattern = {1: [0], 2: [0, 1], 3: [1, 0, 1, 2],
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


def events():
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
                pattern = arpeggio(chord)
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
            # Use the fourth finger to sing the echo of the open A/E.
            # Keep the closing D on the G string through the fermata.
            plane = 0 if bar == 257 or (bar, t) == (256, 60) else None
            if keys in ([69], [76]) and t == 60 and bar in (1, 2, 5, 6, 126, 249, 250):
                plane = OPEN.index(keys[0])-1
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


def tempo(last_bar, concert=False):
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
    if concert:
        # An agogic edition. In the first statement, let the little echo
        # clear the chord before the bass re-enters. Take back time going
        # into the fourth bar. Later returns get less and less of the
        # opening breadth until the final, slower statement.
        factors = np.interp(bar+q/3,
                            [1, 5, 8, 17, 33, 49, 65, 85, 89, 105, 119, 129, 133, 141,
                             157, 173, 185, 193, 201, 207, 209, 217, 233, 248, 249, 256, 257],
                            [1, 1.08, 1.03, 1.06, .99, 1.05, 1, 1, 1, .95, 1.02, 1.04,
                             1.13, 1.02, .97, 1.03, 1.08, .99, 1, .98, 1.12, 1.02, .94,
                             1, 1.17, 1.14, 1.18])
        dt = np.diff(clock)*factors
        for b, beat, span, ms in [(1, 24, 36, 2080), (1, 60, 12, 850),
                                  (2, 0, 24, 1730), (2, 24, 36, 2230), (2, 60, 12, 680),
                                  (3, 0, 24, 1620), (3, 24, 36, 2080), (3, 60, 12, 710)]:
            if b <= last_bar:
                first = 2*(72*(b-1)+beat-24)
                cell = dt[first:first+2*span]
                cell *= ms/cell.sum()
        clock = np.rint(np.r_[0, np.cumsum(dt)]).astype(int)
    return clock


def distribute(draws):
    """Choose all turn points together, including the start of each slur.

    Minimise squared departure from the intended travel with more weight
    per metre on short notes. Moving one turn adjusts the hair available
    on *both* adjacent strokes. Opposite turns are independent, so solve
    even and odd turns alternately. Bounds include clearance at the frog
    and tip and the velocity ceiling of each individual profile.
    """
    wanted = np.array([min(.52, v.sum()/1000) for v in draws])
    ceiling = np.array([min(.54, .79*v.sum()/v.max()/1000) for v in draws])
    minimum = np.minimum(.32*wanted, .055)
    weight = 1/(.02+wanted)
    sign = np.where(np.arange(len(wanted)) % 2, -1., 1.)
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


def sweep(t, n, concert):
    if concert:
        return min(285 if t == 24 else 202, n//4)
    return min(176 if t == 24 else 134, n//4)


def perform(wires, last_bar=257, pressure=1., tuning=OPEN, *, concert=False):
    bar, _, speed = PHRASES.T
    clock = tempo(last_bar, concert)
    bars = clock[2*np.maximum(0, 72*np.arange(last_bar+1)-24)]
    duration = int(clock[-1]+RING_MS)
    strokes, notes = [], []
    previous = 1
    for b, t, n, keys, change, plane in events():
        if b > last_bar:
            break
        tick = 72*(b-1)+t-24
        a, z = clock[int(2*tick)], clock[int(2*(tick+n))]
        i, stops = (fingering(keys, previous) if plane is None
                    else (plane, [keys[0]-OPEN[plane]]))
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
            strokes.append([a, z, v*accent*contour, len(keys), b, t])
        else:
            strokes[-1][1] = z
        # Pass over the chord in the same draw. The middle note of a
        # three-note chord remains in contact while the bow changes plane.
        # Play through the bass, then stay on the *pair* at the top of
        # the chord. The open A in the first bar has F underneath it.
        # A four-note chord rocks across three adjacent pairs.
        roll = sweep(t, z-a, concert)
        if concert and keys == [61, 67, 69, 76] and z-a > 1000:
            # Release the low pair and shift the D finger from G to A.
            # Stop the upper fifth with a single finger across D and A.
            # The gap on D is for the shift. The bow keeps travelling.
            notes.extend([(a, a+roll, 0, 61-tuning[0]),
                          (a, a+roll, 1, 67-tuning[1]),
                          (a+roll+42, z, 1, 69-tuning[1]),
                          (a+roll+42, z, 2, 76-tuning[2])])
            previous = 1
            continue
        for j, stop in enumerate(stops):
            start = a if j < 2 else a+roll+(j-2)*roll//2
            finish = z if j >= len(stops)-2 else a+roll+j*roll//2
            # Keep the string choice and the score. Move the fingertip
            # by the open-pitch difference before planning the pressure.
            notes.append((start, finish, i+j, stop+OPEN[i+j]-tuning[i+j]))
    control = np.zeros((duration+1, 4, 4))
    control[:, :, :2] = 1.
    velocity = np.zeros(duration+1)
    draws = []
    lifts = np.ones_like(velocity)
    for a, z, v, voices, b, t in strokes:
        n = z-a
        u = np.arange(n)
        rock = sweep(t, n, concert)
        if concert:
            # A firm bite at the heel and an accelerating return. The
            # elbow turns quickly through each pair of strings. Draw
            # through the echo, then lift clear of the following bass.
            w = u/n
            echo = t == 60 and b in (1, 2, 3, 5, 6, 7, 249, 250, 251) and voices == 1
            rise = min(n*.17, 23 if voices >= 3 else 36)
            fall = min(.19*n, 620 if b == 257 else 28 if n < 500 else 54)
            shape = ease(u/rise)*ease((n-u)/fall)
            if 89 <= b <= 120:
                # One outward throw and its rebound. Give the long
                # middle string less bow on the way to the next plane.
                throw = .44+.17*np.sin(2*np.pi*(b+t/72)/2)
                shape = ease(u/24)*ease((n-u)/28)
                shape *= 1+throw*(1-2*ease((w-.29)/.34))
                if b <= 96:
                    shape *= .89 if t % 12 == 0 else 1.09
            elif voices >= 3:
                shape *= (1.03-.46*w+.44*ease((w-.46)/.45)
                          +1.22*np.exp(-((u-.36*rock)/(.32*rock))**2)
                          +1.14*np.exp(-((u-rock*(1.22 if voices == 3 else 1.70))/(.29*rock))**2))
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
                lifts[a-129:a] = ease((np.arange(129, 0, -1)-90)/39)
                shape *= 1+1.8*np.exp(-u/190)
        draws.append(shape*v)
    turns = distribute(draws)
    for (a, z, *_), shape, dx in zip(strokes, draws, np.diff(turns), strict=True):
        velocity[a:z] = dx*1000*shape/shape.sum()
    position = turns[0]+np.cumsum(velocity)*.001
    control[:, :, 2] = velocity[:, None]
    starts = {r[0] for r in strokes}
    for i in range(4):
        string = [r for r in notes if r[2] == i]
        length, tension, mu = wires[i, :3]
        for j, (a, z, _, stop) in enumerate(string):
            row = control[:, i]
            ratio = 2**(-stop/12)
            following = string[j+1] if j+1 < len(string) else None
            until = following[0] if following else duration
            legato = j and string[j-1][1] == a and a not in starts
            if j and string[j-1][3] != stop:
                width = 8 if legato else 19
                row[a-width:a, 1] *= 1-(.42 if legato else .96)*ease(np.arange(width)/(.72*width))
            if stop:
                release = min(until, z+260)
                row[a:release, 0] = ratio
                row[a:release, 1] *= .989
                if release < until and until-release > 10:
                    row[release-55:release, 1] *= 1-.98*ease(np.arange(55)/36)
                running = bars[min(84, last_bar)] <= a < bars[min(96, last_bar)]
                if z-a > (120 if running else 225):
                    u = np.arange(z-a)
                    # A single rocking wrist. Fixed physical excursion
                    # shrinks in high positions. Let the vibrato bloom
                    # behind the attack and narrow on the release.
                    envelope = (ease((u-16)/min(144, .38*(z-a)))*ease((z-a-u)/min(102, .34*(z-a)))
                                if running else ease((u-24)/144)*ease((z-a-u)/102))
                    rock = .0044*ratio**.6*envelope
                    phase = 5.7*(u+a)/1000-.29*np.cos((u+a)/740)
                    if concert:
                        # One changing wrist speed for all stopped notes.
                        # Centre the swing a little below the finger's
                        # arrival pitch, and ease into the shift from below.
                        s = (u+a)/1000
                        phase = (5.95*s-.27*np.cos(2.4*s)-.048*np.sin(6.1*s))
                        rock *= .83+.21*np.sin(3.3*s)-.10*np.cos(8.4*s)
                        scoop = 0 if legato or z-a < 420 else .0021*ratio*(1-ease(u/87))
                        row[a:z, 0] += (.19*rock+scoop)/length
                    row[a:z, 0] += rock*np.sin(2*np.pi*phase)/length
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
                grip = .17+drive*(.66*abs(velocity[a+ahead])+.43*abs(velocity[a:z]))
                # Lean into a sustained draw but unload as bow speed
                # falls. A fixed extra weight can crush a slow double stop.
                # Scale the extra effort by the same string impedance
                # and fractional bow position as the underlying stroke.
                lean = ease((z-a-180)/420)*ease(u/92)*ease((z-a-u)/165)
                speed = abs(velocity[a:z])
                grip += np.minimum(.52, .42*drive*speed)*lean*ease(1-speed/.55)
                # Short pinch before a fresh stroke (Demoucron 2010).
                if a in starts:
                    grip += .46*ease(1-u/min(90, .44*(z-a)))
                row[a:z, 3] = pressure*touch*grip*lifts[a:z]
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
        before = control[t-18:t, k]
        before[:, :2] = control[t, k, :2]
        region = control[t-18:t+14, :, 3]
        w = ease(np.arange(32)/31)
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
        for a, z, _, voices, _, _ in strokes:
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
                if i == 2:
                    # A stopped steel E takes less weight than its wound
                    # neighbour. Release part of the hand load rather
                    # than crushing the top note of a sustained pair.
                    stopped = ease((1-control[a+both, 3, 0])/.06)
                    top[both] *= 1-.28*stopped
    force /= np.maximum(1., force.sum(axis=1)/2.3)[:, None]
    if np.any((force[:, 0] > 0) & (force[:, 3] > 0)) or np.any(force[:, :2]*force[:, 2:]):
        raise ValueError("non-adjacent stopped strings")
    if not (.054 <= position.min() <= position.max() <= .596):
        raise ValueError("stroke off the ribbon")
    return position, control, bars, notes
