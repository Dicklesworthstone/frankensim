"""Interpret Bach's written voices as one right hand and four finger stops."""
from itertools import groupby
from pathlib import Path

import numpy as np

SCORE = Path(__file__).resolve().parents[3]/"data/instruments/phrases/bwv1004.tsv"
OPEN = (55, 62, 69, 76)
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
            group = 0
            if (bar == 4 and t >= 48) or (73 <= bar <= 74 and t < 48):
                group = 24
            elif (bar == 5 and t < 24) or 81 <= bar <= 88 or 121 <= bar <= 124:
                group = 12
            elif bar == 89 or n == 3:
                group = 6
            elif 29 <= bar <= 32 or 217 <= bar <= 220:
                group = 12
            yield bar, t, n, keys, not group or t % group == 0, 0 if bar == 257 else None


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


def perform(wires, last_bar=257, pressure=1.):
    bar, bpm, speed = PHRASES.T
    ticks = np.arange(24, last_bar*72)
    beat = 1+ticks/72
    breaths = np.where(np.isin(ticks//72+1, [8, 24, 64, 88, 120, 132, 208, 248, 256]),
                       .18*(ticks % 72/72)**3, 0.)
    clock = np.rint(np.r_[0, np.cumsum(60000/24/np.interp(beat, bar, bpm)*(1+breaths))]).astype(int)
    bars = clock[np.maximum(0, 72*np.arange(last_bar+1)-24)]
    duration = int(clock[-1]+1800)
    strokes, notes = [], []
    previous = 1
    for b, t, n, keys, change, plane in events():
        if b > last_bar:
            break
        tick = 72*(b-1)+t-24
        a, z = clock[tick], clock[tick+n]
        i, stops = (fingering(keys, previous) if plane is None
                    else (plane, [keys[0]-OPEN[plane]]))
        previous = i
        if change or not strokes or strokes[-1][1] != a:
            v = np.interp(b+t/72, bar, speed)
            strokes.append([a, z, v*(1.10 if t == 24 else 1. if t == 0 else .94)])
        else:
            strokes[-1][1] = z
        # Pass over the chord in the same draw. The middle note of a
        # three-note chord remains in contact while the bow changes plane.
        roll = min(205, (z-a)//3)
        for j, stop in enumerate(stops):
            start = a if j < 2 else a+roll+(j-2)*roll//2
            finish = z if j >= len(stops)-2 else a+roll+j*roll//2
            if len(stops) >= 3 and j == len(stops)-2:
                finish = min(finish, a+roll+min(430, (z-a)//3))
            notes.append((start, finish, i+j, stop))
    control = np.zeros((duration+1, 4, 4))
    control[:, :, :2] = 1.
    velocity = np.zeros(duration+1)
    x = .105
    for j, (a, z, speed) in enumerate(strokes):
        sign = 1 if j % 2 == 0 else -1
        n = z-a
        u = np.arange(n)
        profile = ease(u/min(36, n*.19))*ease((n-u)/min(50, n*.24))
        profile *= 1+.38*np.exp(-((u/n-.11)/.11)**2)-.24*(u/n)**2+.14*np.sin(3*np.pi*u/n)
        # Reserve hair for the next stroke, even after short up-bows.
        room = .595-x if sign > 0 else x-.055
        distance = min(room, speed*profile.sum()/1000)
        if j+1 < len(strokes):
            p, q, v = strokes[j+1]
            want = min(.45, (q-p)*v*.00085)
            distance = max(distance, min(want-(.54-room), .50*profile.sum()/1000))
        velocity[a:z] = sign*distance*1000*profile/profile.sum()
        x += sign*distance
    position = .105+np.cumsum(velocity)*.001
    control[:, :, 2] = velocity[:, None]
    for i in range(4):
        string = [r for r in notes if r[2] == i]
        length, tension, mu = wires[i, :3]
        for j, (a, z, _, stop) in enumerate(string):
            row = control[:, i]
            ratio = 2**(-stop/12)
            following = string[j+1] if j+1 < len(string) else None
            until = following[0] if following else duration
            if j and string[j-1][3] != stop:
                row[a-15:a, 1] *= 1-.96*ease(np.arange(15)/10)
            if stop:
                release = min(until, z+170)
                row[a:release, 0] = ratio
                row[a:release, 1] *= .989
                if release < until:
                    row[release-55:release, 1] *= 1-.98*ease(np.arange(55)/36)
                if z-a > 350:
                    u = np.arange(z-a)
                    rock = .0025*ease((u-50)/190)*ease((z-a-u)/85)
                    row[a:z, 0] += rock*np.sin(2*np.pi*(5.3+.28*np.sin(a/900))*u/1000)/length
            u = np.arange(z-a)
            touch = ease(u/min(26, .15*(z-a)))*ease((z-a-u-2)/min(42, .19*(z-a)))
            # Available string force scales with characteristic impedance,
            # speed and inverse fractional bowing distance.
            drive = np.sqrt(tension*mu)*ratio*length/wires[i, 6]
            row[a:z, 3] = pressure*touch*(.23+1.2*drive*abs(velocity[a:z]))
    if not (.054 <= position.min() <= position.max() <= .596):
        raise ValueError("stroke off the ribbon")
    return position, control, bars, notes
