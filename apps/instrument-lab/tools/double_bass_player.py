"""Concert-pitch transcription and two-hand planning for the Martín sonata.

This file supplies player decisions. It never opens a recording. Contact,
reach, balance and the complete continuous trajectory are solved by
fs-sliding-spans, as they are when a visitor plays.
"""
from dataclasses import dataclass
from itertools import permutations, product
import math
import re

import numpy as np

from double_bass import DATA, OPEN, SCALE, SPEC, performer

SCORE = DATA / "instruments/phrases/martin-sonata.score"
RATE = 48000
ORIGIN, END = 13., 603.
# Resting offsets and excursions in fs-sliding-spans::player, m.
HOME = (.028, .059, .084, .107)
SPREAD = (.028, .018, .018, .016)
LIMIT = SPEC["travel"][0]
MAX_HAND = SCALE*(1.-2**(-LIMIT/12))-HOME[-1]-SPREAD[-1]


@dataclass
class Cue:
    phrase: int
    time: float
    pitches: tuple
    mark: str
    weight: int
    end: float = 0.
    stops: tuple = ()
    hand: float | None = None
    start: float = 0.

    @property
    def string(self):
        return tuple(i for i, fret in self.stops)

    @property
    def centre(self):
        return sum(self.string)/len(self.string)


def score(source=SCORE):
    titles, notes, extra = {}, [], []
    for text in source.read_text().splitlines():
        line = text.partition("#")[0].strip()
        if not line:
            continue
        if line.startswith("P"):
            key, name = line.split(maxsplit=1)
            phrase = int(key[1:])
            if phrase != len(titles)+1:
                raise ValueError("Nonconsecutive phrase")
            titles[phrase] = name
            continue
        words = iter(line.split())
        for sec, token in zip(words, words, strict=True):
            t = float(sec.removeprefix("p"))
            if not (ORIGIN <= t < END):
                raise ValueError(sec)
            if not sec.startswith("p") and notes and not notes[-1].end:
                if t <= notes[-1].time:
                    raise ValueError(f"Check order at {sec}")
                notes[-1].end = t
            if token == ".":
                continue
            m = re.fullmatch(r"(\d+(?:/\d+)?)([:=~<>!t^*])([1-9])", token)
            if not m:
                raise ValueError(token)
            pitches = tuple(map(int, m[1].split("/")))
            cue = Cue(phrase, t, pitches, m[2], int(m[3]))
            if sec.startswith("p"):
                if cue.mark != "*" or len(pitches) != 1 or pitches[0] not in OPEN:
                    raise ValueError("Expected one open course under the free finger")
                extra.append(cue)
            else:
                notes.append(cue)
    if not notes or not notes[-1].end or any(a.end>b.time for a,b in zip(notes,notes[1:])):
        raise ValueError("Missing release or out of order")
    return titles, notes, extra


def position(fret):
    return SCALE*(1.-2**(-fret/12))


def homes(stops):
    # Feasible palm locations for a pair of notes or a single stop.
    # Preserve the order of the digits, including for a downward interval.
    points = sorted(position(n) for _, n in stops if n)
    if not points:
        return [None]
    choices = set()
    for digits in product(range(4), repeat=len(points)):
        if len(points)==2:
            dx = points[1]-points[0]
            if (dx < .0005 and digits[0]!=digits[1]) or (dx >= .0005 and (dx<.007 or digits[1]<=digits[0])):
                continue
        lo, hi = 0., MAX_HAND
        for x, d in zip(points,digits):
            lo = max(lo, x-HOME[d]-SPREAD[d])
            hi = min(hi, x-HOME[d]+SPREAD[d])
        if lo <= hi:
            choices.add(round((lo+hi)/2,6))
    return sorted(choices)


def fingerings(cue, blocked):
    for first in range(5-len(cue.pitches)):
        for pitches in permutations(cue.pitches):
            stops = tuple((i,n-OPEN[i]) for i,n in enumerate(pitches,first))
            if any(i in blocked or not 0 <= n <= LIMIT for i,n in stops):
                continue
            # Keep the first four answers on E, so the open A can
            # sound through the change (performance map P01–03).
            if cue.phrase <= 3 and pitches[0] >= 55 and first != 2:
                continue
            for hand in homes(stops):
                yield stops, hand


def finger(notes, extra):
    """Least-travel path subject to pad spread, open pedals and crossings."""
    prior = [(0., (), None)]
    links = []
    last = None
    for c in notes:
        blocked = {OPEN.index(p.pitches[0]) for p in extra if c.time-.07 <= p.time < c.end+.02}
        row, parents = [], []
        for stops, hand in fingerings(c, blocked):
            # Prefer ringing open courses and the thin wire for high notes.
            cost = sum(.05*fret+.003*fret**2 if fret else -1.45 for _,fret in stops)
            if c.mark=="t":
                cost += .65*abs(stops[0][0]-2)
            lane = (stops[0][0]+stops[-1][0])/2
            def transition(k):
                prev, pos, anchor = prior[k]
                if not pos or c.time-last.end > .52:
                    return prev
                crossing = abs(lane-(pos[0][0]+pos[-1][0])/2)
                shift = 0. if hand is None or anchor is None else abs(hand-anchor)
                connected = c.mark in "=~>" and c.time==last.end
                leave = 4. if c.mark=="~" else 1.1 if connected else .55
                # As the available time shrinks, a wide leap becomes
                # expensive, particularly when the arm must change plane.
                need = max(shift/1.45, crossing*.027)
                hurry = max(0., need-.34*(c.time-last.time))
                return prev+leave*crossing+shift*6.+220*hurry**2
            value, parent = min((transition(k),k) for k in range(len(prior)))
            row.append((value+cost,stops,hand))
            parents.append(parent)
        if not row:
            raise ValueError(f"No adjacent strings and hand position at {c.time}")
        links.append((row,parents))
        prior, last = row,c
    best = min(range(len(prior)), key=lambda k: prior[k][0])
    for c,(row,parents) in zip(reversed(notes),reversed(links),strict=True):
        _,c.stops,c.hand = row[best]
        best = parents[best]
    return notes


def cue_times(notes):
    last = None
    for c in notes:
        if last is None:
            lead = .07
        else:
            shift = abs(last.hand-c.hand) if c.hand is not None and last.hand is not None else 0.
            change = abs(c.centre-last.centre)*.027
            lead = .027+max(change, max(0.,shift-.018)/1.45)
            if c.mark in "=~>" and last.end==c.time and last.string==c.string:
                lead = .022+min(.06,shift/2.9)
            if c.mark=="*" and last.mark!="*":
                lead += .11
            if last.mark=="*" and c.mark!="*":
                lead += .10
            if c.time>last.end:
                lead = min(lead, .018+c.time-last.end)
            lead = min(lead, .56*(c.time-last.time))
        c.start = c.time-lead
        last = c


def plan():
    titles,notes,extra = score()
    finger(notes,extra)
    cue_times(notes)
    return titles,notes,extra


def setup(send, metal, trail=True):
    p = performer(metal)
    send(0, "mount", p["effusivity"])
    send(0, "hand", 1.35)
    # The hair coordinate increases from tip to frog. The player holds
    # its high end. Positive draw carries the stick towards the A string.
    send(0, "grip", 0, *p["grip"])
    send(0, "digit", p["pluck"], *p["finger"])
    send(0, "travel", *p["travel"])
    send(0, "twist", 1)
    send(0, "cycles")
    send(0, "rest", 4*RATE, .22, 38400, 2800)
    if trail:
        send(0, "trail", .32, 3840)


def draw(c, u):
    # Nominal hand speed in m/s, wrist reach, relative bearing, contact
    # distance. Follow a shorter string towards the bridge. The moving
    # arm, fingers and hair can deliver less than the player asks for.
    fret = max(n for i,n in c.stops)
    length = 2**(-fret/12.)
    w = c.weight
    speed = .104+.024*w
    if c.mark=="<":
        speed *= np.interp(u, [0.,.16,.66,.85,1.], [.58,.69,1.19,1.15,.85])
    elif c.mark==">":
        speed *= np.interp(u, [0.,.44,.82,1.], [1.09,.91,.64,.31])
    elif c.mark=="!":
        speed *= np.interp(u,[0.,.18,.48,1.],[1.29,1.2,.91,.77])
    elif c.mark=="t":
        speed *= 1.24
    elif c.mark=="*":
        speed = .155+.035*w
    else:
        speed *= np.interp(u,[0.,.34,.74,1.],[.96,1.06,1.,.89])
    if len(c.stops)>1:
        speed *= 1.25
    # A solo line has to carry as the vibrating length gets shorter.
    speed *= 1.+.55*(1.-length)
    rolling = (.38+.062*w)*(.72+.28*math.sin(math.pi*u))
    if c.mark in "^t":
        rolling *= .34
    if c.end-c.time>1.7:
        rolling *= 1.+.13*math.sin(8.*u)
    pressure = (.80+.22*(1.-length)+.018*(w-5))
    if c.mark=="=":
        pressure *= .93
    if c.mark=="t":
        pressure *= .95
    if c.mark=="*":
        pressure = .54+.093*w
    distance = (.101-.0016*(w-4))*length**.55
    if c.phrase <= 3 and c.pitches[0] >= 55:
        # The response to the open A starts under its decay.
        speed *= .69 if c.phrase == 1 else .62 if c.phrase == 2 else .87
        rolling *= 1.16
        pressure *= .89
        distance *= 1.04
    return min(.58,speed), min(1.,rolling), pressure, max(.021,distance)


def commands(notes, extra, begin=ORIGIN, end=END, *, metal=None, rehearse=True, trail=True, detail=()):
    events = []
    def emit(frame, action, *args):
        events.append((frame,action,*args))

    def at(t):
        return max(0,round((t-begin)*RATE))

    setup(emit,metal,trail)
    for start,stop in detail:
        if begin <= start < stop <= end:
            emit(at(start), "scope", 1)
            emit(at(stop), "scope", 0)
    active = [n for n in notes if begin <= n.time < end]
    if not active:
        raise ValueError("No gestures in selected window")
    last = None
    for k,c in enumerate(active):
        nxt = active[k+1] if k+1 < len(active) else None
        from_rest = last is None or last.end < c.time
        to_rest = nxt is None or nxt.time > c.end
        first = at(c.start)
        if last is None:
            other = ()
        else:
            other = last.string if not from_rest else ()
        for i in other:
            if i not in c.string:
                emit(first, "lift", i)
        if from_rest and c.hand is not None:
            silence = begin if last is None else last.end+.010
            emit(min(first,at(max(silence,c.start-.71))), "approach", c.hand)
        connected = bool(other) and c.mark in "=~>" and last.mark != "*"
        continuing = bool(other) and c.mark==last.mark and c.mark=="t"
        slide = c.mark=="~" and connected and other==c.string
        kind = {"^":3,"t":5,"*":7}.get(c.mark,1)
        emit(first, "attack", kind)
        if kind==5:
            emit(first, "rate", 7.15+.53*c.weight+.36*math.sin(c.time*1.77))
        for i,fret in c.stops:
            emit(first, "lean", i, 1.)
        for i,fret in c.stops:
            if not (continuing and last.stops==c.stops):
                emit(first,"stop",i,fret,int(slide),int(connected or continuing))
        # During a ringing open note the unoccupied hand can make the
        # full shift to the run that follows it.
        if c.hand is None and nxt and nxt.hand is not None:
            emit(first, "approach", nxt.hand)
        finish = min(at(end), at(c.end-.017) if to_rest else at(nxt.start))
        if to_rest and nxt:
            finish = min(finish,at(nxt.start)-1)
        if finish<=first:
            raise ValueError(f"Compressed stroke at {c.time}")
        if rehearse and kind!=7 and not (continuing and c.stops==last.stops):
            budget = min(finish-first, round((.32+.10*(c.centre<1.5))*RATE))
            emit(first,"trial",budget,*(x for pair in c.stops for x in pair))
        for frame in range(first,finish,1440):
            u = (frame-first)/(finish-first)
            emit(frame,"draw",*draw(c,u))
        if to_rest:
            for i in c.string:
                emit(finish,"lift",i)
        last = c
    for p in extra:
        if begin <= p.time < end:
            emit(at(p.time-.019),"brush",OPEN.index(p.pitches[0]),.29+.052*p.weight,.002+.00038*p.weight)
    emit(at(end),"end")
    return sorted(events,key=lambda x:x[0])


def write(file, events):
    for row in events:
        print(*row,file=file)
