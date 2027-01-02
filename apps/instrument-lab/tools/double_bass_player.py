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
            spare = sec.startswith(("s", "p"))
            t = float(sec[1:] if spare else sec)
            if not (ORIGIN <= t < END):
                raise ValueError(sec)
            if not spare and notes and not notes[-1].end:
                if t <= notes[-1].time:
                    raise ValueError(f"Check order at {sec}")
                notes[-1].end = t
            if token == ".":
                continue
            tone = r"\d+(?:\.\d{1,2})?"
            m = re.fullmatch(rf"({tone}(?:/{tone}){{0,2}})([:=~<>!t^*])([1-9])", token)
            if not m:
                raise ValueError(token)
            pitches = tuple(float(n) if "." in n else int(n) for n in m[1].split("/"))
            cue = Cue(phrase, t, pitches, m[2], int(m[3]))
            if spare:
                slap = sec.startswith("s")
                if (cue.mark != ("!" if slap else "*") or not slap and len(pitches) != 1
                        or len(set(pitches))!=len(pitches) or not set(pitches)<=set(OPEN)):
                    raise ValueError("Expected free fingers on open courses")
                extra.append(cue)
            else:
                if len(pitches)>2:
                    raise ValueError("At most two simultaneous bearings")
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
            choices.add((lo+hi)/2)
            # Neighbouring stops can have very different preferred
            # midpoints but a common hand position. Include shared
            # positions every 15 mm in the overlap of reachable bands.
            for i in range(math.ceil(lo/.015), math.floor(hi/.015)+1):
                choices.add(.015*i)
    return sorted(choices)


def fingerings(cue, blocked):
    for first in range(5-len(cue.pitches)):
        for pitches in permutations(cue.pitches):
            stops = tuple((i,n-OPEN[i]) for i,n in enumerate(pitches,first))
            if any(i in blocked or not 0 <= n <= LIMIT for i,n in stops):
                continue
            # Keep the first four answers on E, so the open A can
            # sound through the change (performance map P01–03).
            if (cue.phrase <= 3 or 51.13 < cue.time < 60.45) and pitches[0] >= 55 and first != 2:
                continue
            if 45.22 <= cue.time < 47.59 and first != (3 if pitches[0] == 69 else 2):
                continue
            if 230.68 <= cue.time < 263.2 and 47 in pitches and stops[pitches.index(47)][0]!=2:
                continue
            # A continuous ascent. Take the B-flat far enough back
            # in the palm to carry its finger up past the octave.
            if 452.2 <= cue.time < 454.38 and first != 3:
                continue
            for hand in homes(stops):
                if cue.time==452.2 and abs(hand-.45)>.001:
                    continue
                yield stops, hand


def finger(notes, extra):
    """Least-travel path subject to pad spread, open pedals and crossings."""
    prior = [(0., (), None)]
    links = []
    last = None
    for c in notes:
        blocked = {OPEN.index(x) for p in extra if c.time-.07 <= p.time < c.end+.02 for x in p.pitches}
        row, parents = [], []
        for stops, hand in fingerings(c, blocked):
            # Prefer ringing open courses and the thin wire for high notes.
            cost = sum(.033*fret+.0019*fret**2 if fret else -1.45 for _,fret in stops)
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
                leave = 5. if c.mark=="~" else .65 if connected else .46
                # Preserve the bass pedal through an upper reply. Across
                # two strings a large interval can lie under one hand.
                pedal = .85 if anchor is None and hand is not None and not crossing else 0.
                if hand is not None and anchor is not None:
                    # A string between two stopped voices has to be cleared.
                    leave += 1.15 * max(0., crossing-1)
                substitution = .65 if shift > 0. and connected and c.mark!="~" else 0.
                # As the available time shrinks, a wide leap becomes
                # expensive, particularly when the arm must change plane.
                need = max(shift/1.45, crossing*.027)
                hurry = max(0., need-.34*(c.time-last.time))
                return prev+leave*crossing+shift*26.+300*hurry**2+pedal+substitution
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
            if c.phrase!=1:
                # The arm and the palm can prepare concurrently.
                # A carried slide can take part of the incoming note.
                lead = max(.027+.020*abs(c.centre-last.centre), .038+shift/1.45)
                if c.mark in "=~>" and last.string==c.string:
                    lead = .013+max(shift/1.95, .008)
                if c.mark=="!" or c.mark=="^":
                    lead += .014
                if c.mark=="t" and last.mark=="t" and c.stops==last.stops:
                    lead = 0.
            if c.mark=="*" and last.mark!="*":
                lead += .11
            if last.mark=="*" and c.mark!="*":
                lead += .10
            if c.time>last.end:
                lead = min(lead, .018+c.time-last.end)
            lead = min(lead, .56*(c.time-last.time))
            lead = max(.003,lead)
        if c.phrase in (1,2) and max(c.pitches)>45:
            # Bring the upper line in over the fading open A.
            lead += .055 if c.phrase==1 else .036
        c.start = c.time-lead
        last = c


def plan(source=SCORE):
    titles,notes,extra = score(source)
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
    send(0, "follow")
    send(0, "rest", 4*RATE, .22, 38400, 2800)
    if trail:
        send(0, "trail", .74, 18240)


def draw(c, u, second=None):
    # Nominal hand speed in m/s, wrist reach, relative bearing, contact
    # distance. Follow a shorter string towards the bridge. The moving
    # arm, fingers and hair can deliver less than the player asks for.
    fret = max(n for i,n in c.stops)
    length = 2**(-fret/12.)
    w = c.weight
    span = c.end-c.time
    speed = .038+.016*w+.00155*w*w
    if c.mark=="<":
        speed *= np.interp(u, [0.,.16,.66,.85,1.], [.41,.57,1.39,1.45,.52])
    elif c.mark==">":
        speed *= np.interp(u, [0.,.44,.82,1.], [1.16,.94,.52,.18])
    elif c.mark=="!":
        speed *= np.interp(u,[0.,.27,.55,1.],[1.68,1.32,1.07,.64])
    elif c.mark=="t":
        speed *= 1.36
    elif c.mark=="*":
        speed = .155+.035*w
    else:
        speed *= np.interp(u,[0.,.34,.74,1.],[.92,1.13,1.,.83])
    if len(c.stops)>1:
        speed *= 1.25
    # A solo line has to carry as the vibrating length gets shorter.
    speed *= 1.+.55*(1.-length)
    rolling = (.39+.062*w)*(.69+.31*math.sin(math.pi*u))
    if c.mark in "^t":
        rolling *= .34
    if span>1.7:
        rolling *= 1.+.13*math.sin(8.*u)
        # The handle travels about 320 mm from the starting position.
        # Spend that length in the direction of the dynamic mark.
        crest = 1.+.19*math.sin(math.pi*u)
        if c.mark=="<":
            crest = .52+2.34*u**4
        if c.mark==">":
            crest = 1.64-1.21*u
        speed = min(speed,.293/span*crest)
    pressure = .69+.19*(1.-length)+.017*(w-5)
    if c.centre<1.5:
        pressure = .52+.10*(1.-length)
    elif c.stops==((3,0),):
        pressure = .98
    if c.mark=="=":
        pressure *= .93
    if c.mark=="t":
        pressure *= .86
        speed = (.037+.007*w+.0058*w*w)*(.77+.38*u)
    if c.mark=="*":
        pressure = .54+.093*w
    distance = (.102-.0025*(w-3))*length**.61
    if c.phrase<=7 and fret==0:
        # A single rising draw opens each of the first exchanges. Brake
        # before crossing instead of lifting a fully loaded ribbon.
        speed = np.interp(u,[0,.18,.47,.75,.84,.94,1],[.047,.099,.152,.292,.146,.024,.003])
        speed *= {1:1.,2:.69,3:1.19,4:.94,5:1.2,6:1.16,7:1.02}[c.phrase]
        distance = .102
        pressure = (1.10,.71,.53,.52)[3-c.string[0]]
    if c.phrase==1 and not fret:
        # Carry the A right up to the crossing. The string can ring
        # behind the answer when released while still in motion.
        speed=1.07*np.interp(u,[0.,.17,.33,.47,.68,.76,.84,.90,.94,1.],
                            [.012,.036,.075,.117,.22,.251,.251,.243,.225,.177])
        pressure, distance = 1.09, .112
    elif c.phrase==1:
        # One return bow, a soft entry, two small impulses and a lift.
        # Move in as the hand shifts up the neck and out at the release.
        t = c.start if second is None else second
        speed = np.interp(t,[14.20,14.36,14.41,14.56,14.69,14.78,14.90,
                             15.06,15.34,15.46,15.54,15.72,15.87,16.23,
                             16.39,16.49,16.59,16.69,16.74],
                          [.041,.118,.135,.136,.087,.062,.098,.099,.109,
                           .080,.084,.120,.075,.084,.063,.043,.037,.013,.011])
        distance = np.interp(t,[14.22,14.65,14.98,15.4,15.74,16.25,16.5],
                             [.074,.060,.052,.056,.057,.048,.062])
        pressure, rolling = .86, .71
    elif c.phrase==2 and not fret:
        speed=np.interp(u,[0.,.17,.33,.47,.68,.76,.84,.91,.976,1.],
                        [.012,.036,.075,.117,.22,.251,.201,.118,.04,.005])
        speed *= .49
        pressure = 1.11
        distance=.112
    elif c.phrase==2:
        v = (c.start+(c.end-c.start)*u-22.80)/2.54
        speed = np.interp(v,[0,.046,.092,.18,.235,.29,.38,.48,.53,.62,.69,.8,.87,.96,1],
                          [.1,.16,.20,.195,.108,.166,.145,.169,.126,.146,.095,.082,.077,.035,.013])
        speed *= .61
        pressure, distance, rolling = .86, .063, .71
    elif c.phrase in (3,4) and fret:
        speed *= .78
        rolling *= 1.13
        pressure *= 1.03
    elif c.phrase in (5,6,7) and fret:
        speed *= {5:.81,6:.84,7:.74}[c.phrase]
        pressure = .95
        distance = .042
    elif c.phrase==7:
        pressure, distance = .75,.111
    if hammered(c):
        # Lean into the short, heavy interruptions. Recover the
        # weight before the next attack on the open course.
        distance = .107 if not fret else .076
        speed = np.interp(u,[0,.20,.65,.91,1],[.56,.59,.51,.38,.11])
        pressure = np.interp(u,[0,.32,.7,1],[.53,.79,.88,.45])
        if len(c.stops)>1:
            distance, pressure = .108,.57
    if c.phrase==29 and fret:
        # Begin very still. Save more than half of this bow for the
        # last quarter and let the left wrist open with the surge.
        speed = np.interp(u,[0,.21,.62,.74,.87,.93,.95,.975,1],
                          [.041,.043,.048,.063,.127,.262,.435,.38,.009])
        pressure = np.interp(u,[0,.51,.92,1],[.59,.68,.87,.73])
        rolling = np.interp(u,[0,.58,.82,.91,1],[.2,.39,.95,.95,.82])
        distance = .070
    if c.phrase in (30,32) and c.mark=="<":
        # In the shorter answers leave the turn for the growling chord.
        speed = np.interp(u,[0,.24,.52,.73,.90,.97,1],
                          [.052,.060,.114,.251,.395,.41,.22])
        pressure = np.interp(u,[0,.52,.87,1],[.72,.75,.95,.75])
        rolling = np.interp(u,[0,.29,.59,.92,1],[.14,.47,.87,1.,.9])
    if c.phrase==32 and c.time>=449. and fret:
        # Share the upper half between swift changes of left finger.
        speed *= .69
        rolling *= 1.37
        if 452.2<=c.time<454.38:
            # Keep the arm moving across the long upward shift.
            distance *= .78
            pressure *= 1.30
            speed *= 1.26
    if cry(c):
        # Catch the B on the way over. Roll the full arm onto E for
        # the last part of that same draw.
        if len(c.stops)==2:
            distance, speed = .102, .58
            pressure = np.interp(u,[0.,.42,.83,1.],[.61,.83,1.31,.87])
        else:
            distance = np.interp(u,[0,.65,1],[.102,.082,.082])
            speed = np.interp(u,[0,.35,.84,1],[.58,.57,.19,.035])
            pressure = np.interp(u,[0,.45,.92],[.84,.61,.50])
    if c.phrase in (41,42) and c.pitches==(28,):
        # Settle the heavy winding before drawing out the whole arm.
        distance = .118
        speed *= .78
        pressure = .74
    if c.phrase==43:
        # Slide down, then back up under the same finger. Let the last
        # turns drift toward the bridge as the weight comes out of the bow.
        t = c.start+(c.end-c.start)*u
        if c.time<591.:
            speed = np.interp(t,[587.3,587.52,588.23,589.42,590.8,591.54],
                              [.112,.098,.102,.065,.043,.009])
            pressure = np.interp(t,[587.3,588.25,589.42,591.54],[.65,.70,.76,.58])
        elif c.time<594.:
            # A very slow turn can lose the stick even with full
            # contact, especially on the stiffer second instrument.
            speed = 1.55*np.interp(u,[0,.068,.12,.21,.41,.67,.91,1],
                                   [.032,.056,.039,.042,.051,.033,.021,.009])
            pressure = np.interp(u,[0,.14,.47,.98],[.56,.65,.62,.59])
        else:
            speed = np.interp(u,[0,.14,.27,.36,.51,.60,.67,.82,.96,1],
                              [.011,.021,.026,.024,.021,.012,.009,.007,.003,.001])
            pressure = .58-.08*u
        if t>=594.7:
            speed *= 1.45
        distance = np.interp(t,[587.3,588.26,591.5,594.5,594.7,595.18,596.4,597.75,598.54],
                             [.081,.073,.056,.048,.046,.033,.014,.014,.03])
        rolling = .24 if t<588.80 else .037
    if 225.61<=c.time<229.81:
        speed *= .92
        if c.time==228.27:
            speed *= np.interp(u,[0.,.17,.48,.84,1.],[1.4,1.4,1.,.44,.13])
    return min(.58,speed), min(1.,rolling), pressure, max(.014 if c.phrase==43 else .021,distance)


def cry(c):
    return 29<=c.phrase<=32 and c.pitches[0]==28


def hammered(c):
    return (13 <= c.phrase <= 27 and c.mark=="!" and c.end-c.time<=.85
            or c.phrase==24 and c.mark=="^" and c.centre<=1.5)


# Free-hand positions at the interruptions in II and III. Each group
# gives a palm goal and the zero-based fingers used on successive wires.
# Keep the digit on the singing voice free of the slap.
SLAPS = {
    292.64: (.270,(2,3)), 293.10: (.255,(1,3)),
    303.56: (.420,(1,3)), 304.69: (.420,(1,3)),
    371.37: (.765,(1,3)), 371.69: (.765,(1,3)),
    450.91: (.585,(1,)), 454.54: (.780,(1,)),
    458.02: (.705,(1,)), 460.44: (.630,(1,)),
    559.61: (.306,(0,1,2)), 567.56: (.390,(0,1,2)), 574.41: (.318,(0,2)),
}


def free_hand(p, active):
    """Onset, course, free digit and goal distance from the bridge in metres."""
    if p.mark=="!":
        palm,digits = SLAPS[p.time]
        if len(digits)!=len(p.pitches):
            raise ValueError(f"Check striking hand at {p.time}")
    else:
        line = next((n for n in active if n.start<=p.time<n.end),None)
        if line is None:
            line = min(active, key=lambda n:abs(n.time-p.time))
        palm = line.hand if line.hand is not None else .345
        # Reach with the little finger or index, whichever lies clear.
        stop = position(max(n for _,n in line.stops))
        digits = (0 if stop>palm+.0675 else 3,)
    for k,(pitch,d) in enumerate(zip(p.pitches,digits,strict=True)):
        contact = p.time+(.0025*k-.003 if p.mark=="!" else -.019)
        yield contact, OPEN.index(pitch), d, SCALE-palm-HOME[d]


def pass_digits(p, active, begin, end, at, emit, releases):
    # The spare finger and the bow have separate contact sections. Set
    # out early while the strand is clear. The solver limits the slew.
    for contact,i,_,station in free_hand(p,active):
        start = max(begin, contact-.69, releases.get(i,begin))
        for j,n in enumerate(active):
            if i not in n.string or n.start>=contact:
                continue
            free = min(n.end-.017,active[j+1].start) if j+1<len(active) else n.end-.017
            start = max(start,free+.024)
        if start>=contact:
            raise ValueError(f"No free finger at {p.time} on course {OPEN[i]}")
        emit(at(start),"auxiliary",i,station)
        if p.mark=="!":
            speed = 1.05+.366*p.weight
            reach = .006+.00154*p.weight
            gap = .0006+SPEC["clearance_slope"]*(SCALE-station)
            emit(at(contact),"strike",i,speed,reach,gap)
        else:
            emit(at(contact),"brush",i,.375+.059*p.weight,.0023+.00042*p.weight)
        releases[i] = contact+.083
        if releases[i]<end:
            emit(at(releases[i]),"auxiliary",i,0.)


# Short windows in which a visitor can examine the unaveraged mechanical
# samples, including both a solitary pluck and one beneath the bow.
DETAIL = ((13.14,13.55),(14.17,14.54),(92.,92.41),(166.22,166.63),
          (241.66,242.30),(303.30,303.95),(371.22,371.93),(398.51,399.16),
          (468.46,468.96),(475.18,475.74),(500.47,500.99),(559.41,559.97),(560.54,561.04))


def commands(notes, extra, begin=ORIGIN, end=END, *, metal=None, rehearse=True, trail=True, detail=DETAIL):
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
        if c.time==452.2 and last is not None:
            # Just enough space in this breath to start the slide
            # at the heel. Leave the middle of the bow to the cry.
            go = at(c.start-.186)
            emit(go, "retake", .139, c.centre)
            emit(go, "station", .039)
        elif (last is None or c.start-last.end>.48) and c.mark!="*":
            # In a breath take the bow back over the next string.
            # Start near the frog for leverage on the wound courses.
            go = 0 if last is None else at(max(last.end+.065,c.start-.81))
            pickup = {1:.229,2:.202,3:.155,7:.171,18:.129,
                      29:.408,30:.408,32:.408,41:.151}.get(c.phrase,.122)
            emit(go, "retake", pickup, c.centre)
            emit(go, "station", draw(c,0.)[-1])
        if from_rest and c.hand is not None:
            silence = begin if last is None else last.end+.010
            emit(min(first,at(max(silence,c.start-.71))), "approach", c.hand)
        connected = bool(other) and c.mark in "=~>" and last.mark != "*"
        continuing = bool(other) and c.mark==last.mark and c.mark=="t"
        slide = (connected and other==c.string and len(other)==1 and
                 (c.mark=="~" or (c.phrase<=4 and abs(c.pitches[0]-last.pitches[0])<=2)))
        kind = {"^":3,"t":5,"*":7}.get(c.mark,1)
        if hammered(c) or cry(c):
            kind = 2
        if connected and (last.mark in "^t" or hammered(last)):
            kind = 0
        # A prescribed hand position helps two stopped voices stay down
        # together across a string change. Leave the sliding pad free.
        aim = c.hand if c.hand is not None and not slide and c.phrase>1 else -1.
        emit(first,"aim",aim)
        arm = 5.46 if c.phrase==1 else 4.36+.181*c.weight+.22*math.sin(c.time)
        reach = .0049 if max(c.pitches)<62 else .0033
        if c.phrase in (29,30,32) and c.hand is not None:
            # A wide vibrato builds into the accented open chord.
            reach = .00495
            arm = 6.14+.23*math.sin(c.time)
        emit(first,"rock",reach,arm)
        if c.phrase >= 8:
            # Hold space for the slur that follows, including an arrival
            # on a second plane. Give short notes the alternating stroke.
            target = 0.
            for j in range(k,len(active)):
                u = active[j]
                if j != k and (u.mark not in "~=>" or u.time!=active[j-1].end):
                    break
                target += (u.end-u.time)*sum(draw(u,s)[0] for s in (.125,.375,.625,.875))/4.
            room = -1. if 29<=c.phrase<=31 else min(.35,target)
            emit(first,"reserve", .07 if cry(c) else room)
        emit(first, "attack", kind)
        if kind==5:
            emit(first, "rate", 7.15+.53*c.weight+.36*math.sin(c.time*1.77))
        for i,fret in c.stops:
            effort = .79 if i==0 and kind!=7 else 1.
            if i==1 and cry(c):
                effort = 1.3
            if c.phrase==43 and c.time>591.:
                effort = .52
            emit(first, "lean", i, effort)
        for i,fret in c.stops:
            if not (continuing and last.stops==c.stops):
                emit(first,"stop",i,fret,int(slide),int(connected or continuing))
        # During a ringing open note the unoccupied hand can make the
        # full shift to the run that follows it.
        if c.time==559.61:
            emit(at(max(begin,c.start-.81)),"approach",SLAPS[c.time][0])
        if c.time==573.89:
            emit(first,"approach",SLAPS[574.41][0])
        elif c.hand is None and nxt and nxt.hand is not None:
            preparation = first
            if c.time in SLAPS or c.time==293.10:
                preparation = at(c.time+.060)
            emit(preparation,"approach", nxt.hand)
        finish = min(at(end), at(c.end-.017) if to_rest else at(nxt.start))
        if to_rest and nxt:
            finish = min(finish,at(nxt.start)-1)
        if finish<=first:
            raise ValueError(f"Compressed stroke at {c.time}")
        if (rehearse and 7<c.phrase<41 and c.phrase not in (17,22,28)
                and kind not in (2,5,7) and not slide
                and finish-first>=.22*RATE and (not connected or other!=c.string)):
            budget = min(finish-first, round((.21+.095*(c.centre<1.5))*RATE))
            emit(first,"trial",budget,*(x for pair in c.stops for x in pair))
        for frame in range(first,finish,1440):
            u = (frame-first)/(finish-first)
            speed,vibrato,pressure,distance = draw(c,u,begin+frame/RATE)
            if c.phrase>4 and c.phrase!=29 and kind not in (3,5,7) and c.mark!="!" and finish-first>.25*RATE:
                if to_rest or c.string!=nxt.string:
                    speed *= min(1.,.05+(finish-frame)/(.082*RATE))
            emit(frame,"draw",speed,vibrato,pressure,distance)
        if to_rest:
            for i in c.string:
                emit(finish,"lift",i)
        last = c
    releases = {}
    for p in extra:
        if begin <= p.time < end:
            pass_digits(p, active, begin, end, at, emit, releases)
    emit(at(end),"end")
    return sorted(events,key=lambda x:x[0])


def write(file, events):
    for row in events:
        print(*row,file=file)
