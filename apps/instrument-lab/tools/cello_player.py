"""Reaches, bow distribution and two-handed contact for the offline player.

Millisecond score times, SI geometry. Finger numbers 1–4 run from index to
little finger. Zero is an open string. No recording enters the search.
"""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import groupby, product
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.interpolate import PchipInterpolator

import cello_shell as shell


@dataclass(frozen=True)
class Fingering:
    wire: int
    finger: int
    stop: float       # m from nut
    position: float   # palm centre on the same axis


# Author's playing posture. MCP centres are about 20 mm apart. Spread
# increases at the fingertips, especially between digits 1 and 2 in an
# extension. The final reach and reaction are solved from the actual bones.
OFFSETS = np.array([-.045, -.013, .017, .045])
EXTENSION = np.array([.021, .016, .016, .018])
CENTRES = np.arange(10, 81)*.005


@dataclass(frozen=True)
class Reach:
    """Player posture and preparation time for a particular scale length."""
    offsets: np.ndarray
    extension: np.ndarray
    centres: np.ndarray
    fifth: float = .001       # longitudinal spread under one pad, m
    change: float = .16       # time to reuse a finger elsewhere, s
    stagger: bool = False     # lift one pad as the next approaches
    sustain_pair: bool = False  # keep a flat finger across a restrike
    ring: int = 0             # leave a pad down after its note, at most, ms
    max_step: int = 15       # semitones to the furthest usable stop


STANDARD = Reach(OFFSETS, EXTENSION, CENTRES, ring=1500)


def phrases(notes):
    """Indices of all sounding voices at each attack, low to high.

    Include a held voice when a new one comes in above it, including
    each change of the trill over the long B-flat in bar 81.
    """
    held = []
    for a, fresh in groupby(range(len(notes)), lambda i: notes[i][0]):
        held = [j for j in held if notes[j][1] > a] + list(fresh)
        yield a, tuple(sorted(held, key=lambda j: notes[j][3]))


def fingering(notes, strokes, wires, tuning, *, on_string=None, reach=STANDARD):
    """Shortest path through reachable stops. Keep a sounding finger down.

    A bow contacting two strings must bear on neighbours. Two adjacent
    strings can share a flat finger in a fifth. The cost penalises string
    skips, particularly within one bow, and uses the time available to
    prepare a shift. All costs describe the player, never sound levels.
    """
    @lru_cache(None)
    def options(pitches, written):
        pose, cost, fingers, strings, stops = [], [], [], [], []
        for first in range(5-len(pitches)):
            ids = tuple(range(first, first+len(pitches)))
            steps = [note-tuning[i] for i,note in zip(ids,pitches)]
            if min(steps) < 0 or max(steps) > reach.max_step:
                continue
            distance = np.array([wires[i,0]*(1-2**(-step/12))
                                 for i,step in zip(ids,steps)])
            choices = [range(1,5) if s else [0] for s in steps]
            for digits in product(*choices):
                if len(digits)==2 and all(digits):
                    # Adjacent strings at a common stop share one pad.
                    same = steps[0] == steps[1]
                    if same != (digits[0] == digits[1]):
                        continue
                    if not same and (digits[1]-digits[0])*(steps[1]-steps[0]) <= 0:
                        continue
                stretch = np.zeros(len(reach.centres))
                for j, s in zip(digits, distance):
                    if j:
                        error = abs(s-reach.centres-reach.offsets[j-1])/reach.extension[j-1]
                        stretch += np.where(error<=1, error**2, np.inf)
                for k in np.flatnonzero(np.isfinite(stretch)):
                    pose.append(reach.centres[k])
                    # Prefer the nut end. Playing well beyond the heel
                    # needs a change of thumb position.
                    cost.append(.24*stretch[k] + .16*sum(abs(i-j) for i,j in zip(ids,written))
                                + .16*(reach.centres[k]/.24)**3 + .36*(reach.centres[k]>.275))
                    fingers.append(digits)
                    strings.append(ids)
                    stops.append(distance)
        if not pose:
            raise ValueError(f"No finger position for {pitches} with tuning {tuning}")
        return tuple(map(np.asarray, (pose,cost,fingers,strings,stops)))

    changes = set(strokes)
    track = []
    for a, group in phrases(notes):
        row = options(tuple(notes[i][3] for i in group), tuple(notes[i][2] for i in group))
        centre, cost, digits, ids, distance = row
        # A marked string constrains this occurrence only. The same
        # pitches elsewhere still share the unconstrained options.
        if on_string:
            for column, i in enumerate(group):
                if i in on_string:
                    cost = np.where(ids[:, column] == on_string[i], cost, np.inf)
            if not np.isfinite(cost).any():
                raise ValueError(f"Unreachable string choice at {a} ms")
        if not track:
            parent = None
            total = cost.copy()
        else:
            prev, old, (c, _, f, w, d), _ = track[-1]
            elapsed = max(.001, (a-prev)*.001)
            shift = abs(centre[None,:]-c[:,None])
            roll = abs(w.mean(axis=1)[:,None]-ids.mean(axis=1)[None,:])
            # A displacement has setup time even if it is very short.
            # Avoid a hop to an isolated note and straight back in a
            # run. Allow the whole hand to prepare across an open note.
            transit=np.sqrt(10*shift/(np.sqrt(3)*50))
            effort=(transit+.045)/elapsed
            step = (.78+3*effort**2)*(shift>0) + 12*shift + (shift/(.19*elapsed))**2
            step[~f.any(axis=1),:]*=.24
            step += (.28 if a in changes else .68)*roll**2
            step[shift > min(.33,.95*elapsed)] = np.inf
            for ix,i in enumerate(old):
                if i in group:
                    jx = group.index(i)
                    step[(w[:,ix,None]!=ids[None,:,jx]) |
                         (f[:,ix,None]!=digits[None,:,jx]) | (shift>0)] = np.inf
                    continue
                for jx,j in enumerate(group):
                    moving = ((w[:,ix,None]!=ids[None,:,jx]) |
                              (d[:,ix,None]!=distance[None,:,jx]))
                    repeat = (digits[None,:,jx]==f[:,ix,None]) & (f[:,ix,None]!=0) & moving
                    step[repeat] += 1.4 + (.14/elapsed)**2
                    if reach.ring:
                        # One finger on both sides of a leap has to let
                        # the lower string go before the bow gets there.
                        step[repeat & (abs(w[:,ix,None]-ids[None,:,jx])>=2)] += 4.
                    # A common station across a fifth can use one
                    # finger. Do not cross two fingers to get there.
                    separation=digits[None,:,jx]-f[:,ix,None]
                    interval=distance[None,:,jx]-d[:,ix,None]
                    pair=(f[:,ix,None]>0)&(digits[None,:,jx]>0)&(separation!=0)
                    pitch_space=np.sign(separation)*interval
                    spacing=.018*abs(separation)
                    crowd=pair & (pitch_space<spacing)
                    if reach.stagger:
                        # Sequential stops can share a small space in
                        # high position. A held note was excluded above.
                        # Charge the fraction of the gap the two pads
                        # must clear. A few tenths of a mm of overlap
                        # used to cost as much as coincident fingertips,
                        # encouraging a rushed jump by the same finger.
                        step[crowd]+=3.*(1.-pitch_space[crowd]/spacing[crowd])
                    else:
                        step[crowd]=np.inf
                    # Crossing the whole board fans out the proximal
                    # bones even if the pads clear each other.
                    across_board=abs(w[:,ix,None]-ids[None,:,jx])>=2
                    if reach.sustain_pair:
                        # A flat finger can pivot around the side still
                        # in contact. The released side of the fifth no
                        # longer spans the board to the incoming finger.
                        for other,h in enumerate(old):
                            if h in group and h!=i:
                                across_board[f[:,ix]==f[:,other]]=False
                    step[pair & across_board & (pitch_space<.030*abs(separation))]+=3.
                    if elapsed < reach.change:
                        across=(abs(w[:,ix,None]-ids[None,:,jx])<=2)&(abs(interval)<reach.fifth)
                        step[repeat&~across] = np.inf
                    if notes[i][3]==notes[j][3] and notes[i][1]==a:
                        step[moving] += 1.4
            step += total[:,None]
            parent = step.argmin(axis=0)
            total = cost + step.min(axis=0)
            if not np.isfinite(total).any():
                raise ValueError(f"Unreachable change at {a} ms, {old} to {group}")
        track.append((a,group,row,parent))
    choice = total.argmin()
    result = [None]*len(notes)
    for _,group,(centre,_,digits,ids,distance),parent in reversed(track):
        for i, j in enumerate(group):
            stop = Fingering(int(ids[choice,i]), int(digits[choice,i]),
                             float(distance[choice,i]), float(centre[choice]))
            if result[j] is not None and result[j] != stop:
                raise ValueError("A sustained voice moved during a crossing")
            result[j] = stop
        if parent is not None:
            choice = parent[choice]
    return result


# Work in a frame with S down the neck, X across the strings and H out
# of the front of the board. Shell coordinates are (X, -Z, Y) on screen.
NUT, BRIDGE = (a[:,[0,2,1]]*[1,1,-1] for a in shell.setup())
ORIGIN = NUT.mean(axis=0)
AXIS = BRIDGE.mean(axis=0)-ORIGIN
AXIS[0] = 0.
AXIS /= np.linalg.norm(AXIS)
UP = np.array([0., AXIS[2], -AXIS[1]])
BASIS = np.array([[1.,0.,0.],AXIS,UP])
DATA = Path(__file__).resolve().parents[3]/"data"
# Pad-inclusive chain and tendon arms, mm to m. The live reduction
# uses the radiographic lengths in the final three columns.
HAND = np.array(json.loads((DATA/"anatomy/human/press.json").read_text()))
LINKS, THUMB = np.split(HAND[:,:9]*.001,[4])
POSTURE = np.loadtxt(DATA/"instruments/descriptions/players/cello-hand.tsv",usecols=range(1,6))
MCP = POSTURE[:,:3]


def crown(x,y):
    """Same longitudinal scoop and transverse arch as the modelled board."""
    heel = .190398
    slope = .0495/(ORIGIN[1]-heel)
    u = (ORIGIN[1]-y)*np.hypot(1.,slope)/.580
    w = .0155+.016*u
    return (.019-slope*(y-heel)+.0115+.004*u-(.062-np.sqrt(.062**2-x*x))
            -4*u*(1-u)*(.0012-.0003*x/w))


def contact(wires,radii,wire,stop):
    """Open line, then inward travel of the lower surface to the board."""
    p = NUT[wire]+(BRIDGE[wire]-NUT[wire])*(stop/wires[wire,0])
    action = 0.
    for _ in range(5):
        action = (p[2]-crown(p[0],p[1]-(action+radii[wire])*UP[1]))/UP[2]-radii[wire]
    if not 0 < action < .012:
        raise ValueError("The stopped string must clear the board")
    return (p-ORIGIN)@BASIS.T+[0.,0.,radii[wire]], action


def ease(t):
    t=np.clip(t,0.,1.)
    return t**3*(10.+t*(-15.+6.*t))


def opening_leap(notes,j):
    """The four broad bass strokes before the faster arpeggios."""
    _,end,wire,_,bar=notes[j]
    return (1<=bar<=4 and wire==0 and j+1<len(notes)
            and notes[j+1][0]==end and notes[j+1][2]==3)


def glide(points, duration, width):
    """Finite acceleration preparation about each upcoming change."""
    track = np.empty(duration+1)
    for start,value in points:
        track[max(0,start):] = value
    track[:max(0,points[0][0])] = points[0][1]
    for _ in range(3):
        track=uniform_filter1d(track,width,mode="nearest")
    return track


@dataclass
class Press:
    begin: int
    end: int
    indexes: list
    last: int | None  # Last sounding note, or None for a damping touch.
    turn: dict | None = None  # Earliest and latest bearing on each side of a fifth.
    light: int | None = None  # From here on the pad only touches, and rides with the hand.
    drag: int | None = None  # From here on the hand drags the seated pad along the string.

    def carried(self,palm,t):
        """How far the hand has moved the pad along its string by each time t, m."""
        since=min((x for x in (self.light,self.drag) if x is not None),default=None)
        return np.zeros(len(t)) if since is None else palm[np.maximum(t,since)]-palm[since]

    def share(self,j,t):
        if self.turn is None:
            return 1.
        a,b=self.turn[j]
        return ease((t-a+10)/20)*ease((b-t+10)/20)


SLIDE = 2.  # semitones, the player's choice: a wider slide would be heard as a glide from note to note


def shifts(notes,stops,duration,crossings,*,prelude=True):
    """Rest-to-rest shifts including the first and last finger extensions.

    Allow 50 m/s² peak acceleration and 2.2 m/s peak speed on a free
    shift (posture assumptions). A fifth-degree reach has peak slope
    15/8 and peak curvature 10/sqrt(3) on the unit interval.
    """
    incoming={t for t,_,_ in crossings}
    palm=np.full(duration+1,stops[0].position)
    release={}
    drags={}
    previous=0
    for a,g in phrases(notes):
        # While the open string speaks, the hand is free to travel.
        # Do not cut the preceding chord short to reach an open note.
        if not any(stops[i].finger for i in g):
            continue
        target=stops[g[0]].position
        delta=target-palm[-1]
        if delta==0:
            continue
        dt=max(np.sqrt(10*abs(delta)/(np.sqrt(3)*50)),1.875*abs(delta)/2.2)
        # The fingers can extend while the arm travels. Keep the
        # original pad planted until the base joint is 8 mm away.
        # The new one can reach ahead by the same amount. These are
        # changes relative to the prepared posture, checked again by
        # the bone solve, never a translation of the sounding stop.
        steps=int(np.ceil(dt*1000))
        move=delta*ease(np.arange(steps)/steps)
        # Reserve the fingers' spread for the lateral swing on a jump.
        # In the four broad opening leaps separate fingers take the
        # two outer strings. The bass finger can stay planted as the
        # next one reaches ahead, just as on neighbouring strings.
        skip=min(abs(stops[g[0]-1].wire-stops[j].wire) for j in g)
        carry=prelude and g[0]>0 and opening_leap(notes,g[0]-1)
        reach=min(steps//2,np.searchsorted(abs(move),.008)) if skip<=1 or carry else 0
        trail=reach
        # In a slur over a silent string the bow is in the air. The old finger
        # trails the hand, and the new one reaches ahead of it, as far as each
        # extends. The hair lands with the beat, and the finger just before it.
        leap=prelude and skip>1 and a in incoming
        if leap:
            at=palm[-1]+move
            far=lambda j: abs(stops[j].stop-at-OFFSETS[stops[j].finger-1])>EXTENSION[stops[j].finger-1]
            held=[far(j) for j in range(g[0]) if notes[j][1]==a and stops[j].finger]
            wanted=[far(j) for j in g if stops[j].finger]
            trail=min(int(np.r_[np.flatnonzero(x),steps][0]) for x in held) if held else steps
            reach=min(steps-1-int(np.r_[-1,np.flatnonzero(x)][-1]) for x in wanted)
        # On a string that still sounds the old stop holds until the beat.
        sounding={stops[j].wire for j in range(g[0]) if notes[j][1]==a}
        beat=prelude and len(g)==1 and stops[g[0]].wire in sounding
        finish=min(a,a-(38 if leap else 56 if a in incoming else 14 if beat else 38)+reach)
        start=finish-steps
        if start<previous:
            raise ValueError(f"Overlapping shifts to {a} ms")
        # The command ends before the pad leaves the string. In
        # particular a soft pad under a high stop must first unload.
        lift=start+trail-24
        for b in {notes[j][1] for j in range(g[0]) if lift<notes[j][1]<=a}:
            release[b]=lift
        # The finger of a note that still sounds does not let go for a shift.
        # It stays where it is as far as the hand extends. From there the hand
        # drags it along the string until the note is over. For a wide shift it lifts.
        old=[j for j in range(g[0]) if notes[j][1]==a]
        if prelude and skip<=1 and len(old)==len(g)==1 and stops[old[0]].finger:
            j=old[0]
            i=stops[j].finger-1
            far=abs(stops[j].stop-palm[-1]-move-OFFSETS[i])>EXTENSION[i]
            held=int(np.r_[np.flatnonzero(far),steps-1][0])
            free=np.linalg.norm(BRIDGE.mean(axis=0)-ORIGIN)-stops[j].stop
            if abs(12*np.log2(1-(delta-move[held])/free))<SLIDE:
                drags[j]=start+held,release.pop(a,a)
        palm[start:finish]+=move
        palm[finish:]=target
        previous=finish
    if prelude:
        # In the opening arpeggios let the ringing finger extend while
        # the palm moves to the next stop. Check the whole path through
        # unloading. contacts() still reserves time to reuse the digit.
        for (_,b,_,_,bar),s in zip(notes,stops):
            if bar>4:
                break
            if b in release and s.finger:
                i=s.finger-1
                stretch=s.stop-palm[release[b]:b+17]-OFFSETS[i]
                if np.max(abs(stretch))<=EXTENSION[i]:
                    del release[b]
    return palm,release,drags


def contacts(notes,stops,crossings,release,*,strokes=(),reach=STANDARD,prelude=True,drags={}):
    """Prepare before a slurred arrival. Keep a lower stop under a trill."""
    landing = {(time,new) for time,old,new in crossings if not prelude or abs(new-old)==1}
    reversals = set(strokes)
    ending = {(n[1],s.wire):j for j,(n,s) in enumerate(zip(notes,stops))}
    together = Counter(n[0] for n in notes)
    held = [[] for _ in range(4)]
    # A wide pad must not shorten a lower voice on either string.
    # A higher voice is safe: its own finger lies in front.
    @lru_cache(None)
    def free(ix):
        pad=stops[ix]
        t=notes[ix][0]
        lo,hi=-1000,notes[-1][1]+1000
        for s,(a,b,*_) in zip(stops,notes):
            if s.wire==pad.wire and s.stop<pad.stop:
                if b<=t:
                    lo=max(lo,b)
                elif a>=t:
                    hi=min(hi,a)
        return lo,hi
    # Look at the very next demand on this digit, independently of
    # how many other fingers articulate while the note is held.
    adjacent=set()
    following={}
    for j in reversed(range(len(stops))):
        target=stops[j]
        if not target.finger:
            continue
        q=following.get(target.finger)
        if q is not None and notes[q][0]<=notes[j][1]:
            z=stops[q]
            if (abs(z.wire-target.wire)==1 and abs(z.stop-target.stop)<reach.fifth
                    and z.position==target.position):
                adjacent.add(j)
        following[target.finger]=j
    for j, ((a,b,_,pitch,_),target) in enumerate(zip(notes,stops)):
        if not target.finger:
            continue
        row = held[target.finger-1]
        lead = 56 if (a,target.wire) in landing else 38
        old = ending.get((a,target.wire))
        if (old is not None and (reach.stagger or together[a] == 1 or a not in reversals)
                and (notes[old][3] < pitch or not reach.stagger and stops[old].position != target.position)):
            # A higher stop would cut off the lower voice under the
            # moving bow, which draws at speed until just before it turns.
            # Allow just the pad travel to contact (about 14 ms to the
            # dominant return), including from an open string. After a
            # shift the pad lands as the hand arrives. The fingers of a
            # new chord come down together.
            lead = 14
        start = max(0,a-lead)
        end = min(b-8,release.get(b,b))
        if row:
            previous=row[-1]
            k = previous.last
            old = stops[k]
            pair={stops[ix].wire for ix in previous.indexes}
            new_pair=len(pair)==1 and abs(old.wire-target.wire)==1
            # A repeated upper voice over the same held note needs
            # neither a third bearing nor another seat force.
            repeat_pair=(reach.sustain_pair and len(pair)==2
                         and any(stops[ix]==target for ix in previous.indexes))
            if (abs(old.stop-target.stop)<reach.fifth and (new_pair or repeat_pair)
                    and old.position==target.position and notes[k][1]>=a):
                if reach.sustain_pair:
                    turns={ix:free(ix) for ix in [*previous.indexes,j]}
                    begin=notes[previous.indexes[0]][0]
                    finish=max(notes[k][1],b)
                    if any(lo>begin or hi<finish for lo,hi in turns.values()):
                        if notes[k][1]==a:
                            # Re-seat across the string change instead of
                            # holding a fifth into a lower note.
                            new_pair=repeat_pair=False
                        else:
                            previous.turn=turns
                if new_pair or repeat_pair:
                    if new_pair:
                        if reach.sustain_pair and previous.turn is None:
                            # A folded finger must clear the previous
                            # open string on the second side as well.
                            previous.begin=max(previous.begin,free(j)[0]-14)
                        previous.indexes.append(j)
                    previous.end=max(previous.end,end)
                    if b>=notes[k][1]:
                        previous.last=j
                    continue
            if notes[k][1]>a:
                raise ValueError(f"Simultaneous demands on finger {target.finger}: {k} and {j}")
            # Reaching a neighbouring string for a fifth widens the
            # pad. Re-seat it if a lower note needs that neighbour
            # between two uses of the same finger (e.g. bar 74).
            if (old.wire==target.wire and old.stop==target.stop and
                len(previous.indexes)==1 and j not in adjacent and a-notes[k][1]<350 and
                all((z.wire!=old.wire or z.stop>old.stop)
                    and z.position==old.position for z in stops[k+1:j])
                and target.position==old.position):
                previous.end=end
                previous.last=j
                continue
            # During a trill the pad lifts and falls over the same
            # station. Allow for unloading and approach, but reserve
            # lateral travel only if the finger actually has to move.
            # Otherwise coordinate() would lift the bow mid-slur.
            stationary = old==target and len(previous.indexes)==1 and j not in adjacent
            clearance = 24+4 if stationary else 50
            if reach.stagger and not stationary:
                # Reuse the same finger after a short bass. Allow 24 ms
                # to unload and 4 ms to settle before the next press.
                # A small roll to an adjacent string needs less time
                # in the air than a change of both pitch and string.
                shift=np.hypot(target.stop-old.stop,.007*(target.wire-old.wire))
                clearance=28+int(np.ceil(min(22.,1000*shift)))
                approach=34 if (a,target.wire) in landing else 17
                start=max(start,min(a-approach,notes[k][0]+45+clearance))
            previous.end=min(previous.end,start-clearance)
        row.append(Press(start,end,[j],j))
    for event in (e for row in held for e in row if e.last in drags):
        since,lift=drags[event.last]
        if len(event.indexes)>1 or event.turn is not None:
            event.end=min(event.end,lift)
        elif since<event.end:
            event.drag=since
    return held


class Overstretch(ValueError):
    """The pressed fingers have no common palm position at this time, ms."""
    def __init__(self,time):
        super().__init__(f"No common lateral reach at {time} ms")
        self.time=time


def resonance(notes,stops,presses,palm,*,reach=STANDARD,yields=()):
    """Leave each finger down while nothing else needs it.

    A string keeps most of its motion when the bow moves on, and loses it
    as soon as the pad comes up. So a pad stays until its finger is wanted,
    a lower note is due on its string, the hand moves beyond its extension,
    another pad has to pass it, or the harmony of the bar is over. It also
    comes up before any time in `yields`, where the hand could not span.
    A finger across two strings pivots on the one that nobody needs.
    """
    if not reach.ring:
        return
    for i,row in enumerate(presses):
        for q,event in enumerate(row):
            if event.last is None:
                continue
            pads={stops[j] for j in {*event.indexes,event.last}}
            finish=max(notes[j][1] for j in {*event.indexes,event.last})
            if event.end<finish-9:
                continue
            bar=notes[event.last][4]
            limit=min(finish+reach.ring,
                      next((a-8 for a,_,_,_,b in notes[event.last+1:] if b>bar),finish))
            limit=min([limit,*(t-70 for t in yields if t>=finish)])
            if q+1<len(row):
                limit=min(limit,row[q+1].begin-50)
            wanted={j:next((a-8 for (a,*_),z in zip(notes[event.last+1:],stops[event.last+1:])
                            if z.wire==stops[j].wire and z.stop<stops[j].stop),len(palm))
                    for j in event.indexes}
            limit=min(limit,max(wanted.values()))
            for pad in pads:
                at=pad.stop+event.carried(palm,np.array([finish]))
                stretch=abs(at-palm[finish:max(finish,limit)]-reach.offsets[i])
                far=np.flatnonzero(stretch>reach.extension[i]+1e-9)
                if len(far):
                    limit=min(limit,finish+int(far[0])-24)
                for k,others in enumerate(presses):
                    for z in others:
                        if k==i or z.last is None or z.begin<=event.begin or z.begin-50>=limit:
                            continue
                        if any((stops[j].stop-pad.stop)*np.sign(k-i)<.011 for j in z.indexes):
                            limit=min(limit,z.begin-50)
            if limit>=finish+40:
                event.end=limit
                if event.turn is None and min(wanted.values())<limit:
                    event.turn={j:(-9999,t if t<limit else 1<<30) for j,t in wanted.items()}


RIDE = 85  # ms of light touch as a finger leaves a string, as in the opening leaps


def guide(notes,stops,presses,palm,*,yields=()):
    """Leave a moving string through a light touch.

    Lifting straight off the board lets the open string ring out. The
    pressure goes first. The pad keeps its place in the hand, so on a
    shift it rides along the string as a guide until its finger is wanted,
    the string is played again or another pad has to come by.
    """
    for i,row in enumerate(presses):
        for q,event in enumerate(row):
            if (event.last is None or event.turn is not None
                    or notes[event.last][1]<event.end or opening_leap(notes,event.last)):
                continue
            off=event.end
            limit=min(off+RIDE,len(palm))
            if q+1<len(row):
                limit=min(limit,row[q+1].begin-50)
            limit=min([limit,*(t-70 for t in yields if t>=off-70)])
            wanted={j:next((a-8 for (a,*_),z in zip(notes,stops)
                            if a>=off-30 and z.wire==stops[j].wire),len(palm))
                    for j in event.indexes}
            for k,others in enumerate(presses):
                for z in others:
                    t=np.arange(max(off,z.begin-4),min(limit,z.end,len(palm)-24)+24)
                    if k==i or not len(t):
                        continue
                    # Fingers keep their order. One pad rides with the
                    # hand, the other may still be planted or landing.
                    mine=stops[event.last].stop+palm[t]-palm[off if event.drag is None else event.drag]
                    other=stops[z.indexes[0]].stop+z.carried(palm,t)
                    gap=(other-mine)*np.sign(k-i)
                    crowded=np.flatnonzero(gap<min(.011,gap[0] if z.begin<=off else .011))
                    if len(crowded):
                        limit=min(limit,z.begin-50 if z.begin>off else int(t[crowded[0]])-24)
                    elif z.begin>off:
                        # The next stop takes the string over as it lands.
                        for j in event.indexes:
                            if any(stops[x].wire==stops[j].wire for x in z.indexes):
                                wanted[j]=min(wanted[j],z.begin)
            limit=min(limit,max(wanted.values()))
            # Less than this would not take the pressure off.
            if limit>=off+20:
                event.light,event.end=off,limit
                if min(wanted.values())<limit:
                    event.turn={j:(-9999,t if t<limit else 1<<30) for j,t in wanted.items()}


def seat_force(tension, action, stop, length):
    return tension*action*(1./np.hypot(stop,action)+1./np.hypot(length-stop,action))


@dataclass
class Left:
    knuckles: np.ndarray
    aim: np.ndarray
    rows: np.ndarray
    assigned: np.ndarray
    points: np.ndarray
    presses: list
    damping: list
    crossings: list


MUTE = 200  # ms that a finger rests on an open string to quiet it


def damp_strings(notes,stops,presses,wrist,tuning,*,reach=STANDARD,touches=(),prelude=True):
    """Rest free fingertips on ringing strings, without bowing new notes."""
    damping=[]

    def touch(begin,end,wire,digit):
        if not (0 <= begin < end <= len(wrist) and 0 <= wire < 4 and 1 <= digit <= 4):
            raise ValueError("Damping touch outside the score or hand")
        row=presses[digit-1]
        for e in row:
            # A finger that only lets its string ring on makes room.
            if e.last is None:
                continue
            stay=max(notes[j][1] for j in e.indexes) if e.light is None else e.light
            if stay+125<=begin or e.drag is not None and stay<begin:
                e.end=min(e.end,begin-125)
                if e.end==e.light:
                    e.light=None
                if e.drag is not None and e.drag>=e.end:
                    e.drag=None
        # Leave room for the approach and release of both gestures.
        if any(e.end+125>begin and e.begin-125<end for e in row):
            raise ValueError(f"Finger {digit} is busy at {begin} ms")
        if any(k==wire and b>begin and a<end for a,b,k,_,_ in notes):
            raise ValueError(f"Cannot damp a bowed string at {begin} ms")
        position=wrist[begin]
        if np.any(wrist[begin:end]!=position):
            raise ValueError(f"Cannot hold a damping touch across a shift at {begin} ms")
        # The spare finger falls at its natural extension. Its placement
        # follows the sounding stops in the geometry table only.
        row.append(Press(begin,end,[len(stops)+len(damping)],None))
        row.sort(key=lambda e:e.begin)
        damping.append(Fingering(wire,digit,position+reach.offsets[digit-1],position))

    for gesture in touches:
        touch(*gesture)
    if not prelude:
        return damping

    for j,(a,b,_,pitch,bar) in enumerate(notes):
        if bar==49 and pitch==37 and j+1<len(notes):
            # Hold C sharp through the rest. Lift the damping fingers
            # first, then leave the hand time to shift to the pickup.
            lift=notes[j+1][0]-380
            if lift<=b:
                continue
            finger=stops[j].finger
            bass=next(e for e in presses[finger-1] if j in e.indexes)
            bass.end=lift
            for wire in (1,2,3):
                touch(a+210,lift-190,wire,wire+1)
        if bar==61 and pitch==52 and tuning is not None and tuning[3]==pitch:
            # The open E can sing sympathetically even when the approach
            # is played on D. The trill occupies fingers three and four.
            end=max(t for _,t,_,_,m in notes if m==bar)
            touch(a+75,end-140,3,2)
    # An open string would hum on for seconds under the notes that
    # follow. As soon as the bow has left it, a free finger comes down on it
    # lightly, with the hand at rest and the fingers in their order.
    for j,(_,b,wire,_,_) in enumerate(notes):
        if stops[j].finger:
            continue
        again=next((n[0] for n in notes[j+1:] if n[2]==wire),len(wrist))
        for begin in range(b+25,min(again-MUTE-50,b+800),5):
            end=begin+MUTE
            if end+48>=len(wrist) or np.any(wrist[begin:end]!=wrist[begin]):
                continue
            held=[(i,stops[e.indexes[0]].stop+e.carried(wrist,np.array([begin]))[0]) for i,row in enumerate(presses)
                  for e in row if e.last is not None and e.begin-24<end and e.end+24>begin]
            free=next((i for i in (1,2,0,3)
                       if not any(e.end+125>begin and e.begin-125<end for e in presses[i])
                       and not any((wrist[begin]+reach.offsets[i]-at)*np.sign(i-k)<.011 for k,at in held if k!=i)),None)
            if free is not None:
                touch(begin,end,wire,free+1)
                break
    if tuning is not None and tuning[3]==52:
        # On the alloy instrument D's fourth partial carries across
        # the next bass voice. Catch the vibrating D lightly after a G on
        # that string too. Keep the real pad in the solve and let it go
        # before the next crossing or shift.
        for j,(_,b,wire,pitch,bar) in enumerate(notes):
            if wire!=2 or pitch!=55 or bar in (49,61,81,90,91):
                continue
            begin,end=b+25,b+225
            if end+48>=len(wrist) or np.any(wrist[begin:end]!=wrist[begin]):
                continue
            if any(k==wire and a<end+48 for a,_,k,_,_ in notes[j+1:]):
                continue
            held=[(i,stops[e.indexes[0]]) for i,row in enumerate(presses)
                  for e in row if e.begin-24<end and e.end+24>begin and e.last is not None]
            if any(pad.wire==wire for _,pad in held):
                continue
            # Prefer a free inner digit. Neither cross another finger
            # nor crowd the pad that's holding the new note.
            for i in (1,2,0,3):
                if any(e.end+125>begin and e.begin-125<end for e in presses[i]):
                    continue
                pos=wrist[begin]+reach.offsets[i]
                if any((pos-pad.stop)*np.sign(i-k)<.011 for k,pad in held):
                    continue
                touch(begin,end,wire,i+1)
                break
    return damping


def lateral_position(knuckles,aim,rows,assigned,desired):
    """Find the palm corridor owned jointly by all pressed fingers.

    The knuckle arch rides sideways. The hand has to reach past a
    nearer string without straightening a distal joint to its limit.
    The splay angles include the fan of the metacarpals.
    """
    x=aim[:,:,0]-knuckles[:,:,0]
    along=abs(aim[:,:,1]-knuckles[:,:,1])
    down=knuckles[:,:,2]-aim[:,:,2]+rows[:,:,3]+.001
    reach=LINKS[:,:3].sum(axis=1)-.003
    side=np.sqrt(np.maximum(0.,reach**2-down**2-along**2))
    clearance=np.maximum(.022,along/np.tan(np.deg2rad([47,33,33,47])))
    low=np.where(assigned>=0,x+clearance,-.04).max(axis=1)
    high=np.where(assigned>=0,x+side,.04).min(axis=1)
    # Propagate speed constraints in both directions. A future stretch
    # can require the elbow to start moving during an earlier note.
    def floor(bound):
        lead=.00045*np.arange(len(bound))
        return np.maximum(np.maximum.accumulate(bound+lead)-lead,
                          np.maximum.accumulate((bound-lead)[::-1])[::-1]+lead)
    low,high=floor(low),-floor(-high)
    if (low>high).any():
        raise Overstretch(int(np.argmax(low-high)))
    path=np.clip(desired,low,high)
    for _ in range(3):
        path=np.clip(uniform_filter1d(path,17,mode="nearest"),low,high)
    return path


def fan(knuckles,aim,mobility):
    """Carry idle fingers beside their neighbours during extensions.

    The fingertips of two relaxed fingers can be farther apart than
    the joints, or come together a little. Bound the inward difference
    in their angles about the knuckles. Rotate airborne fingers only,
    keeping each chord length (and thus the grasp) invariant.
    """
    chord=aim[:,:,:2]-knuckles[:,:,:2]
    span=np.linalg.norm(chord,axis=2)
    direction=np.arctan2(chord[:,:,1],-chord[:,:,0])
    free=mobility>0.
    # Leave about 19 mm between centres 60 mm from knuckles on
    # 21–22 mm centres. Yield towards the more mobile neighbour,
    # so a finger about to land is already most of the way there.
    for _ in range(4):
        for i in (1,0,2):
            k=i+1
            total=mobility[:,i]+mobility[:,k]
            adjust=np.maximum(0.,direction[:,i]-direction[:,k]-.03)
            adjust/=np.maximum(1.e-12,total)
            direction[:,i]-=adjust*mobility[:,i]
            direction[:,k]+=adjust*mobility[:,k]
    aim[:,:,0]=np.where(free,knuckles[:,:,0]-span*np.cos(direction),aim[:,:,0])
    aim[:,:,1]=np.where(free,knuckles[:,:,1]+span*np.sin(direction),aim[:,:,1])


def prepare(*args,**options):
    """Place the hand. Where resting fingers overstretch it, let them go."""
    yields=[]
    while True:
        try:
            return place(*args,**options,yields=yields)
        except Overstretch as strain:
            if any(abs(strain.time-t)<30 for t in yields):
                raise
            yields.append(strain.time)


def landings(notes,stops,presses,length,tuning,heard):
    """The stops where a player who has heard the notes puts the fingers.

    `heard` gives, by string and semitones over the open one, the cents by
    which a note bowed at its measured place sounds beside its pitch. The bow
    and the body pull it there, not the hand, so the finger goes as far to the
    other side. All the notes of one press share its place.
    """
    landed=list(stops)
    for event in (e for row in presses for e in row if e.last is not None):
        cents=np.mean([heard.get((stops[j].wire,round(notes[j][3]-tuning[stops[j].wire])),0.)
                       for j in event.indexes])
        first=stops[event.indexes[0]]
        move=(length[first.wire]-first.stop)*(1.-2.**(cents/1200.))
        for j in event.indexes:
            landed[j]=replace(stops[j],stop=stops[j].stop+move)
    return landed


def leaning(notes,stops,landed,duration):
    """How far the palm goes along with fingers that land beside their stops.

    A hand moves as one. In each position it takes the middle of what its
    fingers ask for, and they stretch only for the rest.
    """
    steps=[]
    for _,run in groupby(range(len(notes)),key=lambda j:stops[j].position):
        run=[j for j in run if stops[j].finger]
        if run:
            moves=[landed[j].stop-stops[j].stop for j in run]
            steps.append((notes[run[0]][0]-42,(min(moves)+max(moves))/2))
    return glide(steps,duration,72) if steps else np.zeros(duration+1)


def place(notes,stops,duration,wires,radii,crossings,*,tuning=None,strokes=(),
          reach=STANDARD,placement=contact,final_bar=91,prelude=True,touches=(),yields=(),heard=None,
          closing=None,sustain=False):
    """A player positions the whole hand before recruiting each digit."""
    count=duration+1
    wrist,release,drags=shifts(notes,stops,duration,crossings,prelude=prelude)
    presses=contacts(notes,stops,crossings,release,strokes=strokes,reach=reach,prelude=prelude,drags=drags)
    if prelude or sustain:
        resonance(notes,stops,presses,wrist,reach=reach,yields=yields)
    if prelude:
        guide(notes,stops,presses,wrist,yields=yields)
    damping=damp_strings(notes,stops,presses,wrist,tuning,reach=reach,touches=touches,
                         prelude=prelude)
    landed=landings(notes,stops,presses,wires[:,0],tuning,heard) if heard else stops
    if heard:
        wrist=wrist+leaning(notes,stops,landed,duration)
    targets=[*landed,*damping]
    points = np.zeros((len(targets),4))
    for j,s in enumerate(targets):
        if s.finger:
            points[j,:3],points[j,3]=placement(wires,radii,s.wire,s.stop)
    groups=list(phrases(notes))
    across = glide([(a-42,float(points[list(g),0].mean())) for a,g in groups],duration,72)
    knuckles=np.tile(MCP,(count,1,1))
    knuckles[:,:,1]+=wrist[:,None]
    aim=np.empty_like(knuckles)
    # Shape the free fingers relative to the moving palm. Otherwise
    # the airborne pinky is left a whole hand span behind on a shift.
    aim[:,:,0]=0.
    aim[:,:,1]=reach.offsets
    aim[:,:,2]=.00055
    assigned=np.full((count,4),-1,dtype=np.int32)
    # Columns read by the Rust digit solver, in SI units. Keep the
    # free pads clear of the whole set of vibrating strings.
    rows=np.zeros((count,4,8))
    rows[:,:,2]=.0032
    rows[:,:,5:7]=1.
    for i,sequence in enumerate(presses):
        # Finish the final roll with the left hand still down. Opening a
        # vibrating string at bow lift would sound the open pitch. Keep
        # the low fifth only when the upper pair needs no shift or reuse.
        if sequence and sequence[-1].last is not None and notes[sequence[-1].last][4]==final_bar:
            tail=sequence[-1]
            held={stops[j].wire for j in tail.indexes}
            if all(s.position==stops[tail.last].position and s.wire not in held
                   for s in stops[tail.last+1:]):
                # The pads under the last pair press until the hand lets go,
                # `closing` ms after the bow, and then only touch while the
                # strings fall silent. A low fifth that the bow has left
                # before goes quiet under the light touch it already has.
                if closing is not None and notes[tail.last][1]==notes[-1][1]:
                    tail.light=min(count-1,notes[-1][1]+closing)
                tail.end=count
        last=0
        for q,event in enumerate(sequence):
            j=event.indexes[0]
            if prelude and event.last is not None and opening_leap(notes,event.last):
                # Let the bass go under the first part of the reply if
                # the two pads share a position. Leave the same travel
                # clearance as contacts() before this digit is used again.
                k=event.last
                if stops[k].position==stops[k+1].position and stops[k].finger!=stops[k+1].finger:
                    limit=sequence[q+1].begin-50 if q+1<len(sequence) else count
                    event.end=max(event.end,min(notes[k][1]+58,limit))
            pad=points[event.indexes,:3].mean(axis=0)
            s=targets[j]
            length=wires[s.wire,0]
            action=points[j,3]
            load=sum(seat_force(wires[targets[k].wire,1],points[k,3],targets[k].stop,
                                wires[targets[k].wire,0]) for k in event.indexes)
            tension=load/seat_force(1.,action,s.stop,length)
            begin,end=event.begin,event.end
            if end<=begin:
                raise ValueError(f"Finger {i+1} cannot clear the preceding stop at note {j}")
            arrive=max(0,begin-4)
            next_time=sequence[q+1].begin if q+1<len(sequence) else count+4
            leave=min(count,end+24,next_time-4)
            station=s.stop
            if event.turn is not None or event.light is not None or event.drag is not None:
                t=np.arange(arrive,leave)
                share=np.array([event.share(k,t)*np.ones(len(t)) for k in event.indexes])
                at=points[event.indexes][:,None]
                station=np.full(len(t),s.stop)
                if event.light is not None or event.drag is not None:
                    # The string runs on under a pad that moves with the palm.
                    station+=event.carried(wrist,t)
                    far=[np.r_[placement(wires,radii,targets[k].wire,
                                         targets[k].stop+station[-1]-s.stop)] for k in event.indexes]
                    moved=(station-s.stop)/(station[-1]-s.stop or 1.)
                    at=at+moved[:,None]*(np.array(far)-points[event.indexes])[:,None]
                weight=share/share.sum(axis=0)
                pad=(weight[:,:,None]*at[:,:,:3]).sum(axis=0)
                action=np.broadcast_to(at[0,:,3],len(t))
                load=sum(part*seat_force(wires[targets[k].wire,1],here[:,3],
                                         targets[k].stop+station-s.stop,wires[targets[k].wire,0])
                         for k,part,here in zip(event.indexes,share,at))
                tension=load/seat_force(1.,action,station,length)
                load=load[begin-arrive:end-arrive]
            # A lifted finger approaches the new station from its
            # former stop or, over a longer rest, from a curved hover.
            start=max(last,arrive-95)
            initial=(pad if pad.ndim==1 else pad[0])-[across[arrive],wrist[arrive],0.]
            if arrive>start:
                t=ease(np.arange(arrive-start)/(arrive-start))[:,None]
                aim[start:arrive,i]+=(initial-aim[start:arrive,i])*t
            aim[arrive:leave,i]=pad
            aim[arrive:leave,i,0]-=across[arrive:leave]
            aim[arrive:leave,i,1]-=wrist[arrive:leave]
            off=min(count,leave+105)
            t=ease(np.arange(off-leave)/105.)[:,None]
            final=aim[leave-1,i]
            aim[leave:off,i]=final+(aim[leave:off,i]-final)*t
            last=leave
            assigned[arrive:leave,i]=j
            for column,value in enumerate((action,tension,station,length-station),3):
                rows[arrive:leave,i,column]=value
            command=rows[begin:end,i,7]
            if event.last is None:
                # A light touch takes only part of the string reaction.
                t=np.arange(end-begin)
                command[:]=.36*load*ease(np.minimum(t,t[::-1])/77)
            else:
                # Additional squeeze after seating, independent of pitch.
                command[:]=load+1.15
                if prelude and opening_leap(notes,event.last):
                    # Relax to a light touch before shifting. Lifting
                    # straight off the board lets the open C ring out.
                    width=min(85,end-begin)
                    command[-width:]+=(.42*load-command[-1])*ease(2*np.arange(width)/width)
                elif event.light is not None:
                    t=np.arange(event.light-begin,len(command))
                    command[t]+=(.42*load[t]-command[t])*ease(2*(t-t[0])/RIDE)
                elif notes[event.last][1]<end<count:
                    taper=min(130,end-notes[event.last][1])
                    command[-taper:]*=1.-ease(np.arange(taper)/taper)
    aim[:,:,0]+=across[:,None]
    aim[:,:,1]+=wrist[:,None]
    side=lateral_position(knuckles,aim,rows,assigned,across)
    knuckles[:,:,0]+=side[:,None]
    # The free finger is carried by the hand. Blend the correction
    # towards zero before the pad touches a fixed target.
    mobility=np.ones_like(assigned,dtype=float)
    for i in range(4):
        free=(assigned[:,i]<0).astype(float)
        change=side-across
        fixed=np.flatnonzero(free==0)
        if len(fixed):
            frames=np.arange(count)
            distance=np.minimum(abs(frames-np.maximum.accumulate(frames*(1-free))),
                                abs(frames-np.minimum.accumulate(np.where(free,2*count,frames)[::-1])[::-1]))
            mobility[:,i]=ease(distance/65.)
            change=change-np.interp(frames,fixed,change[fixed])*(1-ease(distance/85))
        aim[:,i,0]+=change*free
    fan(knuckles,aim,mobility)
    rows[:,:,0]=np.linalg.norm((knuckles-aim)[:,:,:2],axis=2)
    rows[:,:,1]=knuckles[:,:,2]-aim[:,:,2]
    return Left(knuckles,aim,rows,assigned,points,presses,damping,crossings)


def simulate(solver,folder,name,cards,rows,*,opposition=False,line_impedance=None):
    """One continuous integration, including all flight and lift phases."""
    source=folder/(name+"-input.f64")
    output=folder/(name+"-motion.f64")
    if cards.shape[1] not in (9,11) or rows.shape[1:]!=(len(cards),8):
        raise ValueError("Player columns do not match anatomy")
    header=[rows.shape[:2]]
    flags=["--opposition"] if opposition else []
    width=12
    if line_impedance is not None:
        z=np.asarray(line_impedance)
        if opposition or z.shape!=(4,) or not np.all(np.isfinite(z)&(z>0)):
            raise ValueError("Expected four positive line impedances for stopping fingers")
        flags.append("--return-loss")
        header.append(z)
        width+=len(z)
    with source.open("xb") as stream:
        stream.write(b"FGR2" if cards.shape[1]==11 else b"FGR1")
        for data in (*header, cards, rows):
            np.asarray(data,dtype="<f8").tofile(stream)
    subprocess.run([solver,source,output,*flags],check=True,timeout=240)
    result=np.memmap(output,dtype="<f8",mode="r").reshape(*rows.shape[:2],width)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite joint history")
    return result


def vibrato(notes,stops,left,motion,rolls=None):
    """One longitudinal roll for the whole hand while a voice is seated.

    `rolls` gives each note, by its onset, how far the fingertip moves
    either way (metres, in one or more equal parts of the note) and how
    often (Hz); a note it leaves out stays still. Without it every note of
    300 ms or more rolls alike.
    """
    onset=np.full(len(motion),-1,dtype=np.int32)
    length={}
    for (a,b,*_),pad in zip(notes,stops):
        if not pad.finger or b-a<300 or rolls is not None and not np.any(rolls.get(a,(0.,))[0]):
            continue
        length[a]=max(b-a,length.get(a,0))
        # A fifth or a held trill can use an earlier note's press.
        # Do not follow this finger to its next station on an early lift.
        i=pad.finger-1
        press=left.assigned[a,i]
        if press<0:
            continue
        span=slice(a+30,b-30)
        seated=(left.assigned[span,i]==press)&(motion[span,i,3]>=left.rows[span,i,3])
        onset[span][seated]=a
    # Overlapping voices share one phase. Ease in and out of each
    # continuous contact, even if a shift cuts a long note short.
    roll=np.zeros(len(motion))
    edges=np.flatnonzero(np.diff(np.r_[False,onset>=0,False]))
    for start,end in edges.reshape(-1,2):
        t=np.arange(start,end)
        # The note speaks first. The hand starts to roll as it blooms.
        wait=min(150.,.3*(end-start))
        window=ease((t-start-wait)/170)*ease((end-t)/65)
        if rolls is None:
            width,rate=.0032,5.5+.4*np.cos(onset[start]/530)
        else:
            # One hand: a voice that joins widens or narrows the same roll.
            rate=rolls[onset[start]][1]
            width=np.empty(end-start)
            for a in np.unique(onset[start:end]):
                own,wide=onset[start:end]==a,np.atleast_1d(rolls[a][0])
                width[own]=np.interp(t[own],a+length[a]*(np.arange(len(wide))+.5)/len(wide),wide)
            width=uniform_filter1d(width,121,mode="nearest")
        roll[start:end]=width*window*np.sin(2*np.pi*rate*t/1000)
    return roll


def string_ends(control,notes,stops,left,motion,wires,losses,*,roll=None,
                pad_loss=None,nut_return=1.):
    """Frontmost stopping pad and the boundary immediately behind it.

    In the partial-contact approximation the fraction of the line load
    taken by the pad interpolates between a transparent point and a fixed
    one. A wave reaching the lower stop crosses the new pad twice. Retain
    the two direct returns, neglect higher internal bounces at a light
    touch. Optionally subtract the loaded pad loss from the card return.
    Each pad has one load history, even when a fifth shares that contact.
    """
    count=len(control)
    length=wires[:,0]
    ratio=np.ones((count,4))
    if not 0.<=nut_return<=1.:
        raise ValueError("Passive nut return required")
    reflect=np.full((count,4),nut_return,dtype=float)
    front=np.zeros((count,4))
    behind=np.ones((count,4))
    past=reflect.copy()
    owner=np.full((count,4),-1,dtype=np.int32)
    if roll is None:
        roll=vibrato(notes,stops,left,motion)
    stops=[*stops,*left.damping]
    order=[(stops[j].stop,j,i,event) for i,seq in enumerate(left.presses)
           for event in seq for j in event.indexes]
    for _,j,i,event in sorted(order,key=lambda e:e[0]):
        pad=stops[j]
        k=pad.wire
        times=np.arange(event.begin,min(event.end+24,count))
        # A finger must carry total load when laid across a fifth.
        times=times[(left.assigned[times,i]==event.indexes[0])&(motion[times,i,4]>0.)]
        if not len(times):
            continue
        if event.turn is not None:
            times=times[event.share(j,times)>0.]
            if not len(times):
                continue
        _,_,_,action,tension,l,r,_=left.rows[times,i].T
        load=seat_force(tension,action,l,l+r)
        bearing=np.minimum(1.,motion[times,i,4]/load)*event.share(j,times)
        behind[times,k]=ratio[times,k]
        past[times,k]=reflect[times,k]*(1.-bearing)**2
        # Both direct returns vanish or grow continuously with seating.
        reflection=np.exp(-2*np.pi*losses[k])
        if pad_loss is not None:
            reflection=reflection-pad_loss[times,i,k]
            if not np.all((reflection>=0.)&(reflection<=1.)):
                raise ValueError("Loaded return outside the supported fixed-end range")
        front[times,k]=reflection*bearing
        # A light pad rides with the hand. One that stays has moved by zero.
        moved=l-stops[event.indexes[0]].stop
        ratio[times,k]=1.-(pad.stop+moved+roll[times])/length[k]
        owner[times,k]=j
        reflect[times,k]=front[times,k]
    # A single-return reader uses the dominant ray. An optional two-
    # return reader also takes the other ray during finger changes.
    control[:,:,0]=np.where(front>=past,ratio,behind)
    control[:,:,1]=np.maximum(front,past)
    return owner,roll,ratio,front,behind,past


def reaches(notes,strokes,wires,tuning):
    # On the retuned instrument an open E would continue to sound
    # through the quiet turn. Play the approach on D instead.
    on_string={i:2 for i,(_,_,_,pitch,bar) in enumerate(notes)
               if bar==61 and pitch==52 and tuning[3]==pitch}
    # On that same setup take both Ds in bar 47 on the open string.
    # Avoid catching the stopped G string high on its fourth finger
    # just before lifting back to open G.
    if tuning[3]==52:
        for i,(_,_,_,pitch,bar) in enumerate(notes):
            if bar==47 and pitch==tuning[2]:
                on_string[i]=2
    # Take the first high B in bar 74 on D. In standard tuning this
    # leaves the index free to hold A flat and E flat as a fifth.
    for i,(_,_,_,pitch,bar) in enumerate(notes):
        if bar==74 and pitch==59:
            on_string[i]=2
            break
    # The recital's held A at the end of bar 44 and the D that ends the trill
    # of bar 81 roll by 9 and 13 cents, six times a second, so neither is an
    # open string. Stop the A on D, and only that one: the two before it ring
    # still and open. Trill in fourth position on G, with the B flat below it
    # on C, from the E flat that follows the first D.
    held=[i for i,(_,_,_,pitch,bar) in enumerate(notes) if bar==44 and pitch==57]
    on_string.update({i:3 for i in held[1:-1] if tuning[3]==57}|{i:2 for i in held[-1:]})
    turn=[i for i,(_,_,_,pitch,bar) in enumerate(notes) if bar==81 and pitch==51][1:]
    if turn:
        on_string.update((i,{46:0,50:1,51:1}[pitch]) for i,(_,_,_,pitch,bar) in enumerate(notes)
                         if i>=turn[0] and bar==81 and pitch in (46,50,51))
    stops=fingering(notes,strokes,wires,tuning,on_string=on_string)
    played=[[a,b,s.wire,m,bar] for (a,b,_,m,bar),s in zip(notes,stops)]
    # Prepare both E flats together when the span permits it. Use
    # the common position closest to the upper voice, keeping the
    # preceding fifth seated. The retuned top needs a full shift.
    for j,(_,_,_,_,bar) in enumerate(played):
        if bar>4:
            break
        if opening_leap(played,j):
            low,high=stops[j:j+2]
            if not low.finger or not high.finger or low.finger==high.finger:
                continue
            positions=CENTRES
            for stop in (low,high):
                i=stop.finger-1
                positions=positions[abs(stop.stop-positions-OFFSETS[i])<=EXTENSION[i]]
            if len(positions):
                centre=positions[np.argmin(abs(positions-high.position))]
                stops[j]=replace(low,position=centre)
                stops[j+1]=replace(high,position=centre)
    # A loaded bow cannot jump the string between two others. Two single
    # notes in one bow take the weight off and pass over it (transfers).
    groups=list(phrases(played))
    strokes=set(strokes)
    for (_,old),(a,new) in zip(groups,groups[1:]):
        if (min(abs(stops[i].wire-stops[j].wire) for i in old for j in new)>1
                and (len(old)>1 or len(new)>1 or played[old[0]][1]!=a)):
            strokes.add(a)
    return played,sorted(strokes),stops


def soften(track,width):
    """Finite-duration three-stage acceleration and deceleration."""
    for _ in range(3):
        track=uniform_filter1d(track,width,axis=0,mode="nearest")
    return track


SWING = 5                 # price of a hand faster than 1.5 m/s in a crossing, per (m/s)²
REPEATED = 60.    # price of a second stroke in one direction, on the scale of the stroke lengths' own price


def distribute_bow(strokes,control,bow,angle):
    """Choose where to spend each stroke, with a limited wrist moment.

    The same pressure near the tip costs much more grip force. Search
    alternating directions and stroke lengths on a 5 mm grid, favouring
    the written gesture when possible. A repeated direction is a separate,
    deliberate rearticulation, dear enough that only a stroke with no other
    way takes it: the recording's bow alternates through the whole piece.
    A wide crossing swings the hand about the string, faster the farther
    out the hair is, so it belongs in the lower half. `angle` is the bow's.
    Never reset the stick between notes.
    """
    # Keep the index clear of the C string even on a low down-bow.
    grid=np.arange(8,109)*.005
    start=grid[:,None]
    move=grid-start
    direction=move>0.
    # The piece opens on a down-bow, the frog drawn away from the string, as if
    # an up-bow had come before. With the recording's four bows a bar that puts
    # a down-bow under every bass that opens a bar of the figure.
    total=np.zeros((2,len(grid)))
    total[0]=np.inf
    # Before the hands are coordinated a slur over silent strings turns the
    # sketched bow in one step. The arm takes some hundredths of a second.
    turning=1000.*abs(np.gradient(gaussian_filter1d(angle,15.)))
    track=[]
    for a,b in zip(strokes,strokes[1:]+[len(bow)-1]):
        travel=bow[b]-bow[a]
        scale=abs(move/travel)
        # Estimate peak applied moment on the thumb. The grip solve
        # below uses the full trace and individual string distances.
        load=control[a:b,:,3].sum(axis=1)
        arm=.61-start
        peak,swing=np.zeros((2,*move.shape))
        for times in np.array_split(np.arange(b-a),12):
            if len(times):
                t=times[load[times].argmax()]
                u=(bow[a+t]-bow[a])/travel
                peak=np.maximum(peak,load[t]*(arm-u*move))
                t=times[turning[a+times].argmax()]
                u=(bow[a+t]-bow[a])/travel
                swing=np.maximum(swing,turning[a+t]*(arm-u*move))
        peak*=scale
        # Player preferences, not a force or pressure on the string.
        score=(24.*(1.-scale)**2+.14*(peak/.62)**2+3.*np.maximum(peak-.76,0.)**2
               +SWING*np.maximum(swing-1.5,0.)**2)
        score[(scale<.36)|(scale>1.24)]=np.inf
        cost=np.stack([np.where(direction==i,score,np.inf) for i in range(2)])
        # Nothing comes before the first bow that it could repeat.
        again=REPEATED if track else np.inf
        parent=np.where(total[::-1]<=total+again,[[1],[0]],[[0],[1]])
        price=np.minimum(total+again,total[::-1])
        cost+=price[:,:,None]
        track.append((a,b,travel,parent,cost.argmin(axis=1)))
        total=cost.min(axis=1)
    if not np.isfinite(total).any():
        raise ValueError("No continuous bow distribution")
    sign,index=np.unravel_index(total.argmin(),total.shape)
    end=grid[index]
    for a,b,travel,parent,prev in reversed(track):
        k=prev[sign,index]
        scale=(grid[index]-grid[k])/travel
        bow[a:b]=grid[k]+scale*(bow[a:b]-bow[a])
        control[a:b,:,3]*=abs(scale)
        sign,index=parent[sign,k],k
    bow[:strokes[0]]=grid[index]
    bow[-1]=end


def coordinate(notes,control,bow,left,*,prelude=True):
    """Make room to change string and finger in both hands."""
    elapsed=np.arange(len(bow))
    leaps=[]
    slur_exits={(b,k) for b,k,_ in left.crossings}
    over={(b,k) for b,k,new in left.crossings if abs(new-k)>1}
    for seq in left.presses:
        for event in seq:
            if event.last is None:
                continue
            if prelude and opening_leap(notes,event.last):
                leaps.append(event)
            for j in set([*event.indexes,event.last]):
                a,b,k,_,_=notes[j]
                off=event.end if event.light is None else event.light
                if off < b-9:
                    # In a leap the bow is about to leave by itself.
                    start=max(a,off-(18 if prelude and (b,k) in over else 52))
                    # A slur carries the old string beyond the written
                    # change. Include the rest of that contact in the
                    # release, without touching the incoming string or
                    # the next stroke on this one.
                    if (b,k) in slur_exits:
                        while b<len(control) and control[b,k,3]>0.:
                            b+=1
                    control[start:b,k,3]*=ease((off-elapsed[start:b])/max(1,off-start))
    if not prelude:
        return
    groups=list(phrases(notes))
    for (_,old),(a,new) in zip(groups,groups[1:]):
        # Roll off a chord via its nearer string before going farther.
        # Likewise, when arriving at a pair the far edge lands last.
        if len(old)==2 and len(new)==1:
            for i in old:
                t,_,k,_,_=notes[i]
                if abs(k-notes[new[0]][2])>1:
                    during=min(128,int(.65*(a-t)))
                    control[a-during:a,k,3]*=ease((a-elapsed[a-during:a]-during*.63)/(.37*during))
        if len(new)==2 and len(old)==1:
            for i in new:
                _,end,k,_,_=notes[i]
                if abs(k-notes[old[0]][2])>1:
                    during=min(128,int(.65*(end-a)))
                    control[a:a+during,k,3]*=ease((elapsed[a:a+during]-a-during*.63)/(.37*during))
        if len(old)==2 and len(new)==2:
            u,v=[notes[i][2] for i in old]
            r,s=[notes[i][2] for i in new]
            if u!=r:
                # A four-note roll leaves the lowest string, then
                # passes through the inner pair before adding the top.
                # For a three-note roll the middle voice stays down.
                outgoing=u if u<r else v
                incoming=s if u<r else r
                overlap=min(110, int(.72*(a-max(notes[i][0] for i in old))))
                start=a-overlap
                control[start:a,outgoing,3]*=ease((a-elapsed[start:a]-overlap*.62)/(.38*overlap))
                length=min(110,int(.72*(min(notes[i][1] for i in new)-a)))
                region=slice(a,a+length)
                control[region,incoming,3]*=ease((elapsed[region]-a-length*.62)/(.38*length))
        skip=min(abs(notes[i][2]-notes[j][2]) for i in old for j in new)
        if skip>=2:
            # Swing the bow across the skipped string while clear of
            # the crown. The hand at the tip has further to travel. The
            # arm is already turning while the old string sounds, so only
            # the middle of its smooth path is silent.
            radius=max(.21,.61-bow[a]+.04)
            whole=np.sqrt(5.77*.18*radius*skip/39)
            clear=np.interp((skip-1)/skip,[0.,.5,2/3],[0.,.281,.382])
            seated=np.flatnonzero(control[:a,notes[new[0]][2],3]==0.)[-1]+1
            # The hair also has to stop and turn around in the air.
            gap=max(int(np.ceil(1000*whole*clear)),14)+a-seated
            for i in old:
                t,b,k,_,_=notes[i]
                off=a-min(int(.65*(a-t)),gap)
                control[t:a,k,3]*=ease((off-elapsed[t:a])/18)
    bow[:]=soften(bow,13)
    for event in leaps:
        j=event.last
        a,b,k,_,_=notes[j]
        _,end,treble,_,_=notes[j+1]
        # Take the weight off just before the bass finger clears.
        load=control[a:b,k,3]
        load*=ease((event.end-20-elapsed[a:b])/52)
        bearing=np.flatnonzero(load)
        if not len(bearing) or bow[b]==bow[a]:
            continue
        off=a+bearing[-1]+1
        # Carry the draw through the change. The arm is still moving
        # as the weight comes off. These are phrasing choices for the
        # four opening strokes. Preserve both ends of the bow travel.
        width=min(.55*(off-a),146)
        coast=1.
        slow=1.+(coast-1.)*ease((elapsed[a:b]-off+width)/width)
        travel=np.diff(bow[a:b+1])*slow
        scale=(bow[b]-bow[a])/travel.sum()
        bow[a+1:b]=bow[a]+scale*np.cumsum(travel[:-1])
        load*=scale*slow**1.2
        # Let the higher string take the hair before leaning into it.
        entry=1.
        control[b:end,treble,3]*=1.+(entry-1.)*ease((b+200-elapsed[b:end])/110)
    control[:,:,2]=np.gradient(bow,.001)[:,None]


def tangents(p,radii):
    """Tilts of a straight ribbon resting on each pair of neighbours, and one past either end."""
    delta=np.diff(p[...,[0,2]],axis=-2)
    slopes=np.arctan2(-delta[...,1],delta[...,0])-np.arcsin(np.diff(radii)/np.linalg.norm(delta,axis=-1))
    turn=np.diff(slopes)
    if (turn<=0).any():
        raise ValueError("Non-convex bridge")
    return np.concatenate((slopes[...,:1]-turn[...,:1],slopes,slopes[...,-1:]+turn[...,1:]),axis=-1)


def right_arm(control,bow,wires,radii,*,nut=NUT,bridge=BRIDGE,offsets=None,place=None):
    """Carry one straight ribbon across the convex bridge arc.

    `place` moves it along the strings: metres from the bridge, by row.

    A supporting line touching a single wire can pivot between the two
    adjacent common tangents. When both bear load there is only one
    possible tangent. Choose a smooth path inside those bounds.
    """
    load=control[:,:,3]
    touched=load>0.
    count=touched.sum(axis=1)
    if count.max()>2 or np.any(touched[:,:2] & touched[:,2:]) or np.any(touched[:,0]&touched[:,3]):
        raise ValueError("Bow cannot reach the selected strings together")
    p=bridge+(nut-bridge)*(wires[:,6]/wires[:,0])[:,None]
    edge=tangents(p,radii)
    lo=np.where(touched,edge[:-1],edge[0]).max(axis=1)
    hi=np.where(touched,edge[1:],edge[-1]).min(axis=1)
    frames=np.arange(len(load))
    # A common tangent is a waypoint. Stay on it for both contacts
    # of a double stop. Never clip a smoothed angle at that boundary:
    # the resulting kink would demand an impulse from the wrist.
    code=touched@np.array([1,2,4,8])
    changes=np.r_[0,np.flatnonzero(np.diff(code))+1,len(code)]
    runs=[(a,b-1) for a,b in zip(changes,changes[1:]) if code[a]]
    waypoints={0:(lo[runs[0][0]]+hi[runs[0][0]])/2.}
    for (a,b),(e,f) in zip(runs,runs[1:]):
        low=max(lo[b],lo[e])
        high=min(hi[b],hi[e])
        if low<=high:
            if code[a]==code[e]:
                continue
            # One waypoint in the gap. The monotone interpolator can
            # turn through it without pausing at each string.
            t=e if count[e]==2 else b if count[b]==2 else (b+e)//2
            waypoints[t]=(low+high)/2.
        else:
            waypoints[b]=np.clip(low,lo[b],hi[b])
            waypoints[e]=np.clip(high,lo[e],hi[e])
        if count[a]==1 and b-a>135:
            waypoints[(a+b)//2]=(lo[a]+hi[a])/2.
    for a,b in runs:
        if count[a]==2:
            waypoints[a]=lo[a]
            waypoints[b]=lo[a]
    a,b=runs[-1]
    waypoints[frames[-1]]=(lo[b]+hi[b])/2.
    samples=sorted(waypoints)
    angle=PchipInterpolator(samples,[waypoints[t] for t in samples])(frames)
    if (angle<lo-1e-9).any() or (angle>hi+1e-9).any():
        raise ValueError(f"Bow through a string at {np.argmax(np.maximum(lo-angle,angle-hi))} ms")
    if place is not None:
        # The strings fan out toward the nut. Keep the same share of the way
        # from one tangent to the next where the ribbon now is.
        p=bridge+(nut-bridge)*(place[:,None]/wires[:,0])[...,None]
        k=np.clip(np.searchsorted(edge,angle,side="right")-1,0,len(edge)-2)
        share=(angle-edge[k])/np.diff(edge)[k]
        moved=tangents(p,radii)
        angle=(1.-share)*moved[frames,k]+share*moved[frames,k+1]
    # Small attitude changes come from the wrist during rapid attacks.
    # The moment arm is measured from the thumb to the bearing point.
    along=np.column_stack((np.cos(angle),np.zeros(len(bow)),-np.sin(angle)))
    normal=np.column_stack((-along[:,2],along[:,1],along[:,0]))
    project=(lambda e: e@p.T) if place is None else (lambda e: np.einsum("ti,tki->tk",e,p))
    height=np.max(project(normal)+radii,axis=1)
    # Withdraw during flight, leaving enough room for the string crown.
    near=frames-np.maximum.accumulate(np.where(count,frames,-1000))
    far=np.minimum.accumulate(np.where(count,frames,frames[-1]+1000)[::-1])[::-1]-frames
    lift=.004*ease(near/48.)*ease(far/48.)
    centre=p.mean(axis=-2)
    middle=normal@centre if place is None else (normal*centre).sum(axis=1)
    if offsets is not None:
        # With the frog to the right of the bridge, travel runs
        # from frog to tip. Use the same arc distances as the solver.
        frog=centre+bow[:,None]*along+(height+lift-middle)[:,None]*normal
        return frog,angle,lift,bow[:,None]+offsets-THUMB_AT
    frog=centre+(bow-.61)[:,None]*along+(height+lift-middle)[:,None]*normal
    if place is None:
        distance=((p-centre)@along.T + .61-bow-THUMB_AT).T
    else:
        distance=project(along)-(along*centre).sum(axis=1)[:,None]+(.61-bow-THUMB_AT)[:,None]
    return frog,angle,lift,distance


# A 4/4 bow chosen for this player, metres from thumb. Positive toward
# the tip. The index and little finger apply opposing moments. The thumb
# and middle finger support the stick even during flight.
THUMB_AT=.010  # on the leather, just ahead of the frog
SITES=np.array([.055,.026,.004,-.023])
LEVERS=SITES-THUMB_AT
MASS=.080
BALANCE=.215-THUMB_AT
# The fingers fall over the cane, thumb below the winding. Carry the
# load on the volar surface of each middle phalanx, not the nail end.
# Fractions and unloaded angles describe this player's hold.
MIDDLE=LINKS[:,1]*POSTURE[:,3]
PULP=LINKS[:,8]*POSTURE[:,4]
GRIP=np.column_stack((LINKS,MIDDLE,PULP))
BASE_ANGLE=np.deg2rad([0.,-2.,-2.,1.])
BEARING_ANGLE=np.deg2rad([24.,31.,33.,28.])
GRASP=np.column_stack((
    LINKS[:,0]*np.cos(BASE_ANGLE)+MIDDLE*np.cos(BEARING_ANGLE)-PULP*np.sin(BEARING_ANGLE),
    LINKS[:,0]*np.sin(BASE_ANGLE)+MIDDLE*np.sin(BEARING_ANGLE)+PULP*np.cos(BEARING_ANGLE)))
# Local centre height and radius at each lever, from the cambered
# stick and its silver and leather windings in luthier.bowModel.
CANE=np.column_stack(([.0195,.0212,.0223,.0233],[.0049,.0052,.0052,.0042]))
CANE[:,0]-=.00054
# Reach from the base of each opposed thumb to the uncompressed pad.
SUPPORT=np.array([[.076,.030],[.080,.049]])
EFFORT=np.array([1.,1.125,.875,1.25,.75])
PINCH=np.array([.38,.78,.52,.48])  # N per finger
MOMENT_LIMIT=.72  # N m, additional index and middle finger moment
OPPOSITION=(.45,.35)  # N at rest and fraction of the stopping force


def posture(origin=ORIGIN,basis=BASIS):
    """Mounting geometry used to draw this player, independent of score."""
    return dict(origin=origin.tolist(),basis=basis.tolist(),knuckles=MCP.tolist(),
                bones=np.vstack((LINKS,THUMB))[:,[0,1,2,8]].tolist(),
                grasp=GRASP.tolist(),levers=SITES.tolist(),support=SUPPORT.tolist(),
                thumbAt=THUMB_AT,
                contact=np.column_stack((MIDDLE,PULP,CANE,BEARING_ANGLE)).tolist())


def bow_weight(angle):
    # Assume a 22 degree lean from vertical. Project weight onto the
    # plane normal, leaving the arm to carry the longitudinal component.
    return MASS*9.80665*np.sin(np.deg2rad(22.))*np.cos(angle)


def recruitment(load,weight,distance,*,balance=BALANCE):
    """Solve inverse statics of the grip before muscle dynamics."""
    moment=(load*distance).sum(axis=1)-weight*balance
    pinch=PINCH
    torque=moment-pinch@LEVERS
    # Smooth motor recruitment ceiling on the pressing side. This
    # player's peak index contribution is about 14 N. At the limit the
    # note really does lose pressure, even if rehearsal asked for more.
    torque=torque/(1.+(np.maximum(0.,torque)/MOMENT_LIMIT)**6)**(1./6)
    positive=LEVERS.clip(min=0.)
    negative=LEVERS.clip(max=0.)
    desired=(pinch+np.maximum(torque,0.)[:,None]*positive/(positive@positive)
             + np.minimum(torque,0.)[:,None]*negative/(negative@negative))
    # Lead the activation, as the fingers prepare a bow reversal.
    drive=soften(desired,5)
    return np.vstack((drive[13:],np.repeat(drive[-1:],min(13,len(drive)),axis=0)))


def grip_commands(control,angle,distance,*,drive=None):
    weight=bow_weight(angle)
    if drive is None:
        drive=recruitment(control[:,:,3],weight,distance)
    return weight,grip_rows(drive)


def grip_rows(drive):
    rows=np.zeros((len(drive),4,8))
    # Curled grasp, H through the stick towards the hair. No string
    # action under these four pads. Retain the opposition preload.
    rows[:,:,:2]=GRASP
    rows[:,:,5:7]=1.
    rows[:,:,7]=drive
    return rows


def bearings(force,distance):
    """Load shares from the player's roll and their resultant lever."""
    net=force.sum(axis=1)
    share=force/np.where(net>0.,net,1.)[:,None]
    arm=np.sum(share*distance,axis=1)
    if np.any((arm<=0.) & (net>0.)):
        raise ValueError("The player has run out of bow")
    return arm,share


def press_bow(control,distance,weight,motion,*,rehearsed=False,balance=BALANCE):
    force=control[:,:,3]
    arm,share=bearings(force,distance)
    # Match the trial's four moments in digit order, independent of
    # the machine's dot-product reduction. Preserve the stock player.
    pads=motion[:,:,4]
    torque=(np.sum(pads*LEVERS,axis=1) if rehearsed else pads@LEVERS) + weight*balance
    actual=np.maximum(0.,torque)/np.where(arm>0.,arm,1.)
    force[:]=actual[:,None]*share
    return pads.sum(axis=1)+weight-force.sum(axis=1)


@dataclass
class Performance:
    left: Left
    fingers: np.ndarray
    roll: np.ndarray
    frog: np.ndarray
    angle: np.ndarray
    lift: np.ndarray
    distance: np.ndarray
    target: np.ndarray
    wires: list
    wrist: np.ndarray = None

    def grip_choices(self,path):
        # Prepare muscle targets, not five independent finger histories.
        # The bow solver carries the chosen state through every lift.
        weight=bow_weight(self.angle)
        demands=np.empty((len(self.target),len(EFFORT),4))
        for i,effort in enumerate(EFFORT):
            demands[:,i]=recruitment(self.target*effort,weight,self.distance)
        if path is None:
            return demands
        arm,share=bearings(self.target,self.distance)
        with path.open("xb") as stream:
            for part in (EFFORT,np.column_stack((GRIP,GRASP,LEVERS)),
                         np.column_stack((weight*BALANCE,arm,share,demands.reshape(len(self.target),-1)))):
                np.asarray(part,dtype="<f8").tofile(stream)
        return demands

    def press(self,solver,folder,control,name,*,drive=None):
        weight,rows=grip_commands(control,self.angle,self.distance,drive=drive)
        grip=simulate(solver,folder,name,GRIP,rows)
        reaction=press_bow(control,self.distance,weight,grip,rehearsed=drive is not None)
        if reaction.min()<0.:
            raise ValueError("The thumb cannot pull on the bow")
        return grip,reaction

    def follow(self,solver,folder,control,loads):
        """Muscle commands under which the fingers give the practised weight.

        Tissue and activation lag behind a command. So ask for what was
        missing the last time, a few times over. The strings get the
        practised weight itself, and the wrist holds the rest of the moment.
        """
        asked=loads.copy()
        for name in ("grip-1","grip-2","grip-3","grip"):
            control[:,:,3]=asked
            grip,_=self.press(solver,folder,control,name)
            missing=loads-control[:,:,3]
            asked=np.maximum(0.,asked+missing)
        self.wrist=np.sum(missing*self.distance,axis=1)
        control[:,:,3]=loads
        rest=np.sort(abs(self.wrist))
        print("The wrist holds up to %.1f mN m of the bow's moment, %.2f in all but one frame in a hundred" %
              (1e3*rest[-1],1e3*rest[int(.99*len(rest))]))
        reaction=grip[:,:,4].sum(axis=1)+bow_weight(self.angle)-loads.sum(axis=1)
        if reaction.min()<0.:
            raise ValueError("The thumb cannot pull on the bow")
        return grip,reaction

    def finish(self,solver,folder,control,factors,*,demands=None):
        # The rehearsal changes muscle demand. Let the fingers and
        # their soft tissue respond again, including activation lag.
        drive=None
        if factors.ndim==2:
            grip,reaction=self.follow(solver,folder,control,factors)
        elif demands is None:
            control[:,:,3]=self.target*factors[:,None]
        else:
            select=factors[:,None]==EFFORT
            if not select.any(axis=1).all():
                raise ValueError("Unrehearsed bow effort")
            drive=demands[np.arange(len(control)),select.argmax(axis=1)]
            control[:,:,3]=self.target
        if factors.ndim==1:
            grip,reaction=self.press(solver,folder,control,"grip",drive=drive)
        rows=np.zeros((len(grip),2,8))
        rows[:,:,:2]=SUPPORT
        rows[:,:,5:7]=1.
        # The arm carries most of the left hand's load. Assume a
        # relaxed thumb on the neck, with 35% opposition and a light
        # resting contact. The bow thumb balances the stick and pads.
        rows[:,0,7]=OPPOSITION[0]+OPPOSITION[1]*self.fingers[:,:,4].sum(axis=1)
        rows[:,1,7]=reaction
        thumbs=simulate(solver,folder,"thumbs",THUMB.repeat(2,axis=0),rows,opposition=True)
        self.save(folder/"cello-player.bin",control,grip,thumbs)

    def save(self,path,control,grip,thumbs,*,origin=ORIGIN,basis=BASIS,geometry=None):
        """CEL1. Quantised SI probes at 200 Hz, plus the exact last frame.

        Kinematics come from joint angles, not score pitch or a note
        animation. Store the dimensions once. All three editions own
        their own exact clock, fingering and pressure histories.
        """
        duration=len(grip)-1
        t=np.r_[np.arange(0,duration,5),duration]
        left=self.left
        palm=left.knuckles[t,0,:2]-MCP[0,:2]
        masks=np.zeros_like(left.assigned,dtype=np.uint8)
        for i,seq in enumerate(left.presses):
            for event in seq:
                a,b=event.begin,min(event.end+24,len(grip))
                for j in event.indexes:
                    bit=1<<self.wires[j]
                    if event.turn is None:
                        masks[a:b,i]|=bit
                    else:
                        active=event.share(j,np.arange(a,b))>0.
                        masks[a:b,i]|=active.astype(np.uint8)*bit
        mask=np.where(left.assigned[t]>=0,masks[t],0)
        delta=left.aim[t]-left.knuckles[t]
        yaw=np.arctan2(delta[:,:,1],-delta[:,:,0])
        data=[self.frog[t]*50000,self.angle[t]*10000,self.lift[t]*1e6,
              palm[:,0]*1e5,palm[:,1]*50000,self.roll[t]*1e6,
              control[t,:,3].sum(axis=1)*1000,self.target[t].sum(axis=1)*1000]
        for section,sample in enumerate((self.fingers,grip,thumbs)):
            for i in range(sample.shape[1]):
                x=sample[t,i]
                # Three flexion angles, tissue indentation, pad normal,
                # and four tensile loads across the moving joints.
                data.extend([x[:,9:12]*10000,x[:,2]*1e6,x[:,4]*1000,x[:,5:9]*100])
                if section==0:
                    data.extend([yaw[:,i]*10000,x[:,3]*1e6,mask[:,i]])
        codes=np.rint(np.column_stack(data))
        if codes.shape[1]!=112 or not np.all(np.abs(codes)<=32767.):
            raise ValueError("Player trajectory outside CEL1 range")
        if geometry is None:
            geometry=posture(origin,basis)
        card=dict(duration=duration,step=5,stride=112,**geometry)
        meta=json.dumps(card,separators=(",",":")).encode()
        with path.open("xb") as out:
            out.write(b"CEL1"+struct.pack("<I",len(meta))+meta)
            codes.astype("<i2").tofile(out)


def play(solver,folder,notes,strokes,stops,wires,radii,crossings,control,bow,*,tuning=None,
         place=None,grip_rehearsal=False,rolls=None,heard=None,closing=None):
    left=prepare(notes,stops,len(bow)-1,wires,radii,crossings,tuning=tuning,strokes=strokes,heard=heard,
                 closing=closing)
    # A string that a finger has seated ends on the hard fingerboard, and the pad
    # keeps nothing that can be measured: less than .03 dB of each return, from 860
    # partials of plucked notes on a real cello, open and stopped (see bwv1010.md).
    # A finger that lands, leaves or only rests on a string still takes its wave away.
    motion=simulate(solver,folder,"stopping",LINKS,left.rows)
    roll=vibrato(notes,stops,left,motion,rolls)
    _,roll,*paths=string_ends(control,notes,stops,left,motion,wires,np.zeros(len(wires)),roll=roll)
    with (folder/"returns.f64").open("xb") as stream:
        np.stack(paths,axis=-1).astype("<f8").tofile(stream)
    distribute_bow(strokes,control,bow,right_arm(control,bow,wires,radii,place=place)[1])
    coordinate(notes,control,bow,left)
    frog,angle,lift,distance=right_arm(control,bow,wires,radii,place=place)
    performance=Performance(left,motion,roll,frog,angle,lift,distance,control[:,:,3].copy(),
                            [stop.wire for stop in (*stops,*left.damping)])
    if not grip_rehearsal:
        performance.press(solver,folder,control,"trial")
    return performance
