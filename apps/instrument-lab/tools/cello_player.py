"""Left-hand positions and prescribed reaches for the offline player.

Millisecond score times, SI geometry. Finger numbers 1–4 run from index to
little finger. Zero is an open string. No recording enters the search.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, product
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import uniform_filter1d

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
CENTRES = np.arange(5, 41)*.010


def phrases(notes):
    """Indices of all sounding voices at each attack, low to high.

    Include a held voice when a new one comes in above it, including
    each change of the trill over the long B-flat in bar 81.
    """
    held = []
    for a, fresh in groupby(range(len(notes)), lambda i: notes[i][0]):
        held = [j for j in held if notes[j][1] > a] + list(fresh)
        yield a, tuple(sorted(held, key=lambda j: notes[j][3]))


def fingering(notes, strokes, wires, tuning):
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
            if min(steps) < 0 or max(steps) > 15:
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
                stretch = np.zeros(len(CENTRES))
                for j, s in zip(digits, distance):
                    if j:
                        error = abs(s-CENTRES-OFFSETS[j-1])/EXTENSION[j-1]
                        stretch += np.where(error<=1, error**2, np.inf)
                for k in np.flatnonzero(np.isfinite(stretch)):
                    pose.append(CENTRES[k])
                    # Prefer the nut end. Playing well beyond the heel
                    # needs a change of thumb position.
                    cost.append(.24*stretch[k] + .16*sum(abs(i-j) for i,j in zip(ids,written))
                                + .16*(CENTRES[k]/.24)**3 + .36*(CENTRES[k]>.275))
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
        if not track:
            parent = None
            total = cost.copy()
        else:
            prev, old, (c, _, f, w, d), _ = track[-1]
            elapsed = max(.001, (a-prev)*.001)
            shift = abs(centre[None,:]-c[:,None])
            roll = abs(w.mean(axis=1)[:,None]-ids.mean(axis=1)[None,:])
            step = .78*(shift>0) + 12*shift + (shift/(.19*elapsed))**2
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
                    if elapsed < .16:
                        step[repeat] = np.inf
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
HAND = Path(__file__).resolve().parents[3]/"data/instruments/descriptions/players/cello-hand.tsv"
LINKS = np.loadtxt(HAND,usecols=range(1,10))*.001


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


def glide(points, duration, width):
    """Finite acceleration preparation about each upcoming change."""
    track = np.empty(duration+1)
    for start,value in points:
        track[start:] = value
    track[:points[0][0]] = points[0][1]
    for _ in range(3):
        track=uniform_filter1d(track,width,mode="nearest")
    return track


@dataclass
class Press:
    begin: int
    end: int
    indexes: list


def shifts(notes,stops,duration,crossings):
    """Rest-to-rest shifts. Release before the palm leaves the old position.

    Allow 50 m/s² peak acceleration and 2.2 m/s peak speed on a free
    shift (posture assumptions). A fifth-degree reach has peak slope
    15/8 and peak curvature 10/sqrt(3) on the unit interval.
    """
    incoming={t for t,_,_ in crossings}
    palm=np.full(duration+1,stops[0].position)
    release={}
    previous=0
    for a,g in phrases(notes):
        target=stops[g[0]].position
        delta=target-palm[a]
        if delta==0:
            continue
        dt=max(np.sqrt(10*abs(delta)/(np.sqrt(3)*50)),1.875*abs(delta)/2.2)
        finish=a-(50 if a in incoming else 32)
        start=finish-int(np.ceil(dt*1000))
        if start<previous:
            raise ValueError(f"Overlapping shifts to {a} ms")
        # A pad has already unloaded by the time the wrist has covered
        # the first millimetres of the shift.
        release[a]=start-10
        palm[start:finish]+=delta*ease(np.arange(finish-start)/(finish-start))
        palm[finish:]=target
        previous=finish
    return palm,release


def contacts(notes,stops,crossings,release):
    """Prepare before a slurred arrival. Keep a lower stop under a trill."""
    landing = {(time,new) for time,_,new in crossings}
    held = [[] for _ in range(4)]
    for j, ((a,b,_,_,_),target) in enumerate(zip(notes,stops)):
        if not target.finger:
            continue
        row = held[target.finger-1]
        start = max(0,a-(56 if (a,target.wire) in landing else 38))
        end = min(b-8,release.get(b,b))
        if row:
            previous=row[-1]
            k = previous.indexes[-1]
            old = stops[k]
            if a==notes[k][0]:
                # A single finger laid across two adjacent strings.
                previous.indexes.append(j)
                previous.end=max(previous.end,end)
                continue
            if (old.wire==target.wire and old.stop==target.stop and
                len(previous.indexes)==1 and a-notes[k][1]<350 and
                all((z.wire!=old.wire or z.stop>old.stop)
                    and z.position==old.position for z in stops[k+1:j])
                and target.position==old.position):
                previous.end=end
                continue
            if start<previous.end+50:
                # Retract and clear the former string before moving.
                previous.end=start-50
        row.append(Press(start,end,[j]))
    return held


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


def prepare(notes,stops,duration,wires,radii,crossings):
    """A player positions the whole hand before recruiting each digit."""
    count=duration+1
    points = np.zeros((len(notes),4))
    for j,s in enumerate(stops):
        if s.finger:
            points[j,:3],points[j,3]=contact(wires,radii,s.wire,s.stop)
    groups=list(phrases(notes))
    wrist,release=shifts(notes,stops,duration,crossings)
    across = glide([(a-42,float(points[list(g),0].mean())) for a,g in groups],duration,72)
    knuckles=np.empty((count,4,3))
    knuckles[:,:,0]=across[:,None]+[.045,.049,.045,.036]
    knuckles[:,:,1]=wrist[:,None]+[-.0315,-.0105,.0105,.0315]
    knuckles[:,:,2]=[.047,.054,.047,.040]
    aim=np.empty_like(knuckles)
    # Shape the free fingers relative to the moving palm. Otherwise
    # the airborne pinky is left a whole hand span behind on a shift.
    aim[:,:,0]=0.
    aim[:,:,1]=OFFSETS
    aim[:,:,2]=.00055
    assigned=np.full((count,4),-1,dtype=np.int32)
    # Columns read by the Rust digit solver, in SI units. Keep the
    # free pads clear of the whole set of vibrating strings.
    rows=np.zeros((count,4,8))
    rows[:,:,2]=.0032
    rows[:,:,5:7]=1.
    presses=contacts(notes,stops,crossings,release)
    for i,sequence in enumerate(presses):
        last=0
        for q,event in enumerate(sequence):
            j=event.indexes[0]
            pad=points[event.indexes,:3].mean(axis=0)
            s=stops[j]
            length=wires[s.wire,0]
            action=points[j,3]
            load=sum(seat_force(wires[stops[k].wire,1],points[k,3],stops[k].stop,
                                wires[stops[k].wire,0]) for k in event.indexes)
            tension=load/seat_force(1.,action,s.stop,length)
            begin,end=event.begin,event.end
            if end<=begin:
                raise ValueError(f"Finger {i+1} cannot clear the preceding stop at note {j}")
            arrive=max(0,begin-4)
            next_time=sequence[q+1].begin if q+1<len(sequence) else count+4
            leave=min(count,end+24,next_time-4)
            # A lifted finger approaches the new station from its
            # former stop or, over a longer rest, from a curved hover.
            start=max(last,arrive-95)
            initial=pad-[across[arrive],s.position,0.]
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
            rows[arrive:leave,i,3:7]=[action,tension,s.stop,length-s.stop]
            # Additional squeeze after seating, independent of pitch.
            rows[begin:end,i,7]=load+1.15
    aim[:,:,0]+=across[:,None]
    aim[:,:,1]+=wrist[:,None]
    rows[:,:,0]=np.linalg.norm((knuckles-aim)[:,:,:2],axis=2)
    rows[:,:,1]=knuckles[:,:,2]-aim[:,:,2]
    return Left(knuckles,aim,rows,assigned,points,presses)


def simulate(solver,folder,name,cards,rows):
    """One continuous integration, including all flight and lift phases."""
    source=folder/(name+"-input.f64")
    output=folder/(name+"-motion.f64")
    if rows.shape[1:]!=(len(cards),8):
        raise ValueError("Player columns do not match anatomy")
    with source.open("xb") as stream:
        stream.write(b"FGR1")
        for data in (rows.shape[:2], cards, rows):
            np.asarray(data,dtype="<f8").tofile(stream)
    subprocess.run([solver,source,output],check=True,timeout=240)
    result=np.memmap(output,dtype="<f8",mode="r").reshape(*rows.shape[:2],12)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite joint history")
    return result
