"""Choose a realizable fingering, including preparation and release.

This is a score editor, in samples and mm. No vibration or forward dynamics
here. First turn note intervals into finger occupations (different things).
Then solve for four distinct digits, a shared palm, and time to move. The
actual string is loaded by the Rust digit at each contact.
"""
from dataclasses import dataclass, field
import json
from math import hypot, sqrt
from pathlib import Path

RATE = 48000
SETUP = json.loads((Path(__file__).resolve().parents[3] /
                    "data/instruments/descriptions/guitar/setup.json").read_text())
SCALE = SETUP["assumed_mm"]["fret_scale"]
LENGTH = SETUP["measured_mm"]["sounding_length"]
BRIDGE = 0.0
MCP = (-29., -9., 10., 28.)
SPREAD = (28., 18., 18., 28.)
HOME = (-39., -12., 11., 39.)


def reach(fret):
    return LENGTH - SCALE + SCALE * 2**(-fret/12)


def position(wire, fret, inset):
    x = -reach(fret) - inset
    w = wire if wire < 6 else 5-wire
    return x, (w-2.5) * (11.7+2.9*x/LENGTH)


@dataclass
class Press:
    on: int
    off: int
    wire: int
    fret: int
    lock: int               # earliest possible release
    inset: float
    attacks: list = field(default_factory=list)
    xy: tuple = ()
    digit: int | None = None  # a marked fingering, 1 to 4

    def __post_init__(self):
        self.place(self.inset)

    def place(self, inset):
        self.inset = inset
        self.xy = position(self.wire, self.fret, inset)


def occupations(events):
    """Pitches at different depths can be held on one wire at once.
    While 2 plays 1-2-1-2, 1 stays down through both higher notes. Even
    without a trill the lower finger has to arrive *before* a pull-off.
    """
    last, planted = {}, {}
    presses = []
    for i,ev in enumerate(events):
        t,s,f,end,_,_,_,slur = ev[:8]
        old = last.get(s)
        before = events[old][2] if old is not None else 0
        change = (1 if f > before else -1) if slur else 0
        if slur and f == before:
            raise ValueError(f"Missing articulation at {t/RATE}")
        ev[9:9] = [-1, change]  # press id and left-hand action before the nail angle
        if slur and before:
            tail = planted[s,before]
            # The lower finger is the stop that the hammer strikes
            # against. Keep it down through the incoming stroke (up
            # to 5.76 ms, starting 1 ms before the note). A pull-off
            # instead releases the higher finger on the beat.
            tail.lock = tail.off = t + (round(.006*RATE) if change > 0 else 0)
        if change <= 0:
            for key in list(planted):
                if key[0] == s and (key[1] > f or (not change and key[1] != f)):
                    del planted[key]
        last[s] = i
        if not f:
            continue
        # Arrival on the string. The left hand normally leads the nail.
        # A hammer starts when its pad hits. A pull uses an existing
        # platform, or else the underlying finger prepares behind it.
        on = t - {-1: 1900, 0: 1430, 1: 0}[change]
        if old is not None and not change:
            prev = events[old]
            if prev[3] > on-530 and before != f:
                prev[3] = min(prev[3], on-530)
                if before:
                    p = prev[9]
                    presses[p].off = prev[3]
                    presses[p].lock = min(presses[p].lock,prev[3])
        p = planted.get((s,f))
        lock = min(t+2250,end)
        # No finger substitution in a gap shorter than a lift and
        # descent. The right hand can still mute the note in that gap.
        if p is not None and (change < 0 or on <= p.off+1800):
            p.lock, p.off = lock, end
            ev[9] = events[p.attacks[-1]][9]
        else:
            ev[9] = len(presses)
            # An extended finger lands a little further behind the crown.
            p = Press(on,end,s,f,lock,4.+.6*f)
            presses.append(p)
            planted[s,f] = p
        p.attacks.append(i)
    for i,p in enumerate(presses):
        # Stagger adjacent tips sharing one fret. This leaves each digit
        # independent (no barre needed for this reading).
        for other in presses[max(0, i-8):i]:
            if (p.fret == other.fret and p.wire != other.wire and
                    max(p.on,other.on) < min(p.off,other.off)):
                first, second = (p,other) if p.wire<other.wire else (other,p)
                # The IP joints above two tips on separated strings
                # also need clearance, even across a skipped string.
                first.place(min(17., reach(p.fret-1)-reach(p.fret)-2.))
                second.place(4.)
    return presses


def shift(p,q):
    """Time to lift, translate a free digit and re-seat. A minimum-jerk
    transfer has peak speed 1.875 times its mean. Also budget for the
    vertical clearance when the two fret numbers are identical.
    """
    dx,dy = (a-b for a,b in zip(p.xy,q.xy))
    return round(RATE*(.019+1.875*hypot(dx,dy)/2400))


def compatible(d,p,a,q):
    """Check pad spacing, finger order and reach of a pair."""
    dx,dy = (x-y for x,y in zip(p.xy,q.xy))
    separation = abs(a-d)
    span = dx if d>a else -dx
    if dx*dx+dy*dy < 13.4**2 or span < -5:
        return False
    # Max lateral span also depends on the amount of flexion.
    return span <= (0, 53, 83, 115)[separation] and (
        span*span+.35*dy*dy <= (0,57,86,116)[separation]**2)


def bounds(p,d):
    center = p.xy[0]-MCP[d]
    return center-SPREAD[d], center+SPREAD[d]


def arrange(events, width=56, *, presses=None):
    """Beam search in chronological order. A state contains the latest
    occupation of each digit. Shift cost, sustained notes, hand opening and
    using a guide finger all influence the route between positions. Earlier
    fingerings can be discarded once they have the same future options.
    """
    if presses is None:
        presses = occupations(events)
    order = sorted(range(len(presses)),key=lambda i:presses[i].on)
    free = (-1,0)
    queue = [(0., (free,)*4, None)]
    for i in order:
        p = presses[i]
        options = {}
        for cost, held, parent in queue:
            for d in range(4):
                if p.digit is not None and d+1 != p.digit:
                    continue
                lo,hi = bounds(p,d)
                x = p.xy[0]-HOME[d]
                assign = list(held)
                trims = []
                penalty = 0
                for a,(j,off) in enumerate(held):
                    if j < 0:
                        continue
                    q = presses[j]
                    gap = p.on-off
                    if gap > RATE*.42:
                        assign[a] = free
                        continue
                    # Keep the heel of the hand in position between notes.
                    # Give priority to notes that an occupied finger alone
                    # can release, particularly the upper note in a slur.
                    travel = shift(p,q) if a == d else 0
                    lateral = (p.xy[0]-MCP[d]) - (q.xy[0]-MCP[a])
                    move = abs(lateral)-SPREAD[d]-SPREAD[a]
                    if move > 0:
                        travel = max(travel, round(RATE*(.026 + move/890)))
                    dist = abs(x-(q.xy[0]-HOME[a]))
                    penalty += dist**2 / (85+max(gap,0)/155)**2
                    if a == d:
                        penalty += (travel/3600)**2/(1+max(gap,0)/4800)
                    elif p.fret!=q.fret:
                        span = (p.xy[0]-q.xy[0])*(1 if d>a else -1)
                        cross = max(0,14*abs(a-d)-span)
                        if cross>0:
                            clear = round(RATE*(.020+1.875*cross/2200))
                            if p.on-clear >= q.lock:
                                travel = max(travel,clear)
                            elif gap < clear:
                                penalty += 8*((clear-max(0,gap))/clear)**2
                                travel = max(travel,p.on-q.lock)
                    if gap >= travel:
                        continue
                    if a != d and not travel and compatible(d,p,a,q):
                        u,v = bounds(q,a)
                        if max(lo,u) <= min(hi,v):
                            room = 14*abs(a-d) - abs(p.xy[0]-q.xy[0])
                            if abs(a-d)>1 and room>0:
                                penalty += .038*room**2
                            lo,hi = max(lo,u),min(hi,v)
                            continue
                    lift = p.on - travel
                    if lift < q.lock:
                        break
                    trims.append((j,lift))
                    penalty += 1.3+(off-lift)*.00048
                    assign[a] = j,lift
                else:
                    assign[d] = i,p.off
                    key = tuple(assign)
                    value = cost+penalty+.018*(d-1.5)**2
                    if key not in options or value < options[key][0]:
                        options[key] = (value, key, (parent,i,d,trims))
        if not options:
            occupied = [presses[j] if j>=0 else None for j,_ in queue[0][1]]
            raise ValueError(f"No fingering at {p.on/RATE}: {p} after {occupied}")
        queue = sorted(options.values())[:width]
    digits = [None]*len(presses)
    route = queue[0][2]
    while route:
        route,i,d,trims = route
        digits[i] = d
        for j,lift in trims:
            q = presses[j]
            q.off = min(q.off,lift)
            ev = events[q.attacks[-1]]
            ev[3] = min(ev[3],lift)
    # Put the shorter-fret-side finger farther behind the wire. In a
    # shift across a trill the index may land on either side of the
    # middle finger in string number, but not in longitudinal order.
    pairs=[]
    for j,p in enumerate(presses):
        for i in range(max(0,j-8),j):
            q=presses[i]
            if (p.fret==q.fret and p.wire!=q.wire and
                    max(p.on,q.on)<=min(p.off,q.off)+2000 and
                    digits[j]!=digits[i]):
                a,b=(p,q) if digits[j]<digits[i] else (q,p)
                # When reaching across the whole neck the distal link
                # of the nearer finger passes beside the far one's
                # proximal shaft. Reserve room there as well as at the pads.
                pairs.append((a,b,15. if abs(a.wire-b.wire)>3 else 13.))
    # A long bass can be shared by two successive grips. Place its
    # neighbours as a group in the available fret space.
    for a,b,_ in pairs:
        a.place(3.8)
        b.place(3.8)
    for _ in range(3):
        for a,b,gap in pairs:
            # Keep useful leverage over the previous crown even when
            # several digits have to share one fret space. This is the
            # same reach limit as a landing onto a pinned afterlength.
            bound=.68*(reach(a.fret-1)-reach(a.fret))
            a.place(min(bound,max(a.inset,b.inset+gap)))
    seats = []
    for p,d in zip(presses,digits):
        seats.append([p.on,p.off,p.wire,p.fret,d+1,p.inset])
    return seats


def wrist_path(seats, events, samples, extended=False):
    """Find a smooth common palm path for each hand.

    Penalise squared acceleration and excess stretch. Contact positions
    stay fixed in instrument space as the palm shifts. The browser checks
    the joint solution at the contact times, between these waypoints.
    """
    import numpy as np
    from scipy.linalg import solveh_banded

    step = 960
    n = samples//step+2
    # Relative to the center of the original six lanes. Extra courses
    # extend the bass side. The board tapers toward the nut.
    mid = .5 if extended else 2.5
    def offset(x):
        return (2.5-mid)*(11.7+2.9*x/LENGTH)

    def fit(aim, weights, lo, hi, penalty):
        # (W + lambda * D2' D2) x = W x_aim, plus unilateral springs at
        # the reach boundaries. No need to build the dense matrix.
        band = np.zeros((3,n))
        band[0] = 6*penalty
        band[0,[0,1,-2,-1]] = penalty*np.array([1,5,5,1])
        band[1,:-1] = -4*penalty
        band[1,[0,-2]] = -2*penalty
        band[2,:-2] = penalty
        # Clamp the end slopes so a rest doesn't fling the wrist away.
        band[0,[0,1,-2,-1]] += penalty
        band[1,[0,-2]] -= penalty
        x = np.zeros(n)
        bound = x.copy()
        active = np.zeros(n,dtype=bool)
        for _ in range(32):
            k = active*5000
            lhs = band.copy()
            lhs[0] += weights + k
            x = solveh_banded(lhs,aim+k*bound,lower=True)
            update = (x < lo) | (x > hi)
            next_bound = np.where(x < lo,lo,hi)
            if np.array_equal(update,active) and np.array_equal(next_bound[active],bound[active]):
                break
            active,bound = update,next_bound
        return x

    w = np.zeros(n)
    x,y,turn,leverage = np.zeros((4,n))
    outside = np.zeros((2,n),dtype=bool)
    lo,hi = np.full(n,-700.),np.full(n,-200.)
    for start,end,s,f,d,inset in seats:
        hit = slice(start//step,1+(end+step-1)//step)
        if s in (0,5):
            outside[s//5,hit] = True
        px,py = position(s,f,inset)
        w[hit] += 1
        x[hit] += px-HOME[d-1]
        desired = 54. + py - (5. if d == 4 else 0.)
        y[hit] += desired+offset(px)
        # Roll toward a low string instead of straightening one digit
        # to the limit. Knuckles at the outside have the longer lever.
        turn[hit] += MCP[d-1]*(desired-54.)
        leverage[hit] += MCP[d-1]**2
        low = px-MCP[d-1]-SPREAD[d-1]
        high = px-MCP[d-1]+SPREAD[d-1]
        lo[hit] = np.maximum(lo[hit],low)
        hi[hit] = np.minimum(hi[hit],high)
    left = fit(x,w,lo,hi,58.)
    # A full-width grip leaves no room to unwind early for the next
    # shift. Keep at least the static rotation of the occupied knuckles
    # until one outer course is free. Smooth the approach and recovery.
    weight = leverage/900+.22
    angle = np.clip(turn/np.maximum(leverage,1.),-.55,.55)
    wide = outside.all(axis=0)
    lower = np.where(wide & (angle>0),angle,-.55)
    upper = np.where(wide & (angle<0),angle,.55)
    turn = fit(turn/900,weight,lower,upper,48.)
    # Keep the distal tip over the crown and the heel clear of the edge.
    # Upper and lower bounds constrain the curl at the two IP joints.
    low_y = np.maximum(38+29*np.sin(turn),41-28*np.sin(turn))+offset(left)
    high_y = 73.+offset(left)
    for start,end,s,f,d,inset in seats:
        hit = slice(start//step,1+(end+step-1)//step)
        px,py = position(s,f,inset)
        dx = px-left[hit]-MCP[d-1]*np.cos(turn[hit])
        z2 = dx**2 + ((24,29,26,22)[d-1]-7.5)**2
        line = py+offset(px)-MCP[d-1]*np.sin(turn[hit])-(0,2,1,-3)[d-1]
        r = (87.,94.,89.,73.)[d-1]
        lower = line + np.sqrt(np.maximum(0,(44.,48.,45.,37.)[d-1]**2-z2))
        upper = line + np.sqrt(np.maximum(0,r**2-z2))
        low_y[hit] = np.maximum(low_y[hit],lower)
        high_y[hit] = np.minimum(high_y[hit],upper)
    across = fit(y,w,np.minimum(low_y,high_y),high_y,52.)
    w.fill(0)
    x.fill(0)
    y.fill(0)
    for t,s,_,_,_,point,d,slur,*_ in events:
        if slur:
            continue
        px = point - (8,1,-2,-5)[d]
        side = ((s if s<6 else 5-s)-mid)*(11.7-px*2.9/LENGTH)
        hit = slice((t-1250)//step,1+(t+1100)//step)
        x[hit] += px
        y[hit] += side - (12.,26.,37.,43.)[d]
        w[hit] += 1
    right = fit(x,w,48.,160.,175.)
    roll = fit(y,w,-51.,-18.+offset(-95),140.)
    return dict(step=step,knots=np.round(np.stack([left,across,right,roll,turn],axis=1),4).tolist())


def hand_card():
    path = Path(__file__).resolve().parents[3] / "data/anatomy/human/hand.json"
    return json.loads(path.read_text(encoding="utf-8"))


def anatomy(hand=None):
    """Pack the shared hand in fs_biomech::digit order, SI throughout."""
    if hand is None:
        hand = hand_card()
    callus = hand["callus_m"]
    cards = []
    for digit in hand["digits"]:
        nail = digit["nail_mm"]
        dims = (digit["link_mm"] + digit["mass_g"] + digit["deep_mm"] +
                digit["superficial_mm"] + [nail[k] for k in ("span", "overlap", "width", "thickness")])
        left = callus["left_thumb" if digit["name"] == "thumb" else "left_finger"]
        cards.append([v/1000 for v in dims] + [hand["nail_modulus_Pa"], digit["pad_mm"]/1000,
                     left, callus["right"], hand["friction"]])
    return cards
