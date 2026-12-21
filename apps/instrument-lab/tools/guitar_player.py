"""Scarlatti K.146 in sounding pitch. Performance map and choices in guitar-k146.md.
Each line is one three-beat cell. Adjacent two-digit pitches share an attack.
A tilde asks for a left-hand slur.
The clock is written separately for the two statements of each strain.
"""
from pathlib import Path
from csv import DictReader
from guitar_hands import arrange, anatomy, wrist_path

OPEN = (38,45,50,55,59,64)
# Retain the dropped sixth for this particular score. Additional basses
# in the re-entrant Yepes tuning, numbered 7, 8, 9, 10 from the sixth out.
EXTRA = (36,46,44,42)
DURATION = 195.96
SCORE = Path(__file__).resolve().parents[3] / "data/instruments/phrases/guitar-k146.tsv"


def readings():
    """Two clocks per strain, in ms. Each group has its own time.
    Times of small notes inside a turn belong to the turn. They must not
    move with a tempo change further down the line.
    """
    with SCORE.open(encoding="utf-8", newline="") as sheet:
        rows = list(DictReader(sheet, delimiter="\t"))
    for strain in "AB":
        lines = [row for row in rows if row["id"].startswith(strain)]
        for clock in ["first_ms", "return_ms"]:
            bars = []
            for i,row in enumerate(lines, 1):
                notes = row["pitches"].split()
                times = [int(t)/1000 for t in row[clock].split()]
                if row["id"] != f"{strain}{i:02}" or len(notes) != len(times):
                    raise ValueError(f"Bad transcription at {strain}{i:02}")
                bars.append((times, notes, row["gesture"]))
            yield bars


# Right hand, depth in mm and wrist station in mm. The fingertip
# lands about 41 mm to the saddle side of the wrist reference.
# Separate readings at the repeats. Interpolate between the indicated bars.
SHADE = [
 [(1,1.34,119),(3,1.13,142),(5,1.18,130),(7,1.4,108),(9,1.28,126),(12,1.45,112),
  (14,.98,160),(15,.88,158),(16,1.45,102),(18,1.22,130),(20,1.43,106),(23,.93,151),
  (24,1.35,115),(26,1.18,133),(27,.99,149),(28,1.46,103),(30,1.31,111),(31,1.42,112),(34,1.00,159)],
 [(1,1.10,152),(3,1.39,111),(5,1.29,122),(7,1.2,132),(9,1.3,114),(12,1.29,138),
  (15,.85,164),(16,1.22,140),(18,1.41,114),(20,1.31,115),(23,1.06,159),
  (24,1.32,119),(26,1.12,137),(27,.94,155),(28,1.4,112),(31,1.47,106),(34,.91,159)],
 [(1,1.38,113),(3,1.21,122),(5,1.27,130),(7,1.18,146),(9,1.31,121),(11,1.24,115),
  (13,1.36,120),(16,.99,154),(17,.9,157),(18,1.35,121),(20,1.29,133),(22,1.32,121),
  (25,.97,155),(26,1.53,99),(29,.99,148),(30,1.39,116),(33,1.38,107),(36,.96,158)],
 [(1,1.24,132),(3,1.44,104),(5,1.22,136),(7,1.34,112),(10,1.23,130),(11,1.3,121),
  (13,1.21,135),(16,1.0,155),(17,.84,158),(18,1.28,134),(20,1.4,109),(22,1.31,116),
  (25,.95,158),(26,1.46,112),(29,1.09,139),(30,1.5,101),(33,1.36,117),(36,1.04,148)]
]

# Strings, as on a guitarist's part (treble = 1). One entry per
# attack group. These are playing decisions. In particular the octave
# is often crossed with a different string, even when the next note
# would fit under the same finger. The four-note slurs have a single
# stopping string. Each reading can choose another position on return.
G_TURN = "432 1 2 31 2 1 31"
D_TURN = "543 2 3 42 3 2 42"
G_FALL = "4 1 2 2 3 4 4 5 6"
D_FALL = "5 2 3 4 4 5 5 6 6"
D_LEAP = "43 1 2 3 4 4 5 6 6"
A_SHAKE = "3 3 3 3 2 2 2 2 2 2 2 2"
D_SHAKE = "5 5 5 5 4 4 4 4 4 4 4 4"
A_PASSAGE = "3 2 1 1 42 2 1 2 52 2 3 1"
B_PASSAGE = "4 3 1 1 31 1 2 2 42 2 3 1"
LOW_STEP = "5 5 5 5 5 5 5 5 4 4 4 4"
MIDDLE_STEP = "4 4 4 4 4 4 4 4 3 3 3 3"
HIGH_STEP = "3 3 3 3 3 3 3 3 2 2 2 2"
POSITIONS = [
    [
        G_TURN, G_FALL, G_TURN, "31 1 2 3 2 3 4 5 6",
        "32 31 32 41 32 1", D_LEAP, D_TURN, D_FALL,
        "43 42 32 41 32 41", "32 31 21 31 21 21", "21 31 31 31 21 32",
        "31 21 21 21 31 31", "31 32 31 31 42 42", "42 51 51 51 61 52",
        "52 2 2 62 2 53",
        A_SHAKE, "521 21 21", A_SHAKE, "521 21 21", A_SHAKE, "521 21 21",
        "21 21 1 1 1 1", "21",
        LOW_STEP, "4 4 4 4 3 3 3 3 2 2 2 2", A_PASSAGE,
        "6 2 2 3 3 4 4 4 4 6 5 4",
        LOW_STEP, "4 4 4 4 3 3 3 3 2 2 2 2", A_PASSAGE,
        "62 6 5 4 1 1 1 2 3 1 2 3", "64 6 5 4 2 1 2 3 4 2 3 4",
        "64 6 5 4 3 2 3 4 5 3 4 5", "6",
    ], [
        D_TURN, D_FALL, D_TURN, "42 1 2 3 4 4 5 6 6", "42 43 42 42 53 53",
        "5 1 1 2 3 3 4 5 5", "431 2 1 3 1 2 21", "3 1 1 2 3 3 4 5 5",
        "51 43 42 53 53 54", "6 1 2 2 3 4 4 5 6",
        "54 63 54 53 54 52", "43 52 43 42 32 43", "42 42 53 42 43 53",
        "42 43 43 43 42 43", "52 54 43 53 53 54", "63 62 62 62 53 63",
        "64 4 4 4 4 54 4 64",
        D_SHAKE, "643 43 43", D_SHAKE, "632 43 43", D_SHAKE, "632 32 43",
        "32 43 3 3 3 3", "43",
        MIDDLE_STEP, HIGH_STEP, B_PASSAGE, "6 1 1 2 2 2 2 3 3 5 4 3",
        MIDDLE_STEP, HIGH_STEP, B_PASSAGE,
        "61 5 4 3 1 1 2 3 2 1 2 2", "63 5 4 3 2 1 2 2 3 2 2 3",
        "64 5 4 3 4 2 3 4 5 3 4 5", "6",
    ],
]

# How far the notes within a grip are separated, in ms per neighbour.
# Negative spreads lead with the melody. A stopped bass can join it
# later without interrupting its turn. The two strains are played twice.
TURN_SPREAD = [
    {1:-18, 3:-9, 7:4},
    {1:-15, 3:-6, 7:1},
    {1:6, 3:1, 7:-11},
    {1:2, 3:5, 7:-14},
]
# The outside fingers lean into a turn. The index gives way under the
# melody but comes forward when it takes an alternating note itself.
# Each pair is travel relative to the phrase and the fraction of the
# usual angle from the normal. These are playing choices for p i m a.
TURN_TOUCH = [(.82,1.), (.66,1.), (1.18,.68), (1.45,.38)]
# Duration of upper dyads relative to available space, with the thumb
# independent. A quick release at the head of a reply makes space for
# the second voice. Third occurrence carries straight into the cadence.
ANSWERS = [
    [(.50,.58,.54), (.54,.61,.60), (.79,.83,.94)],
    [(.66,.54,.58), (.74,.59,.51), (.67,.88,.92)],
    [(.58,.68,.72), (.69,.76,.61), (.73,.78,.86)],
    [(.53,.57,.66), (.55,.66,.54), (.72,.82,.90)],
]
# Each pair of motions in the dance has a different weight. These
# change finger travel only. The string and the nail decide the force.
PAIRS = [
    (1.03, 1.18, .93, 1.09, .96, 1.14),
    (1.14, .95, 1.03, .98, 1.16, .94),
    (1.15, .90, .96, 1.11, .99, .88),
    (.97, 1.06, .92, 1.04, 1.16, .93),
    (1.12, .91, 1.09, .95, .89, .95),
    (1.02, .98, 1.00, .93, .87, .78),
]


def right_hand(take, bar, phase):
    """Depth and hand station, linearly traversed between marked beats."""
    curve = SHADE[take]
    u = bar + phase
    for (l,d,x), (r,e,y) in zip(curve, curve[1:]):
        if l <= u < r:
            q = (u-l)/(r-l)
            return d + (e-d)*q, x + (y-x)*q - 41
    return curve[-1][1], curve[-1][2] - 41


# Right hand comes to rest on its outer edge. Dwell before stopping is
# an interpretation of the eight breaks in this performance. In each
# return the hand rolls down at a different station along the string.
# Wait to lift the left hand until the right has made contact.
STILL = {"pause": (.89,.90,.87,.84), "close": (.2,.225,.34,.18)}
# At both A cadences land between the fifth and sixth partial nodes
# of open D (130 and 108.3 mm). Directly on a node the palm can leave
# that partial singing even with the string firmly under the hand.
# The final G stays fretted at V. Its 487 mm speaking length puts
# those nodes at 97 and 81 mm, so the hand comes closer to the saddle.
EDGE = {"pause": (103,111,101,114), "close": (121,122,105,90)}


def articulation(take, bar, kind, i, low, gap, span):
    """Stroke depth multiplier, dwell (s) and spread of the right hand."""
    home = 0 if take < 2 else 2
    if kind == "turn":
        if i == 0:
            return (.91 if low else 1.22), (.41 if low else .175), TURN_SPREAD[take][bar]
        if i < 5:
            if low or i == 3 and bar == 7 and home:
                return .72, .48, 5
            return (.86,1.03,.73,.92)[i-1], (.099,.174,.117,.176)[i-1], 5
        if i == 5:
            return (.84 if low else 1.10), gap * (.87,.94,.78,.89)[take], 2
        dwell = (.94,.89,.85,.92) if low else (.65,.56,.63,.58)
        return (.81 if low else 1.14), gap * dwell[take], (-3,3,1,-4)[take]
    if kind == "fall":
        arc = (1.24,1.04,.99,1.03,.93,1.04,.97,1.09,1.21)
        hold = (.35 if i<4 else .41) if i<8 else gap*(.42,.38,.48,.44)[take]
        return arc[i]*(.84 if low else 1), hold, 2
    if kind in ("pairs","retreat"):
        row = bar - (9+home)
        if row < 0:
            row = 0 if bar == 5 else 3
        weight = PAIRS[row][i]
        shape = (.92,.71,.88,.69,.78,.61) if row == 0 else (1.12,1.03,.97,1.05,.95,.91)
        duty = 1.05 if low and row in [0,1,2] else shape[i]
        # Voice the descending line out of the sixths.
        if low:
            weight = (.80,.87,.90,.96,1.00,1.09)[row]
        spread = ((2,-3,0,4,-1,2),(-1,1,4,-2,0,3))[(take+row)%2][i]
        return weight, gap*duty, spread
    if kind == "cadence":
        if i == 0:
            return (.91 if low else 1.09), (.45 if low else gap), 3
        if i == (5 if home else 3):
            return .97, gap*(1.46 if low else .96), 5
        return .91, min(.22,gap), 1
    if kind == "climb":
        # Leave the right hand free to get across the strings. Lift
        # the stopping finger in advance of each change of position.
        row = bar-(16+home)
        crest = (1.10,.96,1.12) if row in (0,2) else (.99,1.13,1.17)
        return crest[i//4], (gap*.72 if i%4==3 else gap), 0
    if kind == "calls":
        answer = (bar-17-home)//2
        weight = [(1.21,1.00,.91), (1.12,1.11,.85), (1.17,1.06,1.04)][answer][i]
        spread = [(5,1,3),(2,-1,1),(7,3,0)][answer][i]
        if low and i == 0:
            return 1.11, span*(.66,.77,.84)[answer], spread
        return weight*(.91 if low else 1), gap*ANSWERS[take][answer][i], spread
    if kind == "hold":
        if low and i == 1:
            return .99, span-gap, 75 if take == 3 else (24,41,14)[take]
        return (1 if i == 0 else 1.18), gap, 1
    if kind == "pause":
        return (.99 if low else 1.11), STILL[kind][take]+.042, (5,-3,8,1)[take]
    if kind == "scale":
        # Carry the two lower notes against the falling scale.
        leading = bar == 27+home
        if leading and i == 0:
            return 1.21, span*.58, 0
        if low:
            return 1.04, span*(.24 if i==4 else .29), 5
        return (1.18 if i in [2,4,8] else .99), gap*(1 if i%2==0 else 1.08), 0
    if kind == "cascade":
        arc = (1.16,.93,.90,.98,1.13,1.05,.94,.92,1.05,.98,.94,.88)
        return (1.27 if low else arc[i]), min(.44,3.75*gap), (2,5,10)[bar-31-home]
    if kind == "close":
        return 1.29, STILL[kind][take]+.042, 0
    raise ValueError(kind)


def grip(strings, when, last):
    """P, i, m, a in order across a grip. Alternate fingers on runs.
    An open bass under upper voices is the thumb's responsibility.
    """
    if len(strings) == 3:
        return [0,1,2] if strings[-1] < 5 else [0,2,3]
    if len(strings) == 2:
        return [0,1 if strings[-1] <= 3 else 2] if strings[0] <= 2 else [1,2 if strings[-1] == 4 else 3]
    s = strings[0]
    choices = [(0,1), (0,1), (0,1,2), (1,2,0), (2,1,3), (2,3,1)][s]
    return [next((f for f in choices if when-last[f] > .139), choices[0])]


def settle(events):
    """Stop expired voices, fingers that must move and strings reused by
    another stroke. Slurs have an exact handover, never a gap.
    """
    ringing, previous = {}, {}
    for ev in events:
        t,s,f = ev[:3]
        slur = ev[7]
        if s in previous:
            prior = previous[s]
            # Allow the former pad to roll clear and the new nail to
            # prepare before this attack on the same string.
            prior[3] = t if slur else min(prior[3], t - 1330)
        elif slur:
            raise ValueError(f"Orphan slur at {t}")
        previous[s] = ev
        ringing.pop(s,None)
        reach = lambda n: .65 * 2**(-n/12)
        for wire, prior in list(ringing.items()):
            p = prior[2]
            if f and p and abs(reach(f)-reach(p)) > .105:
                prior[3] = min(prior[3], t - 1632)
            if prior[3] <= t:
                del ringing[wire]
        ringing[s] = ev
        if any(q[0] >= q[3] for q in ringing.values()):
            raise ValueError(f"Impossible stop at {t}")
    return events


def performance(extended=False):
    tuning = OPEN + EXTRA if extended else OPEN
    events, bars, covers = [], [], []
    last = [-1.] * 4
    for take, strain in enumerate(readings()):
        for j,(attacks,groups,kind) in enumerate(strain):
            start = attacks[0]
            length = strain[j+1][0][0]-start if j+1<len(strain) else 1.
            bars.append([round(start*48000), 'AB'[take//2]+str(1+take%2), j+1,kind])
            if kind in STILL:
                on = start + STILL[kind][take] - .02
                hold = .32 if kind=="pause" else .55
                if kind=="close" and take==3:
                    hold = DURATION-on+.5
                covers.append([round(on*48000),round(hold*48000),EDGE[kind][take]])
            grips = POSITIONS[take//2][j].split()
            if len(grips)!=len(groups):
                raise ValueError(f"Wrong number of grips at bar {j+1}")
            for i,(token,when,grip_id) in enumerate(zip(groups,attacks,grips)):
                depth, point = right_hand(take,j+1,(when-start)/length)
                if kind=="turn" and i==6:
                    # Leave the wrist free to swing towards the sound hole
                    # for the answer. Retain room to return for the descent.
                    point += (32,24,20,26)[take]
                gap = (attacks[i+1] if i+1<len(attacks) else start+length)-when
                raw = token.lstrip("~")
                pitches = [int(raw[k:k+2]) for k in range(0,len(raw),2)]
                strings = [6-int(wire) for wire in grip_id]
                if len(strings)!=len(pitches) or sorted(set(strings))!=strings:
                    raise ValueError((when,token,strings))
                fingers = grip(strings,when,last)
                # Free the dropped D to ring under the arpeggio. The
                # index takes the sixth, leaving p poised over string 10.
                fan = extended and take<2 and 30<=j<=32
                if fan and i<4:
                    if i==1:
                        strings[0] = 9
                    fingers = ([1,2],[0],[1],[2])[i]
                if extended and take>=2 and j==15 and i==4:
                    # Keep the bass descent in its octave on the seventh.
                    strings[0], pitches[0], fingers[0] = 6, 36, 0
                slur = token.startswith("~")
                if slur and (len(strings)!=1 or events[-1][1]!=strings[0]):
                    raise ValueError(f"Broken slur at {when}")
                for k,(s,n,finger) in enumerate(zip(strings,pitches,fingers)):
                    f = n-tuning[s]
                    if not 0<=f<=18:
                        raise ValueError((when,n,s,f))
                    low = k<len(strings)-1
                    weight, hold, spread = articulation(take,j+1,kind,i,low,gap,length)
                    if kind=="turn" and (low or finger!=1):
                        weight *= TURN_TOUCH[finger][0]
                    if fan and i==0 and low:
                        hold = .90*length
                    t = when - (len(strings)-1-k)*spread*.001
                    if slur:
                        finger = events[-1][6]
                    else:
                        last[finger] = t
                    touch = point + (8,1,-2,-5)[finger]
                    events.append([round(t*48000),s,f,round((t+hold)*48000),
                                   round(depth*weight,3),round(touch,2),
                                   finger,int(slur),len(bars)-1])
    events = settle(sorted(events))
    seats = arrange(events)
    # Mark the fingering in both statements. In A15 the index is still
    # holding low E. Bring the ring finger to C sharp, leaving the
    # middle finger room to approach A on the next string. In B29 bring
    # the bass G nearer its wire as the high A is released across it.
    for e in events:
        _,section,bar,_ = bars[e[8]]
        if section[0]=="A" and bar==15 and e[1:3]==[0,2]:
            _,cs,a = seats[e[9]:e[9]+3]
            if cs[2:4]!=[4,2] or a[2:4]!=[3,2]:
                raise ValueError("Expected the C sharp and A stops after low E")
            cs[4:], a[4:] = [3,3.8], [2,16.8]
        if section[0]=="B" and bar==29 and e[1:3]==[0,5]:
            seats[e[9]][5] = 13.5
    for e in events:
        if bars[e[8]][3]=="turn":
            e.append(TURN_TOUCH[e[6]][1])
    if not all(t<end for t,_,_,end,*_ in events):
        raise ValueError("A finger would have to lift before the attack")
    samples = round(48000*DURATION)
    # Keep the last grip under the resting hand. Opening the length
    # immediately after the low G can set it ringing again.
    for seat in seats:
        if seat[0] <= covers[-1][0] < seat[1]:
            seat[1] = samples
    return dict(bars=bars,events=events,seats=seats,samples=samples,tuning=tuning,digits=anatomy(),covers=covers,
                wrist=wrist_path(seats,events,samples,extended))
