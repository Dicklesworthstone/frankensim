"""Scarlatti K.146 in sounding pitch. Performance map and choices in guitar-k146.md.
Each line is one three-beat cell. Adjacent two-digit pitches share an attack.
A tilde asks for a left-hand slur.
The clock is written separately for the two statements of each strain.
"""
from pathlib import Path
from csv import DictReader
from guitar_hands import arrange, anatomy, hand_card, occupations, reach, wrist_path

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
G_TURN = "432 2 2 3 2 31 42"
D_TURN = "543 2 3 4 3 42 42"
G_FALL = "4 1 2 3 4 3 4 5 6"
D_FALL = "5 2 3 4 5 4 5 6 6"
D_LEAP = "43 1 2 3 4 4 5 6 6"
A_SHAKE = "3 3 3 3 2 2 2 2 2 2 2 2"
D_SHAKE = "5 5 5 5 4 4 4 4 4 4 4 4"
A_PASSAGE = "3 2 1 1 42 2 1 2 52 2 3 1"
B_PASSAGE = "4 3 1 1 41 1 2 2 42 2 3 1"
LOW_STEP = "5 5 5 5 5 5 5 5 4 4 4 4"
MIDDLE_STEP = "4 4 4 4 4 4 4 4 3 3 3 3"
HIGH_STEP = "3 3 3 3 3 3 3 3 3 2 3 2"
POSITIONS = [
    [
        G_TURN, G_FALL, G_TURN, "31 1 2 3 4 3 4 5 6",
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
        "5 1 2 3 4 4 5 6 5", "321 1 1 2 1 1 21", "4 1 2 3 4 4 5 6 5",
        "51 43 42 53 53 54", "6 1 2 3 4 3 4 5 6",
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
    {1:-13, 3:-7, 7:4},
    {1:-15, 3:-5, 7:1},
    {1:6, 3:1, 7:-11},
    {1:2, 3:5, 7:-14},
]
# The outside fingers lean into a turn. The index gives way under the
# melody but comes forward when it takes an alternating note itself.
# Each pair is travel relative to the phrase and the fraction of the
# usual angle from the normal. These are playing choices for p i m a.
TURN_TOUCH = [(.82,1.), (.66,1.), (1.18,.68), (1.45,.38)]
# Dwell as a fraction of the beat. The upper replies in A die away
# between strokes. The lower pairs in B carry through the next shift.
ANSWERS = [
    [(.58,.55,.70), (.64,.78,.69), (.57,.80,.70)],
    [(.64,.50,.68), (.73,.42,.63), (.77,.82,.59)],
    [(.80,.84,.78), (.85,.75,.79), (.86,.87,.83)],
    [(.80,.78,.82), (.86,.79,.72), (.82,.85,.79)],
]
# Three groups of four notes lead into each answer. Give the pluck,
# first tap, lateral pull and returning tap their own effort relative
# to the phrase. On the plain strings hold back the middle finger on
# G sharp and lean into the D. On the wound strings carry the last tap
# of the middle group through the crossing. Each row is a statement.
CLIMB_TOUCH = [
    [(1.16,.79,.70,.91), (1.22,1.46,1.14,1.38), (1.13,1.39,.92,1.28)],
    [(1.02,.81,.75,.96), (1.09,1.42,1.02,1.47), (1.23,1.49,1.03,1.36)],
    [(1.20,1.31,.91,1.16), (1.18,1.32,1.12,1.46), (1.05,.98,.89,1.29)],
    [(1.04,1.17,.83,1.10), (1.13,1.39,1.21,1.55), (1.11,1.04,.82,1.20)],
]
# Top note, right-hand depth at the leap relative to the phrase and
# plucking station in mm. An octave leap need not be an accent.
DESCENTS = [
    (("G",1.25,72),("B",1.35,82),("F#",1.70,85),("D",1.42,80)),
    (("G",1.83,84),("B",1.21,64),("F#",1.72,101),("D",1.12,99)),
    (("D",1.21,89),("F#",1.49,90),("A",.76,77),("A",.63,77),("G",1.20,76)),
    (("D",.90,94),("F#",1.45,88),("A",.91,77),("A",.96,77),("G",1.20,85)),
]
# The answers to the little four-note slurs. Each row gives three
# travels for the melody, three for the accompanying line, then the
# thumb stroke on the bass. Multipliers on the wrist's depth in mm.
# A1 leans on the inside voice in the third reply. On the return,
# delay the weight of the second until its middle pair. Turn the hand
# out in B, letting the lower member of the pair lead on the wound D.
REPLY_TOUCH = [
    [((1.92,1.47,1.04),(1.31,.96,.75),.41),
     ((1.48,1.51,.99),(1.68,1.10,.82),.45),
     ((1.69,1.18,1.57),(2.01,1.48,1.25),.46)],
    [((1.93,1.53,.98),(1.28,1.03,.70),.48),
     ((1.04,1.96,1.08),(1.33,1.20,.76),.45),
     ((1.48,1.21,1.59),(1.85,1.47,1.29),.48)],
    [((.65,.78,.81),(.93,.75,.69),.52),
     ((1.20,.55,.61),(.75,.72,.55),.78),
     ((1.37,1.10,.64),(.67,.69,.82),.75)],
    [((.61,.82,.93),(.86,.73,.73),.51),
     ((1.12,.62,.74),(.81,.74,.69),.68),
     ((1.22,1.04,.56),(.77,.67,.88),.82)],
]
# Starts in ms from each beat, melody first in the table. The bass
# has its own attack. In the second A at 73.31 let the thumb lead,
# then take the upper pair together. At 73.78 bring that pair out.
REPLIES = [
    [((14,2,-7),(3,-1),(7,0)), ((6,3,-3),(11,4),(6,-5)), ((10,9,-4),(8,7),(13,1))],
    [((8,1,-4),(5,3),(8,2)), ((35,33,-6),(10,1),(8,0)), ((9,4,-7),(5,-4),(10,1))],
    [((12,1,-6),(3,5),(5,3)), ((4,5,-2),(3,6),(4,1)), ((8,7,-4),(3,4),(7,1))],
    [((10,4,-6),(1,3),(5,-3)), ((4,8,-3),(7,0),(1,6)), ((10,6,0),(5,4),(8,3))],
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
STILL = {"pause": (.89,.90,.87,.84), "close": (.32,.335,.428,.305)}
# At both A cadences land between the fifth and sixth partial nodes
# of open D (130 and 108.3 mm). Directly on a node the palm can leave
# that partial singing even with the string firmly under the hand.
# The final G stays fretted at V. Its 487 mm speaking length puts
# those nodes at 97 and 81 mm, so the hand comes closer to the saddle.
EDGE = {"pause": (103,111,101,114), "close": (121,122,105,90)}


def pair_row(take,bar):
    if bar==5:
        return 0
    if bar==9 and take>=2:
        return 3
    return bar-(9 if take<2 else 11)


def descent(take,bar,i,low,d,gap,ts):
    """Let the upper strings sing through the descent. The next stop,
    replant or shift can shorten a note. Numbers specify the player's
    travel and nail approach, never the resulting pressure or spectrum.
    """
    top,leap,place=DESCENTS[take][bar//2-1]
    hold=.35 if i<4 else .41
    if i==6:
        hold=ts[8]-ts[6]+.062
    if i==7:
        hold=ts[8]-ts[7]+.13
    if i==8:
        hold=gap*(.42,.38,.48,.44)[take]
    if top in ("G","D"):
        # Drop from IV to open III (V to IV in D). Both occurrences
        # of the repeated pitch can sound together on different wires.
        hold=(ts[4]-ts[0],ts[8]-ts[1]+(.10,.07,.053,.067)[take],
              ts[7]-ts[2]-.06 if top=="G" else ts[8]-ts[2]+.017,
              ts[5]-ts[3],ts[6]-ts[4],ts[8]-ts[5]+(.113 if top=="G" else .039),
              .32,.26,hold)[i]
        angle=(.77,.70,.71,.79,.72,.81,.76,.84,.90)[i]
    if top=="G":
        w=(1.41 if take<2 else .93,leap,1.54 if take<2 else 1.13,
           1.35,1.25,1.24,.45,.99,1.16)[i]
        x=place+(8,1,-2,-5)[d]-4*min(i,5)
        if i>=6:
            x=(42,53,47,39)[take]+(6,0,-2,-5)[d]-2*(i-6)
        if i in (1,6):
            angle=.50 if i==1 else .64
        if take<2 and bar==2 and i==8:
            # The thumb has to leave the bass to turn onto the edge.
            w,angle=((.93,.93),(.84,.87))[take]
    elif top=="B":
        # Two upper voices in VII. Let the lower G yield to the high one.
        w=(.78 if low else 1.72,leap,1.36,1.28,.87,1.15,.84,1.05,1.01)[i]
        if 1<=i<=3:
            hold=ts[8]-ts[i]-(.092,.13,.06)[i-1]
        x=place+(8,1,-2,-5)[d]-5*min(i,7)
        angle=.72 if i<6 else .90
    elif top=="A":
        # The E on II carries the inner line. Roll lightly across C.
        w=(1.03 if bar==6 else 1.08,leap,1.62,.54,.61,.68,.82,.55,.98)[i]
        if i==0:
            hold=ts[6]-ts[0]
        elif i<=3:
            hold=ts[8]-ts[i]-.025
        elif i==5:
            hold=ts[6]-ts[5]+.016
        elif i==7:
            hold=.097
        x=place+(8,-8,20,-11,5,0,-9,-25,-16)[i]
        angle=.59 if bar==6 else .77
        if i==2:
            angle=.47
        if i>=6:
            angle=.90
    else:
        x=place+(11,0,-3,-6)[d]-4*min(4,max(0,i-1))
        if i>=6:
            x-=10
        if i==5:
            x,angle=place-7,.64
        if top=="D":
            w=(1.15 if take<2 else 1.30,leap,.99,.925,.775,.84,.835,.89,.98)[i]
        else:
            # In A6 the thumb barely brushes IV under the stopped A.
            # This is a different arrival from the solo D in A8.
            first=1.36 if take<2 else 1.26
            if low:
                first=(.24,.32,.53,.53)[take]
            w=(first,leap,1.12,1.07,.82 if take<2 else 1.04,.64,.87,.92,.90)[i]
            angle=.90 if low or i>=4 else .62
            if i==0 and low and take<2:
                hold=(.095,.124)[take]
            if i in (1,2,3):
                hold=ts[8]-ts[i]+(.06,.01,.03)[i-1]
            if i==1:
                x+=9
                angle=.44 if take<2 else .72
                if take<2:
                    hold=ts[7]-ts[i]+.041
            if i==5:
                angle=.64
                if take<2:
                    hold=.245
    return w,hold,x,angle


def approach(take,bar,kind,i,finger,s):
    """Offset of the wrist in mm and the fraction of the usual nail angle."""
    home = 0 if take<2 else 2
    if kind=="turn":
        if i==6 and take<2 and bar in (1,3):
            # Move toward the sound hole. Middle on II, index on IV.
            return (32,24)[take]+(58 if bar==1 else 49), .33 if finger==2 else .65
        if take<2 and bar in (1,3):
            # Start nearer the bridge. Turn the index into the string
            # for both inner Cs, the ring finger for the returning E.
            shift=((7,-24),(-21,4))[take][bar//2]
            angle=(1.,1.,.71,.33)[finger]
            if finger==1 and i in (3,5):
                angle=.65
            if finger==3 and i==5:
                angle=.38
            return shift,angle
        return ((32,24,20,26)[take] if i==6 else 0), TURN_TOUCH[finger][1]
    if kind in ("pairs","retreat","cadence"):
        row=pair_row(take,bar)
        if home:
            return (-6,-14,-5,-10,-17,-6,-10)[row], (.68,.79,.72,.58)[finger]
        return (9,18,12,5,13,17,6)[row], (.78,.9,.83,.69)[finger]
    if kind=="calls":
        row=(bar-17-home)//2
        if home:
            return (-18,-26,-21)[row], (1.04,.93,.90,.69)[finger]
        return (-6,-13,-5)[row], (1.04,.69,.54,.43)[finger]
    if kind=="climb" and bar in (16+home,18+home,20+home):
        # Turn the nail across the winding, then open the angle on II.
        return 0, ((.84,.72,.88) if home else (.94,.81,.92))[i//4]
    if kind=="climb" and bar in (25+home,29+home) and i==8:
        return 0,.65
    # A single 140 mm wrist station for the high E and D, with
    # progressively shorter approaches either side of the crossing.
    if home and kind=="scale" and bar in (28,32):
        if i==3:
            return 0,.45
        if i in (0,1,4,6):
            shift={0:13,1:28,4:25,6:10}[i]
            return shift,.64 if i>=4 and s>=4 else 1.
    if kind=="scale" and bar in (26+home,30+home) and i>=4 and s>=4:
        return 0,.64
    if kind=="cascade":
        return (11,21,24)[bar-31-home], (.91,.9,.82,.66)[finger]
    if kind=="close":
        return (0,.74) if not home else (18,.85)
    return 0,1.


def reply(take, bar, i, voice, gap):
    """Individual depth, dwell and start offset in a three-beat reply."""
    answer=(bar-(17 if take<2 else 19))//2
    melody,inside,thumb=REPLY_TOUCH[take][answer]
    offset=REPLIES[take][answer][i][voice]
    if voice==2:
        # Take back the open A with the release of the pair in
        # A19. In the third reply let it sound past the next beat.
        bass=((.69,.52,1.66),(.62,.56,1.10),(.57,.67,1.65),(.65,.63,1.63))
        return thumb, gap*bass[take][answer], offset
    duty=ANSWERS[take][answer][i]
    if voice and take<2 and answer==0:
        duty=(.78,.87,.54)[i]
    if take==2 and answer==1 and i==2:
        duty=.91
    return (inside if voice else melody)[i], gap*duty, offset


def articulation(take, bar, kind, i, voice, gap, span, attacks):
    """Stroke depth multiplier, dwell (s) and spread of the right hand.
    Count voices from the top. Only a thumb below two others has voice 2.
    """
    home = 0 if take < 2 else 2
    low = voice>0
    if kind == "turn":
        # Hold the C or G through the passing note, then take it again
        # under the final turn. In B7 the ring finger works on one wire.
        slurred = bar==7 and take>=2
        if take<2 and bar in (1,3):
            # D leads the roll onto B and G. Count the two turns of
            # each A separately, including the returns after the pause.
            k=2*take+bar//2
            if i==0:
                if voice==2:
                    return (.75,.68,.79,.69)[k],.55,TURN_SPREAD[take][bar]
                return (1.40,.62)[voice], (.41 if low else gap), TURN_SPREAD[take][bar]
            if i==3:
                return (.54,.50,.58,.46)[k],1.8*gap,5
            if i<5:
                weight,overlap={1:(1.11,.015),2:(1.24,.011),4:(1.23,.086)}[i]
                return weight,gap+overlap,5
            if i==5:
                if low:
                    return (.60,.56,.64,.51)[k],(.191,.151,.216,.136)[k],(7,6,4,7)[k]
                return 1.20,gap-.021,2
            # F sharp lifts well before A. Leave the lower finger on
            # VII until the hand actually needs IV for the descent.
            spread=(-3,3)[take]
            if low:
                return (.84,.86,.88,.80)[k],gap-.025,spread
            return (1.76 if bar==1 else 1.93),(.207,.174,.209,.182)[k],spread
        if i == 0:
            return (.91 if low else 1.22), (.41 if low else .175 if slurred else gap), TURN_SPREAD[take][bar]
        if i < 5:
            if slurred:
                if i==3:
                    return .72,.48,5
                return (.86,1.03,.73,.92)[i-1], (.099,.174,.117,.176)[i-1], 5
            # The index brushes the inner C (G in D major). Carry
            # the last D under the E instead of clipping it at the turn.
            return (.96,1.08,.70,1.07)[i-1], (gap+.015,gap+.011,1.8*gap,gap+.086)[i-1], 5
        if i == 5:
            if slurred:
                return 1.10, gap*(.78,.89)[take-2], 2
            if low:
                return .89, gap*(.53,.50,.46,.52)[take], 2
            return 1.035, gap*(.81,.86,.80,.83)[take], 2
        spread=(-3,3,1,-4)[take]
        if low:
            return (.81,gap*(.85,.92)[take-2],spread) if slurred else (.93,.62*gap,spread)
        if slurred:
            return 1.14, gap*(.63,.58)[take-2], spread
        return 1.09, gap*(.76,.67,.74,.69)[take], spread
    if kind in ("pairs","retreat"):
        row=pair_row(take,bar)
        # Give the two lines separate inflections. A tie in one voice
        # need not cross the next attack in the other.
        if low:
            weight=((.82,.73,.73,.70,.86,.68),(1.01,.72,.90,.78,.96,.83),
                    (.99,.86,.89,.93,1.10,1.01),(.96,1.06,.87,.92,1.03,.82),
                    (.88,1.02,1.14,1.09,1.06,.94),(1.19,1.05,1.14,1.14,1.19,1.02))[row][i]
            duty=(1.12,.81,1.19,.86,1.2,.75) if row==0 else (1.,.96,1.15,.86,1.04,.95)
        else:
            weight=PAIRS[row][i]*(.94 if row>1 else 1)
            duty=(.88,1.03,.85,1.06,.86,1.09) if row==0 else (1.12,1.03,.97,1.05,.95,.91)
        spread=((3,12,-3,9,1,10),(8,-5,5,2,3,5),(1,-4,8,-6,5,1),
                (4,-5,3,-1,5,1),(-7,1,4,3,2,5),(8,-3,3,5,1,6))[row][i]
        if take%2 and not (take==3 and bar==9):
            spread*= (.7,-1,.7,1,-.5,1.2)[i]
        if take==1 and bar==14:
            # Yield the thumb to the falling melody on the repeat.
            weight*=((1.,.95,.76,.80,.67,.70) if low else (.99,1.02,1.,1.09,1.13,1.16))[i]
        hold=gap*duty[i]
        if take>=2 and bar==9 and i==5 and not low:
            # Come off the F sharp on the half beat. Let the open A
            # sustain as the little finger reaches for the low G.
            hold=.12
        if take<2 and bar==9:
            # Release the lower voice in time to reposition the finger
            # ahead of the next grip, then bring the voices together.
            if i==3 and low:
                hold=.62*gap
            if i==4 and not low:
                hold=.68*gap
            if i==5:
                spread=2
        return weight, hold, spread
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
        if row in (0,2,4):
            group,stroke=divmod(i,4)
            effort=CLIMB_TOUCH[take][group][stroke]
            # The first two answers echo, the third gathers strength.
            phrase=((1.,.92,.93),(.94,.96,1.02),(.98,.94,1.),(1.,.93,1.03))
            return effort*phrase[take][row//2], gap*.72 if stroke==3 else gap, 0
        crest = (.99,1.13,1.17)
        accent = 1.18 if i==8 and row in (9,13) else 1.
        if home and bar in (27,31) and i>=8:
            # Keep F sharp on the third string as the second answers it.
            return (accent*crest[2]*(1.,.8,1.,.92)[i-8],
                    (.172,.13,.268,.19)[i-8],0)
        return accent*crest[i//4], (gap*.72 if i%4==3 else gap), 0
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
        depth=1.18 if i in [2,4,8] else .99
        if not leading:
            if i==0 and home:
                # C4 supports the falling high line on string one.
                depth*=.50
            if i==2:
                depth*=.81
            if home and i<2:
                return depth,(.26,.35)[i],0
            if home and i==3:
                depth*=1.32
        return depth, gap*(1 if i%2==0 else 1.08), 0
    if kind == "cascade":
        row=bar-31-home
        # Let the bottom note carry the roll. The upper notes come
        # off in groups of three, each with a shorter initial attack.
        arc=((1.11,1.07,.94)[row],1.,.86,.93,1.13,1.10,.81,.73,.81,.79,.81,.77)
        if low:
            depth,hold=(1.03,.95,.88)[row],span*(.59,.52,.49)[row]
        else:
            depth=arc[i]
            hold=min(.44,(3. if 0<i<4 else 3.75)*gap)
            if i>=6:
                hold=min(hold,(.165,.225,.28,.18,.21,.26)[i-6])
        spread=((11,5,12),(4,11,7),(5,2,7),(8,4,11))[take][row]
        return depth,hold,spread
    if kind == "close":
        # At the repeat, lay the right hand down before releasing G
        # at V. The last G stays under the little finger to the end.
        hold = STILL[kind][take] + (.086 if take == 2 else .042)
        return (1.46,1.33,1.,.82)[take], hold, 0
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


def settle(events, sustain=(), connected=()):
    """Stop expired voices, fingers that must move and strings reused by
    another stroke. Slurs have an exact handover, never a gap.
    """
    ringing, previous = {}, {}
    for i,ev in enumerate(events):
        t,s,f = ev[:3]
        slur = ev[7]
        if s in previous:
            prior = previous[s]
            # Allow the former pad to roll clear and the new nail to
            # prepare before this attack on the same string.
            # In the cross-string turns keep the stop planted. The
            # returning nail meets the last note while it is vibrating.
            repeat = ev[8] in connected and prior[8]==ev[8] and prior[2]==f
            prior[3] = t if slur or repeat else min(prior[3], t - 1330)
        elif slur:
            raise ValueError(f"Orphan slur at {t}")
        previous[s] = ev
        ringing.pop(s,None)
        for wire, index in list(ringing.items()):
            prior = events[index]
            p = prior[2]
            # Marked stretches go to the joint fingering search below.
            if f and p and index not in sustain and abs(reach(f)-reach(p)) > 105:
                prior[3] = min(prior[3], t - 1632)
            if prior[3] <= t:
                del ringing[wire]
        ringing[s] = i
        if any(events[k][0] >= events[k][3] for k in ringing.values()):
            raise ValueError(f"Impossible stop at {t}")
    return events


def preparations(events, bars):
    """Return a free finger to a ringing string.

    The left hand keeps its lower stop. Let the higher note overlap
    the answering stroke briefly, then take it with the soft pad.
    These are player choices in ms relative to the answer. B7 has
    the two slurred figures on one string instead. In the replies
    put the thumb back on V or VI, with room to reach the next note.
    """
    after = {"A1": {7:10}, "A2": {7:7},
             "B1": {1:12,3:7}, "B2": {1:10,3:14}}
    plants = []
    for bar,(_,section,number,kind) in enumerate(bars):
        if kind=="calls":
            i=next(i for i,e in enumerate(events) if e[8]==bar and e[6]==0)
            e=events[i]
            following=next(n for n in events[i+1:] if n[6]==0 and not n[7])
            # Leave 65 ms for the thumb to cross after withdrawing.
            hold=min(120,(following[0]-e[3])//48-65)
            if e[2] or e[1] not in (0,1) or hold<60:
                raise ValueError(f"Cannot take back the bass in {section} bar {number}")
            plants.append([i,hold*48,.51 if e[1]==1 else .85])
            continue
        if kind != "turn" or number not in after[section]:
            continue
        ids = [i for i,e in enumerate(events) if e[8]==bar]
        i = ids[3]
        e, answer = events[i], events[ids[4]]
        if e[2] or e[6]!=3 or answer[1]!=e[1]-1 or answer[6]==3:
            raise ValueError(f"Expected a free ring finger at {section} bar {number}")
        e[3] = answer[0] + 48*after[section][number]
        hold = 85
        if any(n[6]==3 and not n[7] and n[0]<e[3]+48*hold for n in events[i+1:]):
            raise ValueError(f"Ring finger still occupied at {section} bar {number}")
        plants.append([i, hold*48, 1.0])
    return plants


def apoyando(events, bars):
    """Carry each upper neighbour onto the string immediately below it.

    The first touch is brief. Leave time to cross back onto the open
    wire as the following note speaks. Stay longer after the return.
    Durations are the player's choices in ms, including both ramps.
    """
    # The first upper neighbour of the opening G turns is now a
    # hammer-on. Only the second E uses the ring finger on string I.
    lengths = {"A1": {1:(0,61),3:(0,56),7:(52,55)},
               "A2": {1:(0,60),3:(0,47),7:(47,54)},
               "B1": {1:(51,60),3:(46,58)}, "B2": {1:(53,62),3:(50,55)}}
    rests = []
    for bar,(_,section,number,kind) in enumerate(bars):
        if kind!="turn" or number not in lengths[section]:
            continue
        start=next(i for i,e in enumerate(events) if e[8]==bar)
        for j,ms in zip((start+3,start+8),lengths[section][number]):
            e = events[j]
            if not ms:
                if not e[7]:
                    raise ValueError(f"Missing left hand turn in {section} bar {number}")
                continue
            held = next(p for p in reversed(events[:j]) if p[1]==e[1]-1)
            # Start in the gap after the nail escape. The contact
            # port finds the actual first load on the vibrating wire.
            on = e[0]+480
            if e[6]==0 or e[7] or held[3]<on+ms*48:
                raise ValueError(f"Missing support for {section} bar {number}")
            rests.append([j,held[2],on,ms*48])
    return rests


def rocking(events, seats, bars, tuning):
    """The stopping finger rocks along the neck. Travel in mm toward the nut.

    A single finger leans into a note, rocks back, then comes to rest.
    Leave the rapid ornaments and the lower voice alone. Timings of the
    extrema are motor instructions in ms, chosen separately on the returns.
    """
    gestures=[]
    for t,s,f,off,_,_,_,_,bar,seat,slur,*_ in events:
        _,reading,number,kind=bars[bar]
        if reading[0]=="B" and number==9 and (s,f)==(2,4):
            # Slip toward the new position as the little finger
            # reaches for G. Keep moving through the start of the lift.
            lift=seats[seat][1]
            gestures.append((s,[(lift-720,0.),(lift+240,-6.),
                                (lift+480,-6.),(lift+1080,0.)]))
            continue
        # Reserve a quarter second for a full rock. On the climb this
        # leaves the first F sharp straight and moves on the second.
        if not f or slur:
            continue
        pitch=tuning[s]+f
        repeat=reading.endswith("2")
        phrase=reading[0],number,pitch
        arc=(0.,1.,-.75,.53,0.)
        if kind=="turn" and phrase in (("A",1,66),("A",3,66)):
            # Just one reversal under the short F sharp. Settle the
            # fingertip before lifting it while A is still stopped.
            arc=(0.,1.,-.52,0.)
            amount,times={
                ("A1",1):(1.32,(10,74,134,163)),
                ("A1",3):(1.63,(6,67,127,159)),
                ("A2",1):(1.17,(23,84,145,186)),
                ("A2",3):(1.41,(12,72,132,165)),
            }[reading,number]
        elif off-t<12000:
            continue
        elif phrase==("A",17,64):
            amount,times=(.94,(21,78,175,259,308)) if repeat else (-1.1,(32,140,238,301,349))
        elif phrase==("A",21,69):
            amount,times=(-1.2,(14,85,176,249,326)) if repeat else (-1.55,(18,121,202,294,347))
        elif phrase==("B",7,68):
            amount,times=(1.3,(12,70,150,216,257)) if repeat else (1.1,(7,64,163,232,282))
        elif phrase==("B",23,64):
            amount,times=(1.6,(12,83,168,253,330)) if repeat else (1.4,(20,92,171,266,348))
        elif phrase in (("B",27,66),("B",31,66)) and f==11:
            amount,times=(1.27,(6,55,132,209,255)) if number==27 else (1.12,(24,82,154,201,249))
        elif phrase==("B",33,67):
            amount,times=(-1.56,(38,146,232,318,389)) if repeat else (-1.8,(43,152,258,335,402))
        else:
            continue
        points=[(t+ms*48,round(amount*d,3)) for ms,d in zip(times,arc,strict=True)]
        if points[-1][0]>=min(off,seats[seat][1]):
            raise ValueError(f"Finger still moving at release in {reading} bar {number}")
        gestures.append((s,points))
    return gestures


def performance(extended=False):
    tuning = OPEN + EXTRA if extended else OPEN
    events, bars, covers = [], [], []
    last = [-1.] * 4
    for take, strain in enumerate(readings()):
        for j,(attacks,groups,kind) in enumerate(strain):
            start = attacks[0]
            length = strain[j+1][0][0]-start if j+1<len(strain) else 1.
            bars.append([round(start*48000), 'AB'[take//2]+str(1+take%2), j+1,kind])
            if take<2 and j==1:
                # Break after the low G. Let the thumb leave, turn
                # the hand, then recover before the next rolling chord.
                turn,hold,station,clearance=((104,198,96,.24),(99,193,105,.40))[take]
                on=round(attacks[-1]*48000)+turn*48
                covers.append([on,hold*48,station,53*48,clearance])
            if kind in STILL:
                # Anticipate the arm by three velocity response times.
                # This is a reach cue. Actual touch depends on wire motion.
                palm_lead = .020 + 3*.011
                on = start + STILL[kind][take] - palm_lead
                hold = .32 if kind=="pause" else .55
                if kind=="close" and take==3:
                    hold = DURATION-on+.5
                # A lighter landing over the two stopped Gs. Hand
                # travel in mm, normal to the board, positive outwards.
                clearance = .25 if kind=="close" and take>=2 else 0.
                covers.append([round(on*48000), round(hold*48000),
                               EDGE[kind][take], round(palm_lead*48000), clearance])
            grips = POSITIONS[take//2][j].split()
            if len(grips)!=len(groups):
                raise ValueError(f"Wrong number of grips at bar {j+1}")
            for i,(token,when,grip_id) in enumerate(zip(groups,attacks,grips)):
                depth, point = right_hand(take,j+1,(when-start)/length)
                gap = (attacks[i+1] if i+1<len(attacks) else start+length)-when
                raw = token.lstrip("~")
                pitches = [int(raw[k:k+2]) for k in range(0,len(raw),2)]
                strings = [6-int(wire) for wire in grip_id]
                if len(strings)!=len(pitches) or sorted(set(strings))!=strings:
                    raise ValueError((when,token,strings))
                fingers = grip(strings,when,last)
                if kind=="fall" and len(strings)==1:
                    top=DESCENTS[take][(j+1)//2-1][0]
                    # In A4 the ring finger has just sounded the upper G.
                    pattern={"G":"pamipipip","B":"pmimpipip","A":"pamipipip",
                             "D":"pmimpmipi","F#":"pmimpmipi"}[top]
                    if top=="F#" and take>=2:
                        pattern="pamipmipi"
                    fingers=["pima".index(pattern[i])]
                if take<2 and j in (0,2) and kind=="turn" and i==6:
                    fingers=[1,2]
                # Free the dropped D to ring under the arpeggio. The
                # index takes the sixth, leaving p poised over string 10.
                fan = extended and take<2 and 30<=j<=32
                if fan and i<4:
                    if i==1:
                        strings[0] = 9
                    fingers = ([1,2],[0],[1],[2])[i]
                # In the descents to open D, m and i take over the bass
                # line so the thumb can reach the re-entrant F sharp.
                # This keeps the sixth clear for the index to land on D.
                cross = extended and kind=="fall" and (
                    j in (5,7) if take<2 else j in (1,3))
                if cross and i>=5:
                    fingers[0]=(2,1,0,1)[i-5]
                    if i==7:
                        strings[0]=9
                if take<2 and j==26 and i==11:
                    # Finish on open D with the middle finger while
                    # the thumb travels to the fifth.
                    fingers[0]=2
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
                    voice=len(strings)-1-k
                    if kind=="fall":
                        weight,hold,touch,angle=descent(take,j+1,i,voice>0,finger,gap,attacks)
                        offset=-voice*2
                    elif kind=="calls":
                        weight,hold,offset=reply(take,j+1,i,voice,gap)
                    else:
                        weight,hold,spread=articulation(take,j+1,kind,i,voice,gap,length,attacks)
                        offset=-voice*spread
                    if kind=="turn" and (voice or finger!=1):
                        weight *= TURN_TOUCH[finger][0]
                    if cross and i==7:
                        weight*=.83
                        hold=.188
                    if cross and i==8:
                        weight*=.88
                    if fan and i==0 and voice:
                        hold = .90*length
                    t=when+offset*.001
                    if slur:
                        finger = events[-1][6]
                    else:
                        last[finger] = t
                    if kind!="fall":
                        shift,angle=approach(take,j+1,kind,i,finger,s)
                    if take>=2 and j==6 and i==0 and s==5:
                        weight*=.77
                        angle=.68
                    if s==6:
                        weight*=1.21
                        shift-=14
                        angle=.82
                    if s==5 and f==12 and not slur:
                        weight*=.8
                        angle=.8
                    if kind!="fall":
                        touch = point + (8,1,-2,-5)[finger] + shift
                    if take<2 and j==32:
                        # Draw the last two groups toward the saddle.
                        tail=strain[j+1][0][0]-when
                        touch-=87*max(0.,1.-tail/.67)
                        if i==10:
                            # Keep a bend in the thumb on IV as the
                            # index moves to V, ahead of the final D.
                            touch-=12
                    if take<2 and kind=="close":
                        # Thumb 81 mm from the saddle, just before the
                        # first node of the eighth partial on open D.
                        touch=35.
                    if take>=2 and j in (27,31) and i in (2,3):
                        touch=140+(8,1,-2,-5)[finger]
                    events.append([round(t*48000),s,f,round((t+hold)*48000),
                                   round(depth*weight,3),round(touch,2),
                                   finger,int(slur),len(bars)-1,angle])
    events.sort()
    # Keep low D on IV under the first descending pair. The little
    # finger can stay at XII if the ring finger takes A on II.
    bass = {i for i,e in enumerate(events) if e[1:3]==[2,12]
            and bars[e[8]][1].startswith("B") and bars[e[8]][2] in (28,32)}
    connected = {i for i,(_,section,bar,kind) in enumerate(bars)
                 if kind=="turn" and not (bar==7 and section.startswith("B"))}
    settle(events,bass,connected)
    plants = preparations(events,bars)
    presses = occupations(events)
    triads=[]
    for idx,e in enumerate(events):
        _,section,bar,_=bars[e[8]]
        if section.startswith("B") and bar in (6,8) and e[1:3]==[5,5]:
            # Fifth position, three tips on the same fret. The index
            # goes behind the other two. The little finger is free for
            # A on the fourth string. The whole hand then moves to VII.
            chord=events[idx:idx+3]
            if [v[1:3] for v in chord]!=[[5,5],[4,5],[3,5]]:
                raise ValueError("Expected A, E and C at V")
            for v,d,x in zip(chord,(2,1,3),(3.8,16.8,3.8)):
                p=presses[v[9]]
                p.place(x)
                p.digit=d
                triads.append((v[9],x))
    for i in bass:
        # Hold D through the attack of A. Guide the middle finger down
        # string II from G to F sharp, avoiding a crossover with the
        # index. Keep the usual preparation time for the new stop.
        line = events[i:i+8]
        if [line[k][1:3] for k in (3,4,6,7)] != [[4,10],[4,8],[4,7],[4,5]]:
            raise ValueError("Expected A, G, F sharp and E on string II")
        low,g,fs,e = (presses[line[k][9]] for k in (0,4,6,7))
        low.lock = min(low.off,line[3][0])
        g.digit = fs.digit = 2
        g.lock = line[4][0]+round(.018*48000)
        for p,inset in ((low,12.),(g,16.),(fs,8.5),(e,4.5)):
            p.place(inset)
    seats = arrange(events,presses=presses)
    for seat,x in triads:
        seats[seat][5]=x
    # Mark the fingering in both statements. In A15 the index is still
    # holding low E. Bring the ring finger to C sharp, leaving the
    # middle finger room to approach A on the next string. In B29 bring
    # the bass G nearer its wire as the high A is released across it.
    for e in events:
        _,section,bar,_ = bars[e[8]]
        if section.startswith("B") and bar in (28,32) and e[1]==5 and e[2] in (12,10):
            seats[e[9]][5]=3.8
        if section[0]=="A" and bar==15 and e[1:3]==[0,2]:
            _,cs,a = seats[e[9]:e[9]+3]
            if cs[2:4]!=[4,2] or a[2:4]!=[3,2]:
                raise ValueError("Expected the C sharp and A stops after low E")
            cs[4:], a[4:] = [3,3.8], [2,16.8]
        if section[0]=="B" and bar==29 and e[1:3]==[0,5]:
            seats[e[9]][5] = 13.5
        if section=="A2" and bar==14 and e[1:3]==[0,5]:
            # Finish lifting the little finger from low G as the ring
            # finger lands on D. Holding through the pivot to II would
            # straighten the last joint past its reach.
            e[3] -= round(.010*48000)
            seats[e[9]][1] = e[3]
        if section[0]=="B" and bar==9 and e[1:3]==[2,4]:
            seats[e[9]][5] = 9.4
    if not all(t<end for t,_,_,end,*_ in events):
        raise ValueError("A finger would have to lift before the attack")
    samples = round(48000*DURATION)
    # Keep the last grip under the resting hand. Opening the length
    # immediately after the low G can set it ringing again.
    for seat in seats:
        if seat[0] <= covers[-1][0] < seat[1]:
            seat[1] = samples
    hand=hand_card()
    # Time to unload a stopped wire, VI to I, in samples. Rocking
    # and the last attack can shorten the motion. Let go gradually
    # in the bass and snap the treble fingers back for the turns.
    lifts=[ms*48 for ms in (58,48,36,22,18,12)]
    # Assumed polished nail on the string. The skin has its own coefficient.
    return dict(bars=bars,events=events,seats=seats,samples=samples,tuning=tuning,digits=anatomy(hand),
                # Free normal gap in metres before an individual stroke.
                approach=.0008,
                # Normal loss in s/m from the shared normal_load.rs HAND tissue.
                supportRate=.75,nailDensity=hand["nail_density_kg_m3"],nailFriction=.20,covers=covers,plants=plants,
                wrist=wrist_path(seats,events,samples,extended),rock=rocking(events,seats,bars,tuning),
                lifts=lifts,rests=apoyando(events,bars))
