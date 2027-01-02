"""Player for Mercutio. Score times are on the supplied track's clock.

Write muscle commands and valve positions. The native wind solver runs
continuously from rest, including waits and changes of register. No audio,
pitch detector or random timing enters the performance.
"""
import argparse
import bisect
import math
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple

DATA = Path(__file__).resolve().parents[3] / "data" / "instruments"
BODY = DATA / "geometry" / "saxophone-soprano-curved-v1"
SCORE = DATA / "phrases" / "saxophone-mercutio.tsv"
ORIGIN = 5040
LIMIT = 49040
RATE = 48000
STEP = 2  # ms


def rows(path):
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            yield line.split("\t")


CHART = {int(k): int(holes, 16) for k, _, holes in rows(BODY / "fingerings.tsv")}


class Event(NamedTuple):
    on: int
    off: int
    key: int
    stroke: str
    rise: int
    fall: int
    group: str


EVENTS = [
    Event(int(a), int(b), int(k), stroke, int(p), int(q), group)
    for a, b, k, stroke, p, q, group in rows(SCORE)
]


# Player's ledger from rehearsal. First the sustained pressure (Pa), jaw
# setting (µm of rest gap), support and vocal tract shape. Then the attack
# pressure ratio, change in support, change in gap (µm) and tongue effort
# (N). The attack can start a quiet note below the onset threshold from
# rest. These are playing choices, checked by ear, not material constants.
STOPS = {
    56: (1474, 608, .031, "low", 1.118, -.031, 4, .298),
    58: (1535, 555, .15, "low", 1.19, .147, -2, .195),
    60: (1588, 649, 0., "low", 1.06, .008, -24, .264),
    61: (1348, 570, .046, "low", 1.083, .119, 25, .2755),
    63: (1284, 523, .183, "low", 1.133, .06, -2, .161),
    64: (1244, 513, .059, "a-short-mid", 1.174, -.063, -20, .266),
    65: (1165, 504, .267, "middle", 1.189, -.051, -21, .294),
    66: (1405, 601, .205, "a-short-mid", 1.19, -.064, 0, .189),
    67: (1214, 485, .307, "middle", 1.112, -.058, 19, .325),
    68: (1304, 536, .502, "low", 1.13, -.095, -6, .249),
    69: (1343, 593, .338, "middle", 1.196, -.027, -4, .246),
    70: (1370, 566, .388, "b-short-low", 1.097, -.005, -16, .286),
    71: (1324, 539, .522, "middle", 1.122, .023, -12, .246),
    72: (1607, 566, .378, "a-short-mid", 1.071, -.093, -29, .312),
    73: (1659, 603, .547, "middle", 1.023, .033, -10, .255),
    74: (1697, 543, .448, "middle", 1.045, -.04, 30, .285),
    75: (1574, 455, .532, "middle", 1.176, .038, 10, .258),
    76: (1841, 506, .695, "b-short-low", 1.082, -.079, -14, .305),
    77: (1705, 488, .549, "low", 1.06, .007, -7, .201),
    78: (1842, 526, .563, "a-short-mid", 1.052, .021, 14, .190),
    79: (1903, 533, .777, "high", 1.033, -.042, 26, .242),
    80: (1960, 588, .528, "a-short-high", 1.054, .028, 17, .283),
    81: (1928, 541, .438, "low", 1.123, -.024, 27, .273),
    82: (2099, 545, .972, "high", 1.038, -.033, 1, .236),
    83: (2008, 545, .92, "high", 1.102, -.005, 22, .330),
    84: (2382, 552, 1.32, "b-long-high", 1.026, -.034, 30, .303),
    86: (2252, 440, 1.761, "high", 1.025, -.064, -4, .276),
    87: (2330, 354, 2.362, "high", 1.171, -.033, -6, .234),
    88: (4250, 436, 2.41, "high", 1.096, .07, 0, .329),
}


def clamp(x, lo=0., hi=1.):
    return min(hi, max(lo, x))


def ramp(x):
    x = clamp(x)
    return x * x * (3 - 2*x)


def long_line(note, t, u):
    # Shape one arc through B, C, D. The jaw leads the breath and the
    # faster, wider motion settles on the last B. Time runs through the
    # fingering changes without resetting either part of the vibrato.
    d = t - note.on
    arc = math.sin(math.pi*u)
    if note.on == 26434:
        # Enough air to set the reed in motion, then grow out of pp.
        rise = ramp((d-112)/207)
        p = 1849 + 123*(1-ramp((d+4)/33)) + 389*rise + 22*math.sin((d-61)*.032)
        h = 504 + 5*math.sin(.032*d-.54) + 12*rise
        return p, h, 1.158-.084*math.sin(.032*d-.91), "high"

    elapsed = (t - 26434) * .001
    angle = math.tau * (5.04*elapsed + .136*elapsed**2)
    depth = ramp((t-26490)/290) * (.52 + .61*ramp((t-27050)/310)
                                   - .56*ramp((t-27905)/230))
    pulse = depth * math.sin(angle - .535)
    breath = depth * math.sin(angle - 1.9)
    if note.key == 84:
        p = 2287 + 173*u + 120*breath + 39*arc - 34*(1-arc)
        return p, 525+17*pulse+17*arc, 1.311-.15*pulse-.067*arc, "high"

    turn = math.tau * (5.08*elapsed + .147*elapsed**2)
    weight = ramp((t-26534)/204) * (.62 + .48*ramp((t-27040)/510)
                                    - .59*ramp((t-28010)/240))
    jaw = weight * math.sin(turn - 1.01)
    air = weight * math.sin(turn - 2)
    if note.key == 86:
        early = 2415 + 128*math.sin(math.pi*1.35*u) + 123*air - 36*u
        late = 2375 + 117*math.sin(math.pi*1.445*u) + 112*breath - 15*u
        p = .577*early + .423*late + 26 - 44*ramp((u-.65)/.2)
        p *= .946 + .041*arc + .046*u + .03*ramp((u-.61)/.113)
        return p, 456+22*jaw+6*arc-6*u, 1.815-.209*jaw-.011+.07*arc, "high"
    if note.on == 28075:
        p = 2137 - 84*u + 101*air + 33*(1-u)
        return p, 509+18*jaw+8*(1-u), 1.056-.110*jaw-.022*arc, "high"

    # The second B speaks out, falls back quickly and hangs on a
    # thread of air. Keep the jaw moving through the decrescendo.
    fall = ramp((u-.063)/.169)
    swell = ramp((u-.421)/.281)
    time = d * .001
    rock = math.sin(math.tau*(5.43*time + .143*time**2) - 1.64)
    p = 2300 - 507*fall + 14*swell + 30*math.sin(.036*d-1.97)
    return p, 537-38*fall+rock*(10+5*swell), 1.128-rock*(.069+.027*swell), "high"


def embouchure(note, t):
    k, group, a = note.key, note.group, note.on
    u = clamp((t-a)/(note.off-a))
    weight = (note.rise + (note.fall-note.rise)*ramp(u) - 56) / 32
    attack = 1-ramp((t-a-7)/19)
    lead = 1-ramp((t-a-13)/22)
    if group in ("A", "I"):
        # Let the tongue launch the short stroke. Carry the pitch on
        # the breath until halfway through, then get out of its way.
        push = 1-ramp((t-a+6)/13)
        if group == "A":
            tail = 1-ramp((t-a-3)/19)
            if k == 72:
                effort, gap = {
                    5231: (1., 559), 5834: (.968, 568),
                    6436: (1.013, 571), 7051: (.986, 570),
                }[a]
                p = 1825+80*push+17*tail-43*u-440*ramp((u-.5)/.5)+49*math.sin(math.pi*u)
                return effort*p, gap-17*tail, .632-.062*tail, "a-short-mid"
            p = 1242+217*push+53*tail-21*u-147*ramp((u-.47)/.52)
            p *= 1.036 if a == 6641 else 1.012+.023*ramp((t-a-6)/17)
            return p, 524-4*tail, .475-.023*tail, "middle"
        # Give the higher return a little longer on the breath.
        tail = 1-ramp((t-a-7)/24)
        if k == 71:
            p = (1623 if a == 22007 else 1589)*(1+.165*push+.122*tail-.099*u)
            p *= .985+.162*ramp((t-a-4)/20)
            return p, 544+10*tail, .597+.068*tail, "b-long-mid"
        p = {21800: 1931, 22380: 1877, 22963: 1993, 23582: 1870}[a]
        p *= (1+.172*push+.058*tail-.161*u)*(.964+.088*ramp((t-a-2)/19))
        return p, 601-11*tail, .520+.015*tail, "middle"
    if group == "J":
        return long_line(note, t, u)
    if a == 16858:
        # Ease the tongue away before opening the last palm key.
        push = 1-ramp((t-a+1)/16)
        p = 3860*(1+.081*push+.051*math.sin(math.pi*u)-.022*u)
        return p, 438-6*push, 2.630+.062*push, "high"
    if a in (17250, 17639):
        # Carry the air through the three calls as the grip relaxes.
        push = 1-ramp((t-a+3)/19)
        if a == 17250:
            p = 2650*(1+.17*push+.048*math.sin(math.pi*u))
            return p, 397+6*push, 2.35-.049*push, "high"
        p = 3155*(1+.018*push+.073*math.sin(math.pi*u)-.01*u)
        return p, 492+24*push, 2.148-.088*push, "high"
    if group == "G":
        # After the palm notes, three slurs across two octaves. Move
        # from the middle posture to a lower one through the turn.
        push = 1-ramp((t-a-5)/21)
        arc = math.sin(math.pi*u)
        if a == 18043:
            # Let the pressure dip, then lean into the turn on the
            # same fingering. The tongue stays off the reed.
            p = 1658*(1+.137*push-.016*u-.152*ramp((u-.252)/.254)+.183*ramp((u-.571)/.224))
            # A shorter duct behind the reed and firmer support keep
            # the lower resonance out of the dip after the palm notes.
            p *= 1.028-.065*u+.018*(1-ramp((t-a-4)/26))-.031*ramp((u-.52)/.35)
            return p, 521+12*push, .630-.056*arc, "b-short-mid"
        if a == 18268:
            return (1765-38*u)*(.968+.019*u), 529, .675, "middle"
        if a == 18356:
            return (1721+4*u)*(.986-.011*u), 535, .509, "middle"
        if a == 18414:
            return 1598+64*u, 598, .561, "middle"
        if a == 18539:
            push = 1-ramp((t-a-5)/24)
            return 1772+35*push-20*u, 526, .675, "middle"
        if a == 18627:
            push = 1-ramp((t-a-5)/23)
            return 1817+63*push-43*u, 573, .507, "a-short-mid"
        if a == 18819:
            p = 1733*(1+.161*push-.108*u+.018*arc)
            return p, 604-4*push, .354-.013*push+.027*u, "low"
        if a == 19039:
            return 1705+27*u, 531, .702-.017*u, "b-short-low"
        if a == 19139:
            push = 1-ramp((t-a-2)/21)
            return 1791+107*push, 588, .399, "b-short-mid"
    if a == 19220:
        push = 1-ramp((t-a-5)/21)
        p = 1987*(1+.093*push+.021*math.sin(math.pi*u)-.036*u)
        return p, 501-14*push, .987+.041*push, "high"
    if a == 19609:
        push = 1-ramp((t-a-5)/21)
        p = 1906*(1+.047*push-.058*u)
        return p, 503+6*push, .905-.018*push, "high"
    if a in (36250, 36351):
        # Keep the air going through the break. These are arrivals from
        # another regime, and need a different grip from isolated attacks.
        p, h, support, air = {
            36250: (1539, 584, .176, "middle"),
            36351: (1694, 525, .569, "middle"),
        }[a]
        return p*(1+.15*weight+.036*lead), h+13*weight, support, air

    p, h, support, air, ratio, brace, bite, _ = STOPS[k]
    if a == 40301:
        swell = .021*math.sin(math.pi*u) - .024*u
        p *= 1+(ratio-1)*attack+swell
        push = 1-ramp((t-a-4)/19)
        p *= .977+.083*push-.053*u
        return p, h+bite*attack-13, support+brace*attack+.023*push, air
    push = attack * (.24 if note.stroke == "slur" else 1.)
    p *= 1 + (ratio-1)*push + .047*weight
    h += push*bite + 6*weight
    support += push*brace
    # A held note across the break starts on the low vowel. Under a
    # shorter touch in the descending runs the player changes grip.
    if a == 12540:
        p = (1649-48*u) * (1+.156*(1-ramp((t-a-3)/21)))
        return p*(1.021-.02*u), 618, .294, "low"
    if a in (33057, 35416):
        onset = 1-ramp((t-a-10)/28)
        p = 1735*(1+.19*onset-.03*u)
        if a == 33057:
            p *= .974+.034*(1-ramp((t-a-5)/24))-.009*u
            return p, 617+16*onset, .395-.051*onset, "a-short-mid"
        p *= .988+.029*math.sin(math.pi*u)
        return p, 624+16*onset, .396-.051*onset, "a-short-mid"
    if a in (14914, 20368, 36020, 43339, 44444, 44541):
        # Same B flat fingering, different response to the preceding air.
        p = {14914: 1321, 20368: 1354, 36020: 1314,
             43339: 1283, 44444: 1324, 44541: 1294}[a]
        return p*(1+.121*(1-ramp((t-a-8)/18))-.024*u), 503, .441, "middle"
    if a == 14103:
        return 1324*(1+.109*attack-.038*u), 544-4*attack, .14+.04*attack, "low"
    if group == "B":
        # Two E flats in relief, then carry the breath forward on
        # the way up to the turn. The first G needs air promptly.
        ratio, fall, gap, grip = {
            9451: (1.01082, .091172, -10, .009),
            9631: (.96612, 0., -3, .01),
            9834: (1.026674, .0557975, -7, -.014),
            10040: (1.029, .058, 2, 0.),
            10215: (1.009961, .043559, -3, -.031),
            10408: (1.058, .05, 18, 0.),
            10602: (1.069, -.03, 5, .055),
            10776: (1.014, .044, 12, .022),
        }[a]
        return p*(ratio-fall*u), h+gap, support+grip, air
    if group == "E":
        p *= {14321: .97, 14502: .990}.get(a, 1.)
    if group == "D":
        if k == 76:
            p *= .906-.0235*u
            h += 10
        if k == 70:
            p *= .989
        if a == 13306:
            p *= .992*(.995+.017*math.sin(math.pi*(u-.1)))*(1.009-.027*u)
        if a == 13636:
            p *= 1.019
        if a in (13713, 14008):
            swell = 1.032 + .017*math.sin(math.pi*u)
            if a == 13713:
                return (1236+16*math.sin(4*u))*swell, 518+5*u, .093, "a-short-mid"
            return (1356+58*u)*swell, 514, .052, "a-short-mid"
        if a == 13930:
            p *= .988
    if group == "H":
        if a == 19985:
            p *= (.960364-.022402*u)*(1.025-.026*u)
            h += 11
            support += .048
        if a == 20561:
            p *= .918
        if a == 20743:
            p *= .969*(1.064-.061*u)
            h += 6
            support += .033
        if a == 20946:
            p *= 1.081-.091*u
            h -= 6
            support += .025
        if a == 21142:
            p *= 1.068-.06*u
            h += 8
        if a == 21338:
            p *= 1.051*(1.024-.017*u)
            h += 5
    if group == "K":
        # The first G falls away well before the turn to E. The
        # second opens through its midpoint, followed by a fresh E.
        if k in (79, 76):
            p *= .967-.018*ramp(u)
        arc = math.sin(math.pi*u)
        push = 1-ramp((t-a-5)/24)
        if k == 79:
            if a == 32447:
                p *= (1.06-.069*u)*(1.017-.163*ramp((u-.171)/.526))
                return p, h-6+9*arc, support+.009, air
            p *= 1.047*(1.027+.04*arc-.064*u)
            return p, h-2+13*arc, support+.053*push, air
        if k == 76:
            if a == 32673:
                return p*1.073*(.965-.019*u), h+6, support-.106, air
            return p*.947*(.989-.016*u), h+2, support+.003, air
        if k == 74:
            if a == 32861:
                return p*.955*(.976-.026*u), h-1, support+.018, air
            return p*.955*(.976-.011*u), h+3, support-.003, air
        if k == 71:
            if a == 33258:
                return p*1.064*(.981-.034*u), h-6, support+.004, air
            return p*1.051*(.961-.03*u), h-8, support+.006, air
        if k == 67:
            if a == 33459:
                return p*1.010*(.959+.059*push), h+4, support+.014, air
            return p*1.003*(.961+.072*push-.039*u), h, support+.014, air
    if group == "L":
        if a == 36418:
            return 1720, 486, .45, "middle"
        if k == 83:
            p *= 1.061
        if k == 80:
            p *= .99
        if k == 79:
            p *= (1.042 if a == 37196 else 1.014) - .06*u
            h += 8*math.sin((t-a)*.035)
    if group == "M":
        # Alternate a short impulse on the moving line with a steadier
        # E flat. Ease the bite into the two big pads in the descent.
        push = 1-ramp((t-a-4)/19)
        if k == 67:
            p = 1208*(1+.231*push)*(1-.082*u)
            return p, 476+9*push, .328+.002*push, "middle"
        if k == 65:
            p = 1163*(1+.248*push)*(1-.065*u)
            return p, 489-6*push, .279+.029*push, "middle"
        if k == 61:
            p = 1116*(1+.226*push)*(1-.113*u)
            return p, 499+37*push, .148-.006*push, "low"
        if k == 60:
            p = 1379*(1+.193*push)*(1-.131*u)
            return p, 565-14*push, .12+.063*push, "low"
        if k == 58:
            p *= .932184*(.958+.133*push-.088*u)
            return p, h-16, support+.031, air
        if a == 40744:
            p = 1441*(1+.105*attack-.077*u)*(.994-.009*u)
            p *= .94+.111*push+.011*math.sin(math.pi*u)
            return p, 590-17*attack, .118+.024*attack, "low"
        if k == 63:
            p *= 1.006-.028*u
            if a == 39155:
                p *= .986-.01*u
            if a == 39537:
                p *= .9906+.018288*u
    if group == "N" and k == 69:
        # The first pair nearly touches. Keep the pressure behind the
        # tongue, take the G sharp to A slur in one breath, then build.
        attack_pa, held = {
            42501: (1540, 1272), 42583: (1511, 1249), 42780: (1608, 1332),
            42952: (1602, 1331), 43154: (1577, 1304), 43540: (1349, 1285),
            43741: (1601, 1333), 43938: (1660, 1384), 44135: (1665, 1392),
            44766: (1659, 1382), 44947: (1614, 1344), 45144: (1663, 1374),
        }[a]
        h += 4*ramp(u) - 9
        support += .018
        if a == 44135:
            h += 7 + 9*u
            support -= .02
            held -= 88*u
        else:
            held -= 12*max(0., u-.31)
        p = held + attack*(attack_pa-held)
    if group == "O":
        if k == 75:
            # Nine E flats. Keep the end of the second pair light and
            # let the return from G flat carry through the last release.
            p, h, support = {
                45340: (1683, 482, .500), 45664: (1612, 464, .530),
                45750: (1796, 482, .503), 46129: (1655, 488, .487),
                46351: (1605.28, 488, .486), 46538: (1756, 484, .525),
                46808: (1634, 477, .494), 47536: (1814, 503, .529),
                47742: (1774, 490, .557),
            }[a]
            swell = math.sin(math.pi*u)
            arc = .013*swell - .049*u
            if a in (45340, 46538, 47742):
                arc = .062*swell - .055*u
            if a in (46351, 46808):
                arc = -.104*u
            pulse = math.sin((t-45340)*.036)
            attack = 1-ramp((t-a-5)/21)
            p *= 1+.151*attack+arc
            if a == 47742:
                p *= 1.032-.051*u
            h += 8*pulse+10*attack+7*swell
            support += .029*attack-.043*pulse
            # Raise the ceiling of the last three accents by allowing
            # more jaw travel as the pressure rises. Relax after each.
            if a == 46538:
                return p*(1.143+.092*swell+.021*u), h+94, support-.016, "middle"
            if a == 46808:
                return p*(1.093+.093*swell-.044*u), h+53+21*swell, support-.008, "middle"
            if a == 47536:
                return p*(.988+.064*swell+.062*u), h+51, support-.013, "middle"
            if a == 47742:
                return p*(1.091+.094*swell+.091*u), h+102, support-.029, "middle"
            if a == 45664:
                push = 1-ramp((t-a-4)/19)
                p *= 1+.086*(.89+.25*swell-.39*push)
                return p, h+21.414, support-.01376, "middle"
            return p*(.982+.067*swell-.032*u), h+1, support, "middle"
        p *= .991+.04*ramp((a-46600)/1100)
        push = 1-ramp((t-a-4)/19)
        swell = math.sin(math.pi*u)
        if k == 74:
            p *= .985*(.937+.073*push-.05*u)
            return p, h-13, support+.029, air
        if k == 77:
            p *= .993*(1+.069*(.89+.25*swell-.39*push))
            return p, h+17.181, support-.01104, air
        if k == 78:
            if a == 47120:
                p *= 1.066054*(.969-.018*u)*(.955+.047*swell+.041*u)
                return p, h+26, support+.015, air
            p *= 1.046408*(.993-.031*u)*(.972+.099*swell+.101*u)
            return p, h+69, support+.023, air
    return p, h, support, air


# Between gestures. Inspiratory effort (Pa) and opening in pairs of
# 3 mm corners. The available time and recoil govern the air taken.
BREATHS = [
    (7370, 8500, 410, .92),
    (23800, 25600, 940, 2.),
    (29800, 31600, 720, 1.37),
    (33710, 34330, 1000, 1.50),
    (41100, 42140, 760, 1.72),
]


def breath(t):
    for a, b, p, area in BREATHS:
        if a < t < b:
            amount = ramp(min((t-a)/170, (b-t)/230))
            return p*amount, area*amount
    return 0., 0.


def reaches():
    # A release close to the next note leaves the finger on the pearl.
    # Take more time to lift a waiting finger. The palm, flexor and
    # spring still determine how far and how quickly the pad can move.
    for i, port in enumerate((8, 11, 13, 16, 17, 18, 22, 20, 0)):
        def active(mask):
            return bool(mask & 9) if port == 0 else not mask & (1 << port)
        presses = [e for e in EVENTS if active(CHART[e.key])]
        yield [e.on for e in presses], [e.off for e in presses], (
            .0026, .0038, .0042, .0022, .0031, .0036, .0037, .0031, .0011
        )[i]


def hover(t, hand):
    for on, off, distance in hand:
        j = bisect.bisect_right(on, t)
        since = t-off[j-1] if j else 350
        until = on[j]-t if j < len(on) else 350
        yield distance*ramp(min((since-48)/133, (until-105)/103))


# Tip force in N and withdrawal distance in m. On the way down, give
# each fingering a different release. Too hard a stop masks the low
# note under its attack.
DESCENT = {
    38966: (.254, .0018), 39351: (.226, .0020),
    39728: (.199, .0025), 39910: (.245, .0018),
    40098: (.215, .0024), 40301: (.270, .0023),
}


def gestures(gold=False, vents=True, start=ORIGIN, end=LIMIT):
    onsets = [n.on for n in EVENTS]
    hand = list(reaches())
    for t in range(start, end, STEP):
        i = bisect.bisect_right(onsets, t) - 1
        before = EVENTS[i] if i >= 0 else None
        after = EVENTS[i+1] if i+1 < len(EVENTS) else None
        slur = after and after.stroke == "slur"
        # Fleshy pads start to move before the audible change. Open keys
        # are spring returns. A rest is also time to prepare the next note.
        lead = 18 if slur else 62
        if slur and before and before.key > after.key:
            lead = 37 if after.key <= 76 else 9
        if slur and after.on == 36250:
            lead = 43
        if slur and after.on == 19220:
            lead = 33
        if gold:
            lead += 4
        new = after and (before is None or t >= max(before.off-3, after.on-lead)
                         or (slur and t >= after.on-lead))
        fingers = after if new else before
        # Prepare the embouchure while the fingers are in flight for
        # the E to C and the following leap into the high register.
        prepare = {19139: 27, 19220: 33}.get(after.on, 9) if slur else 0
        note = after if new and (not slur or t >= after.on-prepare) else before
        assert note is not None
        p, h, support, air = embouchure(note, t)
        pressed = (before and t >= before.off - 1 and not slur) or before is None
        if after and t >= after.on - 9:
            pressed = False
        if pressed:
            if after and t >= after.on - 55:
                p, h, support, air = embouchure(after, t)
            elif not before or not after or after.on - before.off > 114:
                p = 0.
            elif before:
                p *= .78
        if before is None and after and t < after.on - 55:
            p = 0.
        # Unload the tip before drawing it away. A sudden retreat, even
        # long after the air has stopped, plucks the elastic leaf again.
        force = 0.
        if pressed:
            target = after if after and t >= after.on-65 else note
            force = .32 if target.stroke == "slap" else STOPS[target.key][-1]
            if target.group == "I" and target.key == 71:
                force = .267
            if after and after.on == 40301 and t >= after.on-65:
                force = .285
            if after and after.on == 40744 and t >= after.on-65:
                force = .185
        clearance = .00094
        # Use air to taper each non-slurred ending before the tongue
        # comes back. Leave the fast repeats enough pressure for the next
        # attack. The actuators in the native player bound every ramp.
        if before and before is note and not pressed and not slur:
            to_end = before.off - t
            if note.stroke != "slap":
                release = min(43, .27 * (note.off-note.on))
                floor = .48 if note.key < 80 else .69
                if note.group == "J":
                    release = 120 if note.on == 28471 else 59
                    floor = 0.
                if note.group == "K":
                    floor = .27
                if note.on in (40744,47742):
                    release = 59
                    floor = .30
                p *= floor + (1-floor)*ramp(to_end/release)
        # A light contact interrupts a trapped lower mode under the
        # changes of vent in the two widest slurs. No pressure break.
        if 36250-17 <= t < 36250-5:
            force = .20
        if 19220-33 <= t < 19220-8:
            force = .249*(1-ramp((t-19220+16)/8))
        if pressed and after and not slur:
            d = after.on-t
            if after.on == 16858:
                force = .329
            elif after.on in (17250, 17639) and d <= 55:
                force = (.34 if after.on == 17250 else .322)*(1-ramp((16-d)/8))
            elif after.stroke == "slap" and d <= 55:
                if after.on == 5231:
                    force = .313
                if after.on == 6641:
                    force = .301
                if after.group == "I" and after.key == 75:
                    force = .288
            elif after.stroke != "slap" and 0 < d < 18:
                force *= .05+.95*ramp((d-9)/9)
        # An unusually gradual withdrawal into the highest note. The
        # last few millinewtons overlap the start of the air gesture.
        if 16858-55 <= t < 16858-5:
            force = .249*(1-ramp((t-16858+20)/14))
        if pressed and (not before or not after or after.on - before.off > 246):
            gap = min(t-before.off-82 if before else 500, after.on-t-65 if after else 500)
            if gap > 0:
                force *= 1-ramp(gap/20)
                clearance *= ramp((gap-20)/25)
        # The poised tip withdraws under its own inertia. Give it room
        # for the dry strokes, then bring it back close for the stop.
        if note.stroke == "slap":
            # Release some of the load before leaving the reed. The
            # lower replies take a firmer stroke than the surrounding Cs.
            if note.group == "A":
                low = note.key == 68
                travel = .00216 if low else .00187
                remaining = .52 if low else {5231: .16, 6436: .24}.get(note.on, .08)
                lead = 9
            else:
                travel, remaining, lead = .00226, .36, 8
            d = t-note.on
            if -9-lead < d < -9:
                force *= remaining+(1-remaining)*ramp((-9-d)/lead)
            if -9 <= d < 19:
                clearance += (travel-clearance)*(1-ramp((d-4)/15))
        if note.on in DESCENT and -55 <= t-note.on < 22:
            load, reach_m = DESCENT[note.on]
            if t < note.on-9:
                force = load*(.36+.64*ramp((note.on-t-9)/6))
            else:
                clearance += (reach_m-clearance)*(1-ramp((t-note.on-4)/15))
        mask = CHART[fingers.key]
        if before and after and before.off+156 < t < after.on-205 and after.on-before.off > 800:
            mask = CHART[71]  # release both stacks and the octave key
        if 16858-50 <= t < 16858+11:
            # Start with the high F fingering and add the F sharp palm key.
            mask = CHART[87]
        if 22007-56 <= t < 22066 or 23192-56 <= t < 23254:
            # Side C and a partly open palm D for the dry written C sharps.
            mask |= 1 << 9
        port, lift = 24, 1.
        if 22007-55 <= t < 22066 or 23192-55 <= t < 23254:
            mask |= 1 << 6
            port, lift = 6, .59
        if 17639-55 <= t < 17737:
            port, lift = 4, .249
        if 40744-55 <= t < 40982:
            # Bring down the E flat after the lowest note by shading
            # the open chimney under the right middle finger.
            port, lift = 17, .518
        if fingers.group == "M" and fingers.key in (60, 58):
            j, height = {60: (20, .61), 58: (22, .704)}[fingers.key]
            if mask & (1 << j):
                port, lift = j, height
        if not vents:
            mask &= ~9
        head, area = breath(t)
        if 29740 < t < 32200 or 41042 < t < 42410:
            air = "b-short-low"
        reach = " ".join(f"{h:.7f}" for h in hover(t, hand))
        count = min(STEP, end - t) * (RATE // 1000)
        yield (f"{count} {mask} {clamp(p, 0, 5000):.4f} {clamp(h, 177, 650)*1e-6:.10f} "
               f"{force:.6f} {max(0., support):.7f} {air} {clearance:.8f} "
               f"{port} {lift:.5f} {head:.4f} {area:.7f} {reach}\n")


def render(binary, path, gold=False, vents=True, start=ORIGIN, end=LIMIT, column=False):
    path.mkdir(parents=True, exist_ok=False)
    args = [binary, "--field", path/"field.f32", "--flux", path/"flux.f32"]
    if column:
        args.extend(["--column", path/"column.f32"])
    if gold:
        args.append("--gold")
    commands = "".join(gestures(gold, vents, start, end))
    with (path/"drive.tsv").open("x") as drive:
        drive.write(commands)
    with (path/"raw.f32").open("xb") as out:
        subprocess.run(args, input=commands.encode(), stdout=out, check=True, timeout=3000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gold", action="store_true")
    parser.add_argument("--no-vents", action="store_true")
    parser.add_argument("--column", action="store_true", help="also save the 48 kHz bore for the studio")
    parser.add_argument("--start", type=int, default=ORIGIN)
    parser.add_argument("--end", type=int, default=LIMIT)
    a = parser.parse_args()
    if not ORIGIN <= a.start < a.end <= LIMIT:
        sys.exit("time outside score")
    render(a.binary, a.out, a.gold, not a.no_vents, a.start, a.end, a.column)
