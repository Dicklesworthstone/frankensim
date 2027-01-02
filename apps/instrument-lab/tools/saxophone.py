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
    56: (1570, 603, 0., "low", 1.09, 0, 7, .298),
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
    # Float the first entry, grow into the D, bring the jaw in behind
    # the swell. The vibrato continues across changes of fingering.
    elapsed = (t - 26434) * .001
    angle = math.tau * (5.16*elapsed + .10*elapsed**2)
    depth = ramp((t-26450)/165) * (.74 + .26*ramp((t-28000)/600))
    pulse = depth * math.sin(angle)
    breath = depth * math.sin(angle - .94)
    if note.key == 86:
        p = 2310 + 121*math.sin(math.pi*u) + 90*breath - 65*u
        p *= .98 + .018*ramp(u/.25) - .049*ramp((u-.53)/.47)
        return p*(1.026-.018*ramp(u/.48)), 453+15*pulse, 1.76-.104*pulse, "high"
    if note.key == 84:
        return 2250*(.96+.051*u+.049*breath), 524+19*pulse, 1.225-.111*pulse, "high"
    if note.on == 26434:
        p, support = 1940 + 198*u, .94
    elif note.on == 28075:
        p, support = 2167 - 42*u, .996
    else:
        p, support = 2138 - 208*u, .94
    return p+101*breath, 528+19*pulse, support-.111*pulse, "high"


def embouchure(note, t):
    k, group, a = note.key, note.group, note.on
    u = clamp((t-a)/(note.off-a))
    weight = (note.rise + (note.fall-note.rise)*ramp(u) - 56) / 32
    attack = 1-ramp((t-a-7)/19)
    lead = 1-ramp((t-a-13)/22)
    if group == "A":
        # Breath already behind the tongue. In the answer allow a few
        # cycles of vibration to get clear of the release transient.
        if k == 68:
            p = 1295 if a == 5429 else 1269
            return p*(1.013-.061*u), 503, .41, "middle"
        p = {5231: 1598, 5834: 1562, 6436: 1682, 7051: 1602}[a]
        return p*(1+.073*attack-.101*u), 581, .366, "a-short-mid"
    if group == "I":
        if k == 71:
            return 1356+41*attack, 566, .32, "middle"
        p = (2212 if a in (21800, 22963) else 2175) * (1+.15*weight+.034*lead)
        return p*(.77-.09*u), 512+13*weight, .417, "middle"
    if group == "J":
        return long_line(note, t, u)
    if a in (19220, 36250, 36351):
        # Keep the air going through the break. These are arrivals from
        # another regime, and need a different grip from isolated attacks.
        p, h, support, air = {
            19220: (2015, 527, .82, "high"),
            36250: (1539, 584, .176, "middle"),
            36351: (1694, 525, .569, "middle"),
        }[a]
        return p*(1+.15*weight+.036*lead), h+13*weight, support, air

    p, h, support, air, ratio, brace, bite, _ = STOPS[k]
    push = attack * (.24 if note.stroke == "slur" else 1.)
    p *= 1 + (ratio-1)*push + .047*weight
    h += push*bite + 6*weight
    support += push*brace
    # A held note across the break starts on the low vowel. Under a
    # shorter touch in the descending runs the player changes grip.
    if a in (12540, 18819):
        p = (1649-48*u) * (1+.156*(1-ramp((t-a-3)/21)))
        return p*(1.021-.02*u if a == 12540 else 1.), 618, .294, "low"
    if a in (33057, 35416):
        onset = 1-ramp((t-a-10)/28)
        return 1735*(1+.19*onset-.03*u), 632+16*onset, .404-.051*onset, "a-short-mid"
    if a in (14914, 20368, 36020, 43339, 44444, 44541):
        # Same B flat fingering, different response to the preceding air.
        p = {14914: 1321, 20368: 1354, 36020: 1314,
             43339: 1283, 44444: 1324, 44541: 1294}[a]
        return p*(1+.121*(1-ramp((t-a-8)/18))-.024*u), 503, .441, "middle"
    if group in "BE":
        p *= {9451: .991, 9631: .970, 9834: 1.0145, 10215: 1.013,
              14103: 1.0325, 14321: .97, 14502: .990}.get(a, 1.)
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
        if a == 13713:
            return 1236+16*math.sin(4*u), 518+5*u, .093, "a-short-mid"
        if a == 13930:
            p *= .988
        if a == 14008:
            return 1356+58*u, 514, .052, "a-short-mid"
    if group == "G":
        if k == 88:
            p *= (1.035-.182*ramp(u/.55))*(.93-.059*ramp(u/.6))
            h -= 18
            support += .082
        if a == 18043:
            p *= .983+.026*math.sin(math.pi*1.5*u)
        if k == 76:
            h += 12
            support += .022
        if a == 19139:
            return 1673, 593, .311, "low"
        p *= {17639: 1.033, 18248: .953, 18342: 1.055, 18404: .989,
              18539: .978, 18620: 1.075, 19020: .932}.get(a, 1.)
    if group == "H":
        p *= {19609: .958, 19985: .974, 20561: .918,
              20743: .969, 21338: 1.051}.get(a, 1.)
    if group == "K":
        if k in (79, 76):
            p *= .967-.018*ramp(u)
        if k == 79:
            p *= 1.06-.069*u if a == 32447 else 1.047
        if k == 76:
            if a == 32673:
                p *= 1.073
                support -= .121
            else:
                p *= .947
        if k == 74:
            p *= .955
        if k == 71:
            p *= 1.064 if a == 33258 else 1.051
        if k == 67:
            p *= 1.010 if a == 33459 else 1.003
            h += 5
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
        if a == 40744:
            p = 1508*(1.075-.073*u+.012*math.sin(.03*(t-a)))
            return p, 591, .039, "b-short-low"
        if k == 63:
            p *= 1.006-.028*u
        if k == 61:
            p *= 1.038
        if k == 58:
            p *= .968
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
        p *= .991+.04*ramp((a-46600)/1100)
        if k == 75:
            p *= (1.069+.036*weight)*(1+.021*math.sin((a-45000)/73)-.037*u)
            h += 39+8*math.sin((t-45000)*.032)+13*math.sin((t-45000)*.043)
            support -= .099
            if a in (45664, 46129, 46351, 46808, 47536):
                p *= .952
                h += 10
            if a == 46538:
                p *= 1+.012*math.sin(math.pi*u)-.026*u
            if a == 47742:
                p *= 1+.018*math.sin(math.pi*u)-.036*u
        if k == 78:
            p *= 1.034
            support -= .046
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
        note = after if new and (not slur or t >= after.on-9) else before
        if after and after.on == 19220 and t >= after.on-33:
            note = after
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
            force = .283
        if pressed and after and not slur:
            d = after.on-t
            if after.on == 16858:
                force = .329
            elif after.stroke != "slap" and 0 < d < 18:
                force *= .05+.95*ramp((d-9)/9)
        if pressed and (not before or not after or after.on - before.off > 246):
            gap = min(t-before.off-82 if before else 500, after.on-t-65 if after else 500)
            if gap > 0:
                force *= 1-ramp(gap/20)
                clearance *= ramp((gap-20)/25)
        mask = CHART[fingers.key]
        if before and after and before.off+156 < t < after.on-205 and after.on-before.off > 800:
            mask = CHART[71]  # release both stacks and the octave key
        if 16858-50 <= t < 16858+9:
            # Start with the high F fingering and add the F sharp palm key.
            mask = CHART[87]
        port, lift = 24, 1.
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
               f"{force:.6f} {clamp(support, 0, 2.5):.7f} {air} {clearance:.8f} "
               f"{port} {lift:.5f} {head:.4f} {area:.7f} {reach}\n")


def render(binary, path, gold=False, vents=True, start=ORIGIN, end=LIMIT):
    path.mkdir(parents=True, exist_ok=False)
    args = [binary, "--field", path/"field.f32", "--flux", path/"flux.f32"]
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
    parser.add_argument("--start", type=int, default=ORIGIN)
    parser.add_argument("--end", type=int, default=LIMIT)
    a = parser.parse_args()
    if not ORIGIN <= a.start < a.end <= LIMIT:
        sys.exit("time outside score")
    render(a.binary, a.out, a.gold, not a.no_vents, a.start, a.end)
