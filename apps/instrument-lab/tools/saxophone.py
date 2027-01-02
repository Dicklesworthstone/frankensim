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


# Pressure at the centre of a stable slot (Pa), jaw (µm of rest aperture),
# lower-lip support and an MRI posture. A separate fingering and a separate
# realization in time. Aim for normal closure and a stable period at A440
# using only the upstream state. No receiver or performance audio in a fit.
STOPS = {
    56: (1680, 622, .04), 57: (1700, 620, .04), 58: (1650, 625, .03),
    59: (1700, 611, .14), 60: (1580, 622, .03), 61: (1600, 620, .02),
    62: (1540, 620, .02), 63: (1470, 621, .01), 64: (1520, 615, .04),
    65: (1450, 626, .01), 66: (1460, 629, .01), 67: (1530, 610, .05),
    68: (1580, 603, .06), 69: (1710, 589, .09), 70: (1720, 604, .05),
    71: (1820, 575, .21), 72: (1890, 579, .04), 73: (2010, 565, .15),
    74: (2080, 552, .19), 75: (2180, 531, .25), 76: (2260, 516, .32),
    77: (2140, 544, .22), 78: (2100, 554, .18), 79: (2290, 566, .42),
    80: (2300, 555, .45), 81: (2360, 537, .50), 82: (2350, 539, .49),
    83: (2420, 522, .56), 84: (2490, 508, .91), 85: (2630, 485, 1.05),
    86: (2790, 451, 1.27), 87: (3300, 414, 1.61), 88: (3900, 410, 2.04),
}


def clamp(x, lo=0., hi=1.):
    return min(hi, max(lo, x))


def ramp(x):
    x = clamp(x)
    return x * x * (3 - 2*x)


def embouchure(note, t):
    p, h, support = STOPS[note.key]
    dt = note.off - note.on
    u = clamp((t - note.on) / dt)
    effort = note.rise + (note.fall - note.rise) * ramp(u)
    attack = math.sin(math.pi * clamp((t-note.on+6)/39))
    degree = (effort - 57) / 34
    pressure = p * (1 + (.08 if note.key <= 66 else .16) * degree + .036*attack)
    h += degree * 14
    air = "low" if note.key < 72 else "middle" if note.key < 79 else "high"
    if note.stroke == "slap":
        if note.group == "A":
            pressure *= .61 if note.on < 6400 else .70
            h -= 14
        else:
            pressure *= .68 + .09 * (1-u)
            h -= 16
    if note.group == "N":
        pressure *= .92
        h -= 46
        support += .03
    if note.key in (65,66) and note.group != "M":
        pressure = min(pressure, 1500)
    if note.on == 16858:
        pressure *= 1.04
        h -= 10
        support += .22
    if note.on == 19220:
        pressure *= 1.02
        h -= 6
        support += .12
    if note.key in (79,80):
        pressure *= .95
        support -= .08
    if note.group == "J":
        # The turning point is in the sustained D. Oscillate the jaw
        # behind a quiet entry and let the end of the second B fall.
        elapsed = (t - 26434) * .001
        angle = math.tau * (5.15*elapsed + .10*elapsed**2)
        depth = ramp((t-26456)/235) * (1-.5*ramp((t-29360)/270))
        pulse = depth * math.sin(angle)
        h += 32 * pulse
        support -= .125 * pulse
        pressure *= 1 + .093 * depth * math.sin(angle - .7)
        if note.key == 83:
            h -= 30
            support += .17
            pressure *= .86
        if note.key == 84:
            pressure *= .84 + .13*ramp(u/.8)
        if note.key == 86:
            pressure *= .79 + .14*math.sin(math.pi*u)
    if note.group in "BKNE" and note.stroke != "slur":
        if note.key < 68:
            pressure *= 1.02
        else:
            pressure *= .88 + .093 * ramp(u/.45)
    if note.group == "M":
        pressure *= 1.08 if note.key <= 61 else .97
    return pressure, h, support, air


def gestures(gold=False, vents=True, start=ORIGIN, end=LIMIT):
    onsets = [n.on for n in EVENTS]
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
        force = 0. if not pressed else .32 if note.stroke == "slap" else .26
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
                force = .312
            elif after.stroke != "slap" and 0 < d < 18:
                force *= .05+.95*ramp((d-9)/9)
        if pressed and (not before or not after or after.on - before.off > 246):
            gap = min(t-before.off-82 if before else 500, after.on-t-65 if after else 500)
            if gap > 0:
                force *= 1-ramp(gap/20)
                clearance *= ramp((gap-20)/25)
        mask = CHART[fingers.key]
        if not vents:
            mask &= ~9
        count = min(STEP, end - t) * (RATE // 1000)
        yield (f"{count} {mask} {clamp(p, 0, 5000):.4f} {clamp(h, 177, 650)*1e-6:.10f} "
               f"{force:.6f} {clamp(support, 0, 2.5):.7f} {air} {clearance:.8f}\n")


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
