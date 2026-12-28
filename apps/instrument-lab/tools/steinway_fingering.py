#!/usr/bin/env python3
"""Choose a playable disposition of the two staves, then rehearse the action.

The keyboard frame is in mm. X increases with pitch from the centre of the
front rail, Z from the white key lip towards the fallboard. Internally the
left hand is reflected so digit numbers increase with X on both hands.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path

from steinway_player import CANTABILE, Reading, Stroke, at_string, pedal_presses, shift_arcs

WHITE = 23.5
# A finger that has to leave for its next grip may begin to rise this many ms
# after the next key has started down.
OVERLAP = 12.
BLACK = frozenset((1, 3, 6, 8, 10))
INTENT = ("index", "key", "digit", "launch_s", "release_s", "goal_m_s", "hammer_kg", "offset_m",
          "depth_m", "withdraw_s", "arrival_m_s")
SCALE = Path(__file__).resolve().parents[1] / "engine-piano/data/model-d-scale-et.csv"
SIGN = {"L": -1, "R": 1}

# Play the inside part with the opposite hand when a notated stem would
# put a thumb behind the other hand. Leave voice, articulation and clock
# belonging to the printed part. IDs, not a global split at middle C.
TRANSFER = {
    "L": {246, 336, 865, 876, 887, 898, 909, 1472, 1557, 2630,
          3534, 3545, 3556, 4089, 4174},
    # At bar 139 take E4 with the right thumb under the rising octave.
    # The pedal carries it while the hand moves towards the upper E.
    # Pass the descending arpeggio at the upper A flat. Waiting for F
    # puts the right index across the left thumb at 5:22.85.
    "R": {247, 337, 1473, 1558, 2625, 2673, 2674, 2689, 2889, 3070, 3300, 4090, 4175, 4180},
}
# Chosen fingerings, numbered from each thumb. Pivot over 1 on the B,
# then land on 4 on the held F# to leave two fingers for the answer.
FINGER = {"0": 5, "1": 4, "2": 3, "3": 1, "4": 4,
          # Cross the middle finger over the thumb after the F sharp
          # octave. An adjacent 5-4 leap leaves the hand behind the key.
          "288": 1, "290": 3,
          "301": 2, "303": 1, "314": 2, "316": 1, "327": 2, "341": 2,
          "456": 1, "459": 2, "462": 3, "465": 4,
          "550": 5, "554": 4, "602": 5, "605": 2, "606": 4, "621": 1,
          "707": 2, "708": 5, "710": 1, "711": 4,
          "1505": 1, "1506": 5, "1846": 5, "1849": 4, "2599": 1, "2600": 3,
          "2066": 5, "2067": 4, "2070": 3, "2071": 5,
          "2202": 2, "2204": 4,
          "2631": 5, "2636": 5, "2641": 5,
          "2671": 3, "2672": 5, "2673": 1, "2674": 2,
          "2889": 5, "2890": 4, "2891": 2, "2892": 1,
          "3328": 1, "3329": 5, "3331": 2, "3332": 4,
          "3361": 3, "3362": 5, "3364": 2, "3365": 4,
          "3422": 1, "3427": 5, "3471": 5, "3472": 2, "3473": 4, "3895": 2,
          "4108": 1, "4109": 5, "4110": 2, "4111": 4, "4112": 1, "4113": 5,
          "4118": 2, "4465": 3, "4468": 5, "4471": 5, "4473": 2, "4474": 5,
          # Repeat F4 with the index while the thumb goes up from B
          # to C sharp. Substituting under a held 3 tangles the fingers.
          "4612": 2, "4619": 2}
# Keep the lower mordent in the thumb and middle finger. A continuous
# 3-2 here puts the second joint against the neighbouring raised key.
for turn in range(1,12):
    FINGER[f"2163.{turn:02d}"] = 3 if turn%2 else 1

# Approximate relaxed lateral projections, outer bounds about the knuckle
# arch and interdigital reach of a large, trained adult hand. The articulated
# pose pass must still solve each link and check it against joint limits.
RELAX = (0, -71, -30, -5, 20, 46)
X_MIN = (0, -119, -92, -52, -23, 13)
X_MAX = (0, 6, 9, 44, 71, 104)
SPREAD = {(1, 2): 145, (1, 3): 182, (1, 4): 207, (1, 5): 226,
          (2, 3): 78, (2, 4): 108, (2, 5): 146, (3, 4): 61,
          (3, 5): 107, (4, 5): 78}


def key_x(key):
    whites = sum(n % 12 not in BLACK for n in range(21, key))
    if key % 12 in BLACK:
        # Black groups straddle the seven white tails of unequal widths.
        return WHITE * (whites - 26) + {1: -2., 3: 2., 6: -3., 8: 0., 10: 3.}[key % 12]
    return WHITE * (whites - 25.5)


def hand(s):
    for side, exchanges in TRANSFER.items():
        if int(s.source.split(".")[0]) in exchanges:
            return side
    return s.hand


@dataclass(frozen=True)
class Finger:
    index: int
    digit: int
    x: float
    black: bool
    note: Stroke

    @property
    def nominal(self):
        return self.x - RELAX[self.digit]


@dataclass
class PathNode:
    cost: float
    centre: float
    at: float
    group: tuple[Finger, ...]
    placed: tuple[Finger, ...]
    lifts: tuple[tuple[int, float], ...]
    prior: PathNode | None


def grips(events, side):
    group = []
    for i, s in enumerate(events):
        if hand(s) != side:
            continue
        if group and s.launch - group[0][1].launch > 44:
            yield group
            group = []
        group.append((i, s))
    if group:
        yield group


def pose_cost(grip, prior, at):
    # A common wrist must be possible. A wide attack spreads the outer
    # fingertips towards the near edge of their own key, never over it.
    low, high = -math.inf, math.inf
    target = penalty = 0.
    last = None
    for j, a in enumerate(grip):
        d = a.digit
        low = max(low, a.x - X_MAX[d])
        high = min(high, a.x - X_MIN[d])
        if low > high:
            return None
        target += a.nominal
        if last and last.digit >= d:
            return None
        for k in range(j):
            b = grip[k]
            dist = a.x - b.x
            if dist <= 0 or dist > SPREAD[b.digit, d]:
                return None
            if k == j-1:
                natural = RELAX[d] - RELAX[b.digit]
                penalty += ((dist - natural) / (22 + 9*(d-b.digit)))**2
        last = a
    w = len(grip)
    if prior:
        motion = 2 / (1 + ((at-prior.at) / 180)**2)
        w += motion
        target += motion * prior.centre
    centre = min(high, max(low, target / w))
    for a in grip:
        penalty += .32 * ((centre - a.nominal) / 36)**2
    return centre, penalty


def transition(prior, new, at):
    # Anticipate a quiet press earlier than a thrown chord. Keep the old
    # position until its sound can be handed to the damper mechanism.
    continuing, lifts = [], []
    approach = min(a.note.launch - 82/a.note.velocity for a in new)
    cost = prior.cost if prior else 0.
    if prior:
        for old in prior.placed:
            if old.note.up + 215 < at:
                continue
            limit = old.note.up
            for a in new:
                dx = abs(a.x-old.x)
                dt = a.note.launch - old.note.launch
                crossing = (old.digit-a.digit) * (old.x-a.x) <= 0
                if old.digit == a.digit:
                    if dt < 68 + dx / 2.7:
                        return None
                    cost += .15 + (dx / 38)**2 + 1.3 * (125 / dt)**2
                    if old.note.key == a.note.key:
                        cost -= .8
                elif old in prior.group and len(new) == len(prior.group) == 1:
                    step = a.digit - old.digit
                    if crossing:
                        cost += 1.5 if 1 in (a.digit, old.digit) else 5
                    else:
                        cost += .2 * (abs(step) - 1)**2
                if crossing:
                    lead = min(104, 25 + 65/a.note.velocity)
                    if old.digit == a.digit:
                        lead += dx / 2.8
                    limit = min(limit, a.note.launch - lead)
            if limit >= approach - 22 and limit == old.note.up:
                continuing.append(old)
            elif limit < old.note.up:
                lifts.append((old.index, limit))
    # Retain old voices in order of remaining dwell, releasing an earlier
    # one if the next shape cannot be reached with that finger down.
    shape = list(new)
    for old in sorted(continuing, key=lambda a: -a.note.up):
        trial = sorted([*shape, old], key=lambda f: f.x)
        if pose_cost(trial, prior, at) is not None:
            shape = trial
        else:
            lifts.append((old.index, approach - 18))
    solved = pose_cost(shape, prior, at)
    if solved is None:
        return None
    centre, difficulty = solved
    cost += difficulty
    for a in new:
        if a.black:
            cost += .94 if a.digit == 1 else .52 if a.digit == 5 else 0
        if a.digit == 4:
            cost += .13
    if prior:
        for i, up in lifts:
            old = next(f.note for f in prior.placed if f.index == i)
            late = 26 - (up-old.launch)
            if late > OVERLAP:
                return None
            if late > 0:
                cost += late / 4
                up += late
            cost += (old.up-up) / (old.up-old.launch) * 8
        dt = at - prior.at
        cost += ((centre - prior.centre) / (19 + .14 * dt))**2
        cost += .5 * sum(abs(a.digit - old.digit) for a in new for old in prior.group
                         if a.note.key == old.note.key and dt >= 180)
        launch = {f.index: f.note.launch for f in prior.placed}
        lifts = [(i, max(up, launch[i]+26)) for i, up in lifts]
    return PathNode(cost, centre, at, new, tuple(shape), tuple(lifts), prior)


def choose(events, side):
    beam = [None]
    sign = SIGN[side]
    for group in grips(events, side):
        at = min(s.launch for _, s in group)
        group.sort(key=lambda p: p[1].key * sign)
        best = {}
        for digits in combinations(range(1, 6), len(group)):
            if any(FINGER.get(s.source, d) != d for d, (_, s) in zip(digits, group)):
                continue
            new = tuple(Finger(i, d, sign * key_x(s.key), s.key % 12 in BLACK, s)
                        for d, (i, s) in zip(digits, group))
            for prior in beam:
                node = transition(prior, new, at)
                if node:
                    tag = tuple((f.index, f.digit) for f in node.placed)
                    if tag not in best or node.cost < best[tag].cost:
                        best[tag] = node
        if not best:
            raise ValueError(f"unplayable {side} {[(s.source,s.key) for _,s in group]}")
        beam = sorted(best.values(), key=lambda p: p.cost)[:36]
    node = beam[0]
    while node:
        yield node
        node = node.prior


def approach(s):
    """Op. 58 touch at the key surface, positive down, m/s.

    The pianist can prepare a key in silence or fall on it from above.
    A lifted attack uses the struck piano and forte peak speeds from
    Furuya et al. (2010), table 1, doi:10.1186/1471-2202-11-82 as
    landmarks. Reaching that speed at contact and the intervening
    shades of touch are interpretations. Escapement is solved later.
    """
    if s.source in ("0", "25", "63", "279", "2777"):
        return .748
    if s.source in ("1", "2", "3", "4", "7"):
        return 0.  # Pass the pickup to fingers already touching their keys.
    if s.source in ("260", "261", "278", "280"):
        return .578  # The first falling octave reserves weight for the next.
    if s.voice == "turn" or s.bar == 204:
        return 0.
    if s.bar in (8, 29, 63, 64, 115, 116, 136, 137, 173, 174, 195, 202, 203):
        return .578 + .170 * min(1., max(0., (s.velocity-2.)/2.5))
    if s.voice in ("song", "reply") and s.bar in CANTABILE:
        return 0.
    # Brush the intervening notes, with less clearance for the
    # continuous accompaniment than for a melodic rebound.
    return (.578 if s.voice == "song" else .289) * min(1., max(0., (s.velocity-1.)/3.5))


def withdrawal(s, dwell):
    """Duration (ms) of the player's motion back from key bottom.

    For a portato let the lever spring up under a retreating fingertip.
    In a long cantabile line keep the pad in touch with the returning
    lever. A hand changing position needs that digit free earlier.
    The lever, pad and stops decide the instant of separation.
    """
    if s.bar == 204:
        return 56 if s.hand == "L" else 72
    if s.voice == "turn" and dwell < 135:
        return 16 if s.hand == "R" else 20
    if s.bar in (8, 29, 63, 64, 115, 116, 136, 137, 173, 174, 195, 202, 203):
        return 17 if s.voice in ("bass", "octave") else 22
    if dwell < 90:
        return 19 if s.voice != "song" else 24
    if s.voice in ("song", "reply") and dwell > 175:
        if s.bar in (1, 4, 20, 27, 34, 38, 39, 65, 75, 118, 129, 149, 175, 185):
            return 58
        if 41 <= s.bar <= 60 or 151 <= s.bar <= 170:
            return 84 if s.velocity < 2.3 else 67
        if 76 <= s.bar <= 83 or 186 <= s.bar <= 193 or 119 <= s.bar <= 134:
            return 76
        return 45
    if s.voice == "inner" and 40 <= s.bar <= 60:
        return 39
    if s.voice == "bass" and s.bar in (13, 14, 17, 23, 24, 94, 117, 130, 131, 141):
        return 54
    return 26 if s.velocity >= 2.4 else 34


def plan(events):
    strokes = {}
    reachable = {}
    for side in "LR":
        sign = SIGN[side]
        for node in reversed(list(choose(events, side))):
            # The wrist was solved for the whole shape, including fingers
            # still on their keys when this grip arrives. Index by the
            # first attack in time (node.group is ordered by pitch).
            reachable[min(f.index for f in node.group)] = {f.index for f in node.placed}
            for i, end in node.lifts:
                strokes[i]["up"] = min(strokes[i]["up"], end)
            for f in node.group:
                s = f.note
                slide = min(3, max(-3, (node.centre - f.nominal)*.08))
                x = f.x + slide
                z = (0, 60, 73, 77, 72, 63)[f.digit] if f.black else (0, 22, 36, 39, 36, 28)[f.digit]
                strokes[f.index] = dict(id=s.source, hand=side, key=s.key, digit=f.digit,
                                        x=x*sign, z=z, centre=node.centre*sign, up=s.up)
    previous = {}
    out = [strokes[i] for i in range(len(events))]
    # The release written into the reading refers to damper return. In
    # a physical action the finger must start up *before* that instant.
    # Leave the shortest notes on the key long enough for aftertouch.
    for a, s in zip(out, events):
        a["up"] = min(a["up"], max(s.launch+26, s.up-43))
        # In the spread tenth at the coda hand the first note over
        # to the pedal before traversing to the top C sharp.
        if a["id"] == "4770":
            a["up"] = min(a["up"],s.launch+181)
    for i in sorted(range(len(events)), key=lambda j: events[j].launch):
        a, s = out[i], events[i]
        # A release may precede several intervening notes of another
        # digit. Reserve the whole return flight, including these cases.
        for identity in (s.key, (a["hand"], a["digit"])):
            if identity in previous:
                j = previous[identity]
                b = out[j]
                transfer = math.hypot(b["x"]-a["x"], b["z"]-a["z"]) / 2.1
                # A second take on this same lever can start before a
                # full return. Reserve time for the jack to slip under
                # the roller. Rehearsal checks the actual return state.
                if identity == s.key:
                    lead = 55 + 49/s.velocity
                else:
                    lead = 32 + min(145, 57/s.velocity + 22) + transfer
                b["up"] = min(b["up"], max(events[j].launch+20, s.launch - lead))
            previous[identity] = i
    # Leave a position as a hand. A bass currently held by 4 can also
    # prevent the wrist moving to the next triad on 1, 2 and 3.
    for side in "LR":
        active = []
        for group in grips(events, side):
            centre = out[group[0][0]]["centre"]
            placed = reachable[group[0][0]]
            arrive = min(s.launch - 82/s.velocity for _, s in group)
            for i in active:
                # A change of wrist centre alone need not release a held
                # voice. For example, RH 4 holds F# while 1 and 2 take
                # the lower B and D in bar 1. Reuse and clearance still apply.
                if i in placed:
                    continue
                b = out[i]
                dx = abs(centre-b["centre"])
                if dx > 39:
                    transport = 22 + (dx-39)/1.38
                    b["up"] = min(b["up"], max(events[i].launch+24, arrive-transport))
            active = [i for i in active if out[i]["up"] > arrive-210]
            active.extend(i for i, _ in group)
    # Make space before threading a high thumb between the hands or
    # closing a semitone. The new finger is already on the way down
    # before let-off. Preserve simultaneous attacks and true held parts.
    for i, (a, s) in enumerate(zip(out, events)):
        for j in range(i-1,-1,-1):
            other = events[j]
            gap = s.launch - other.launch
            if gap > 4000:
                break
            b = out[j]
            if gap < 58 or b["up"] < s.launch-130:
                continue
            pinch = abs(s.key-other.key)==1 and a["hand"]==b["hand"]
            crossed = a["hand"]!=b["hand"] and (a["x"]-b["x"])*SIGN[a["hand"]]<32
            over = (a["hand"]==b["hand"] and
                    (a["digit"]-b["digit"])*(a["x"]-b["x"])*SIGN[a["hand"]]<0)
            if pinch or crossed or over:
                lead = (66 if over else 49) + min(110, 54/s.velocity + 16)
                b["up"] = min(b["up"],max(other.launch+22,s.launch-lead))
    for a, s in zip(out, events):
        if a["up"] - s.launch < 18:
            raise ValueError(f"no dwell at {s.source}, {a['up']-s.launch:.1f} ms")
        a["withdraw"] = withdrawal(s, a["up"]-s.launch)
        a["approach"] = approach(s)
    return out


def write_plan(out):
    reading = Reading()
    attacks = reading.strokes
    choices = plan(attacks)
    with SCALE.open() as f:
        mass = {int(row["midi"]): float(row["hammer_mass_kg"])
                for row in csv.DictReader(line for line in f if not line.startswith("#"))}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "intent.csv").open("x") as file:
        csvout = csv.writer(file, lineterminator="\n")
        csvout.writerow(INTENT)
        for i, (a, s) in enumerate(zip(choices, attacks)):
            # The finger has to bring the hammer to its speed at the strings.
            csvout.writerow((i, s.key, a["digit"], s.launch*.001, a["up"]*.001,
                             at_string(s.velocity),
                             mass[s.key], SIGN[a["hand"]]*(a["x"]-a["centre"])*.001, a["z"]*.001,
                             a["withdraw"]*.001, a["approach"]))
    with (out / "foot.csv").open("x") as file:
        file.write("begin_s,end_s,depth,press_s,release_s\n")
        last = 0.
        for start, end, depth, press, release in pedal_presses():
            # The foot may turn round on its way up, never before it rises.
            if start < last or end-start < press+release-1e-9 or release < 50:
                raise ValueError(f"pedal change too close at {start} ms")
            last = end-release
            file.write(f"{start*.001},{end*.001},{depth},{press*.001},{release*.001}\n")
    # The left foot is a plan of its own: no strokes, one pedal.
    (out / "left").mkdir()
    with (out / "left/intent.csv").open("x") as file:
        file.write(",".join(INTENT) + "\n")
    with (out / "left/foot.csv").open("x") as file:
        file.write("begin_s,end_s,depth,press_s,release_s\n")
        for start, end in shift_arcs(reading):
            file.write(f"{start*.001},{end*.001},.93,.06,.05\n")
    with (out / "fingers.json").open("x") as file:
        json.dump(choices, file, separators=(",", ":"))
    print(Counter((a["hand"], a["digit"]) for a in choices))
    print("Releases adjusted", sum(a["up"] < s.up for a, s in zip(choices, attacks)))
    print("Opening", [(a["key"], a["digit"]) for a in choices[:8]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    write_plan(parser.parse_args().out)
