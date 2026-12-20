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

from steinway_player import Reading, Stroke, pedal_moves

WHITE = 23.5
BLACK = frozenset((1, 3, 6, 8, 10))
SCALE = Path(__file__).resolve().parents[1] / "engine-piano/data/model-d-scale-et.csv"
SIGN = {"L": -1, "R": 1}

# Play the inside part with the opposite hand when a notated stem would
# put a thumb behind the other hand. Leave voice, articulation and clock
# belonging to the printed part. IDs, not a global split at middle C.
TRANSFER = {
    "L": {246, 336, 865, 876, 887, 898, 909, 1472, 1557, 1956, 2630,
          3534, 3545, 3556, 4089, 4174},
    "R": {247, 337, 1473, 1558, 1958, 2625, 2673, 2674, 2689, 4090, 4175},
}
# Chosen fingerings, numbered from each thumb. Pivot over 1 on the B,
# then land on 4 on the held F# to leave two fingers for the answer.
FINGER = {"0": 5, "1": 4, "2": 3, "3": 1, "4": 4, "301": 2,
          "2671": 3, "2672": 5, "2673": 1, "2674": 2,
          "4108": 1, "4109": 5, "4110": 2, "4111": 4, "4112": 1, "4113": 5}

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
            lifts.append((old.index, approach - 30))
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
            if up-old.launch < 26:
                return None
            cost += (old.up-up) / (old.up-old.launch) * 8
        dt = at - prior.at
        cost += ((centre - prior.centre) / (19 + .14 * dt))**2
        cost += .5 * sum(abs(a.digit - old.digit) for a in new for old in prior.group
                         if a.note.key == old.note.key and dt >= 180)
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


def plan(events):
    strokes = {}
    for side in "LR":
        sign = SIGN[side]
        for node in reversed(list(choose(events, side))):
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
    for a, s in sorted(zip(out, events), key=lambda e: e[1].launch):
        # A release may precede several intervening notes of another
        # digit. Reserve the whole return flight, including these cases.
        for identity in (s.key, (a["hand"], a["digit"])):
            if identity in previous:
                b = previous[identity]
                transfer = math.hypot(b["x"]-a["x"], b["z"]-a["z"]) / 2.4
                rest = 37 if identity == s.key else 21
                lead = min(132, 78 / s.velocity) + rest + transfer
                b["up"] = min(b["up"], s.launch - lead)
            previous[identity] = a
    # Leave a position as a hand. A bass currently held by 4 can also
    # prevent the wrist moving to the next triad on 1, 2 and 3.
    for side in "LR":
        active = []
        for group in grips(events, side):
            centre = out[group[0][0]]["centre"]
            arrive = min(s.launch - 82/s.velocity for _, s in group)
            for i in active:
                b = out[i]
                dx = abs(centre-b["centre"])
                if dx > 39:
                    transport = 22 + (dx-39)/1.38
                    b["up"] = min(b["up"], max(events[i].launch+24, arrive-transport))
            active = [i for i in active if out[i]["up"] > arrive-210]
            active.extend(i for i, _ in group)
    for a, s in zip(out, events):
        if a["up"] - s.launch < 18:
            raise ValueError(f"no dwell at {s.source}, {a['up']-s.launch:.1f} ms")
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
        csvout.writerow(("index", "key", "digit", "launch_s", "release_s", "goal_m_s",
                         "hammer_kg", "offset_m", "depth_m"))
        for i, (a, s) in enumerate(zip(choices, attacks)):
            csvout.writerow((i, s.key, a["digit"], s.launch*.001, a["up"]*.001, s.velocity,
                             mass[s.key], SIGN[a["hand"]]*(a["x"]-a["centre"])*.001, a["z"]*.001))
    with (out / "foot.csv").open("x") as file:
        file.write("begin_s,lift_s,depth\n")
        moves = list(pedal_moves(reading))
        for i in range(0, len(moves), 22):
            start = moves[i][0]-5
            end = moves[i+21][0]
            file.write(f"{start*.001},{end*.001},{moves[i+11][1]}\n")
    with (out / "fingers.json").open("x") as file:
        json.dump(choices, file, separators=(",", ":"))
    print(Counter((a["hand"], a["digit"]) for a in choices))
    print("Releases adjusted", sum(a["up"] < s.up for a, s in zip(choices, attacks)))
    print("Opening", [(a["key"], a["digit"]) for a in choices[:8]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    write_plan(parser.parse_args().out)
